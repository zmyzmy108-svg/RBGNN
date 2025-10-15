import os
import torch
import argparse
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from datetime import datetime
import math
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, accuracy_score
from models import GNNNets
from utils.util import set_seed, format_timedelta
from utils.load_dataset import get_dataset, get_dataloader
from utils.configures import args


def sinkhorn_loss(x, y, num_iterations=3, temperature=0.1):
    """计算Sinkhorn距离作为Wasserstein距离的近似"""
    # 计算成本矩阵 (欧几里得距离)
    C = torch.cdist(x, y, p=2)

    # 初始化
    n, m = x.size(0), y.size(0)
    u = torch.ones(n, device=x.device) / n
    v = torch.ones(m, device=y.device) / m

    # Sinkhorn迭代
    for _ in range(num_iterations):
        u = 1.0 / (torch.matmul(torch.exp(-C / temperature), v.unsqueeze(1)) + 1e-8).squeeze()
        v = 1.0 / (torch.matmul(u.unsqueeze(0), torch.exp(-C / temperature)) + 1e-8).squeeze()

    # 计算Wasserstein距离
    P = u.unsqueeze(1) * torch.exp(-C / temperature) * v.unsqueeze(0)
    wasserstein_dist = torch.sum(P * C)

    return wasserstein_dist


def compute_alignment_loss(processed_rw, processed_node, lambda_wass=0.4):
    """计算特征对齐损失"""
    # 确保特征维度一致
    if processed_rw.size(1) != processed_node.size(1):
        min_dim = min(processed_rw.size(1), processed_node.size(1))
        processed_rw = processed_rw[:, :min_dim]
        processed_node = processed_node[:, :min_dim]

    # 计算Wasserstein距离损失
    L_wass = sinkhorn_loss(processed_rw, processed_node)

    # 计算余弦相似度损失
    L_cos = torch.mean((1 - F.cosine_similarity(processed_rw, processed_node, dim=1)) ** 2)

    # 结合对齐损失
    L_align = lambda_wass * L_wass + (1 - lambda_wass) * L_cos

    return L_align


def compute_enhanced_loss(logits, labels, L_C, L_align, refined_x, original_x,
                         epoch, warmup_epochs, contrast_weight, align_weight,
                         reg_weight=0.1, edge_weight=0.1,
                         class_weights=None, use_focal=False, focal_gamma=2.0):
    """重新设计的损失函数，包含warm-up机制"""

    # 基础分类损失
    if use_focal:
        ce_per_sample = F.cross_entropy(logits, labels, weight=class_weights, reduction='none')
        pt = torch.exp(-ce_per_sample)
        ce_loss = ((1 - pt) ** focal_gamma * ce_per_sample).mean()
    else:
        ce_loss = F.cross_entropy(logits, labels, weight=class_weights)

    # Warm-up阶段：只使用分类损失
    if epoch <= warmup_epochs:
        total_loss = ce_loss
        loss_components = {
            'ce_loss': ce_loss.item(),
            'contrast_loss': 0.0,
            'align_loss': 0.0,
            'reg_loss': 0.0,
            'edge_loss': 0.0
        }
    else:
        # Warm-up后：加入所有损失项

        # 1. 对比学习损失
        contrast_loss = contrast_weight * L_C

        # 2. 特征对齐损失
        align_loss = align_weight * L_align

        # 3. 正则化损失（防止过拟合）
        reg_loss = reg_weight * torch.norm(refined_x, p=2)

        # 4. 边缘损失（保持特征平滑性）
        edge_loss = edge_weight * torch.mean(torch.norm(refined_x - original_x, p=2, dim=1))

        # 总损失
        total_loss = ce_loss + contrast_loss + align_loss + reg_loss + edge_loss

        loss_components = {
            'ce_loss': ce_loss.item(),
            'contrast_loss': contrast_loss.item(),
            'align_loss': align_loss.item(),
            'reg_loss': reg_loss.item(),
            'edge_loss': edge_loss.item()
        }

    return total_loss, loss_components


def test(test_graph, model, old_feature_dim):
    model.eval()
    acc_list, all_labels, all_preds, all_probs = [], [], [], []

    for batch in test_graph:
        batch = batch.to(args.device)
        with torch.no_grad():
            output = model(batch)
            if isinstance(output, tuple):
                if len(output) == 4:  # 训练模式：logits, L_C, L_align, refined_x
                    logits, _, _, _ = output
                else:  # 评估模式：logits, L_C
                    logits, _ = output
            else:
                logits = output
            probs = torch.softmax(logits, dim=1)
            prediction = probs.argmax(dim=1)

        acc_list.append(prediction.eq(batch.y).cpu().numpy())
        all_labels.append(batch.y.cpu().numpy())
        all_preds.append(prediction.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    all_labels = np.concatenate(all_labels, axis=0)
    all_preds = np.concatenate(all_preds, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)

    avg_acc = accuracy_score(all_labels, all_preds)
    avg_precision = precision_score(all_labels, all_preds, average='macro')
    avg_recall = recall_score(all_labels, all_preds, average='macro')
    avg_f1 = f1_score(all_labels, all_preds, average='macro')

    num_classes = all_probs.shape[1]
    auc_list = []
    for c in range(num_classes):
        binary_labels = (all_labels == c).astype(int)
        class_probs = all_probs[:, c]
        if len(np.unique(binary_labels)) < 2:
            continue
        auc_list.append(roc_auc_score(binary_labels, class_probs))
    avg_auc = np.mean(auc_list) if auc_list else None

    return {
        'accuracy': "%.4f" % avg_acc,
        'precision': "%.4f" % avg_precision,
        'recall': "%.4f" % avg_recall,
        'f1': "%.4f" % avg_f1,
        'auc': "%.4f" % avg_auc
    }


def train():
    start_time = datetime.now()

    # 打印训练信息
    print("=== Enhanced Training with Warm-up and Feature Alignment ===")
    print(f"Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model_name}")
    print(f"Seed: {args.seed}")
    print(f"Device: {args.device}")
    print(f"Warm-up Epochs: {args.warmup_epochs}")
    print(f"Add Noise: {args.add_noise}")
    if args.add_noise:
        print(f"Noise Percentage: {args.noise_percentage * 100:.1f}%")
    if args.add_struct_perturb:
        print(f"perturb_ratio: {args.perturb_ratio}")
    print(f"Epochs: {args.epochs}")
    print("============================================================\n")

    # 数据加载
    dataset = get_dataset(args.dataset_dir, args.dataset, args)
    
    hidden_dim = args.hidden_dim
    gnn_output_dim = int(dataset.num_classes)

    dataloader = get_dataloader(dataset, args.dataset, args.batch_size,
                                data_split_ratio=args.data_split_ratio, seed=args.seed)

    model = GNNNets(dataset.num_features, hidden_dim, gnn_output_dim, args).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.scheduler == 'step':
        scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.step_gamma)
    else:
        scheduler = None

    # 损失函数权重
    contrast_weight = args.contrast_weight
    align_weight = args.align_weight
    reg_weight = args.reg_weight
    edge_weight = args.edge_weight

    # Optional class weights for imbalance
    class_weights = None
    if args.use_class_weight:
        # accumulate label histogram from training set
        num_classes = gnn_output_dim
        label_counts = torch.zeros(num_classes, dtype=torch.long)
        for b in dataloader['train']:
            label_counts += torch.bincount(b.y.cpu(), minlength=num_classes)
        freq = label_counts.float().clamp(min=1.0)
        inv_freq = 1.0 / freq
        class_weights = (inv_freq / inv_freq.sum() * num_classes).to(args.device)

    pbar = tqdm(range(args.epochs), unit='epoch')
    is_noise_ckpt = "_noise_" + str(int(args.noise_percentage * 100)) if args.add_noise else ""
    ckpt_path = os.path.join(args.ckpt_dir, args.model_name + is_noise_ckpt + '_checkpoint.pth')
    best_val_loss = float('inf')

    # 存储更新后的特征用于下一轮迭代
    updated_features_storage = {}

    # 存储损失历史
    loss_history = {
        'ce_loss': [],
        'contrast_loss': [],
        'align_loss': [],
        'reg_loss': [],
        'edge_loss': []
    }

    # 训练循环
    for epoch in pbar:
        model.train()

        total_loss = 0
        total_ce_loss = 0
        total_contrast_loss = 0
        total_align_loss = 0
        total_reg_loss = 0
        total_edge_loss = 0

        for batch_idx, batch in enumerate(dataloader['train']):
            batch = batch.to(args.device)
            optimizer.zero_grad()

            # 检查是否有更新后的特征
            batch_key = f"{batch.batch[0].item()}_{batch_idx}"  # 简单的批次标识
            use_updated = batch_key in updated_features_storage and epoch > 0

            if use_updated:
                # 使用更新后的特征
                output = model(batch, use_updated_features=True, 
                             updated_features=updated_features_storage[batch_key])
            else:
                # 使用原始特征
                output = model(batch)

            if isinstance(output, tuple):
                if len(output) == 4:  # 训练模式：logits, L_C, L_align, refined_x
                    logits, L_C, L_align, refined_x = output
                    # 存储更新后的特征用于下一轮
                    updated_features_storage[batch_key] = refined_x.detach()
                else:  # 评估模式：logits, L_C
                    logits, L_C = output
                    L_align = torch.tensor(0.0, device=logits.device)
                    refined_x = batch.x  # 使用原始特征作为占位符
            else:
                logits = output
                L_C = torch.tensor(0.0, device=logits.device)
                L_align = torch.tensor(0.0, device=logits.device)
                refined_x = batch.x

            # 计算增强的损失函数
            loss, loss_components = compute_enhanced_loss(
                logits, batch.y, L_C, L_align, refined_x, batch.x,
                epoch, args.warmup_epochs, contrast_weight, align_weight,
                reg_weight, edge_weight,
                class_weights=class_weights if args.use_class_weight else None,
                use_focal=args.use_focal, focal_gamma=args.focal_gamma
            )

            loss.backward()
            optimizer.step()

            # 累积损失统计
            total_loss += loss.item()
            total_ce_loss += loss_components['ce_loss']
            total_contrast_loss += loss_components['contrast_loss']
            total_align_loss += loss_components['align_loss']
            total_reg_loss += loss_components['reg_loss']
            total_edge_loss += loss_components['edge_loss']

        # 计算平均损失
        avg_loss = total_loss / len(dataloader['train'])
        avg_ce = total_ce_loss / len(dataloader['train'])
        avg_contrast = total_contrast_loss / len(dataloader['train'])
        avg_align = total_align_loss / len(dataloader['train'])
        avg_reg = total_reg_loss / len(dataloader['train'])
        avg_edge = total_edge_loss / len(dataloader['train'])

        # 更新损失历史
        loss_history['ce_loss'].append(avg_ce)
        loss_history['contrast_loss'].append(avg_contrast)
        loss_history['align_loss'].append(avg_align)
        loss_history['reg_loss'].append(avg_reg)
        loss_history['edge_loss'].append(avg_edge)

        # 更新进度条描述
        if epoch <= args.warmup_epochs:
            pbar.set_description(f'Epoch {epoch+1}/{args.epochs} [Warm-up] Loss: {avg_loss:.4f}')
        else:
            pbar.set_description(f'Epoch {epoch+1}/{args.epochs} Loss: {avg_loss:.4f} (CE: {avg_ce:.4f}, C: {avg_contrast:.4f}, A: {avg_align:.4f})')

        # 更新学习率
        if scheduler is not None:
            scheduler.step()

        # 每50轮验证一次
        if epoch % 50 == 0 and epoch > 0:
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch in dataloader['eval']:
                    batch = batch.to(args.device)
                    output = model(batch)
                    if isinstance(output, tuple):
                        if len(output) == 4:
                            logits, L_C, L_align, refined_x = output
                        else:
                            logits, L_C = output
                            L_align = torch.tensor(0.0, device=logits.device)
                            refined_x = batch.x
                    else:
                        logits = output
                        L_C = torch.tensor(0.0, device=logits.device)
                        L_align = torch.tensor(0.0, device=logits.device)
                        refined_x = batch.x

                    # 计算验证损失
                    loss, _ = compute_enhanced_loss(
                        logits, batch.y, L_C, L_align, refined_x, batch.x,
                        epoch, args.warmup_epochs, contrast_weight, align_weight,
                        reg_weight, edge_weight,
                        class_weights=class_weights if args.use_class_weight else None,
                        use_focal=args.use_focal, focal_gamma=args.focal_gamma
                    )
                    val_loss += loss.item()
            val_loss /= len(dataloader['eval'])
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), ckpt_path)
            print(f"[Validation] Epoch {epoch+1}: Val Loss = {val_loss:.4f}, Best Val Loss = {best_val_loss:.4f}")

    tqdm.write(f"Finished training, best validation loss: {best_val_loss:.4f}")

    # 加载最优模型
    print('Load best validation model:', ckpt_path)
    model.load_state_dict(torch.load(ckpt_path))
    result = test(dataloader['test'], model, dataset.num_node_features)

    run_time = datetime.now() - start_time
    formatted_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    is_noise_path = "_noise_" + str(int(args.noise_percentage * 100)) if args.add_noise else ""
    output_file = os.path.join(args.ckpt_dir, args.dataset + '_' + args.model_name + '_seed_' + str(args.seed) + is_noise_path + ".txt")

    # 打印测试结果
    print("\n=== Enhanced Test Results ===")
    print(f"F1-score:  {result['f1']}")
    print(f"Accuracy:  {result['accuracy']}")
    print(f"AUC:       {result['auc']}")
    print(f"Precision: {result['precision']}")
    print(f"Recall:    {result['recall']}")
    print(f"Run Time:  {format_timedelta(run_time)}")
    print("============================\n")

    # 写入文件
    with open(output_file, 'a') as file:
        file.write(f"{result['f1']},{result['accuracy']},{result['auc']},{result['precision']},{result['recall']}\n\n")
        file.write(f"End Time: {formatted_time}\n")
        file.write(f"Run Time: {format_timedelta(run_time)}\n")
        file.write(f"Warm-up Epochs: {args.warmup_epochs}\n")
        file.write(f"Alignment Weight: {args.align_weight}\n")
        file.write(f"Contrast Weight: {args.contrast_weight}\n")
        file.write(f"Reg Weight: {args.reg_weight}\n")
        file.write(f"Edge Weight: {args.edge_weight}\n")
        file.write(f"Test Accuracy: {result['accuracy']}\n")
        file.write(f"Test Precision: {result['precision']}\n")
        file.write(f"Test Recall: {result['recall']}\n")
        file.write(f"Test F1-score: {result['f1']}\n")
        file.write(f"Test AUC: {result['auc']}\n\n")


def main():
    parser = argparse.ArgumentParser()

    # ====== 基本设置 ======
    parser.add_argument('--dataset', type=str, default="MUTAG")
    parser.add_argument('--dataset_dir', type=str, default="./datasets")
    parser.add_argument('--model_name', type=str, default="RSCR", choices=['RSCR', 'GIN'])
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default="cuda:0")
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--data_split_ratio', nargs='+', type=float, default=[0.6,0.2,0.2])

    # ====== 随机游走参数 ======
    parser.add_argument('--num_walks', type=int, default=10)
    parser.add_argument('--walk_length', type=int, default=10)

    # ====== 噪声与对抗扰动设置 ======
    parser.add_argument('--add_noise', type=bool, default=True)
    parser.add_argument('--noise_percentage', type=float, default=0.1, help="Node feature noise ratio")
    parser.add_argument('--add_struct_perturb', type=bool, default=False, help='add structural perturbation')
    parser.add_argument('--perturb_type', type=str, default='add', choices=['add', 'remove', 'flip'], help='type of structural perturbation')
    parser.add_argument('--perturb_ratio', type=float, default=0.1, help='ratio of perturbations')

    # ====== R-SCR 超参 ======
    parser.add_argument('--tau', type=float, default=0.5)
    parser.add_argument('--M', type=int, default=8)
    parser.add_argument('--nu', type=float, default=3.0)
    parser.add_argument('--theta', type=float, default=0.5, help='legacy: used if *theta_* not provided')
    parser.add_argument('--theta_recovery', type=float, default=None)
    parser.add_argument('--theta_mhag', type=float, default=None)
    parser.add_argument('--p_m', type=float, default=0.8)
    parser.add_argument('--mh_beta', type=float, default=1.0)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--contrast_weight', type=float, default=0.5)
    parser.add_argument('--conf_metric', type=str, default='cosine', choices=['euclidean', 'cosine'])

    # ====== Warm-up 和对齐参数 ======
    parser.add_argument('--warmup_epochs', type=int, default=30)
    parser.add_argument('--align_weight', type=float, default=0.1)
    parser.add_argument('--lambda_wass', type=float, default=0.4)
    parser.add_argument('--eta_weight', type=float, default=0.4)

    # ====== 额外损失权重 ======
    parser.add_argument('--reg_weight', type=float, default=0.1)
    parser.add_argument('--edge_weight', type=float, default=0.05)
    parser.add_argument('--use_class_weight', action='store_true')
    parser.add_argument('--use_focal', action='store_true')
    parser.add_argument('--focal_gamma', type=float, default=2.0)

    # ====== 优化器与调度器 ======
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--scheduler', type=str, default='cosine', choices=['none', 'cosine', 'step'])
    parser.add_argument('--step_size', type=int, default=50)
    parser.add_argument('--step_gamma', type=float, default=0.5)

    input_args = parser.parse_args()

    # ====== 全局 args 赋值 ======
    for k, v in vars(input_args).items():
        setattr(args, k, v)
    # fill decoupled thetas from legacy if needed
    if args.theta_recovery is None:
        args.theta_recovery = args.theta
    if args.theta_mhag is None:
        args.theta_mhag = args.theta

    # checkpoint dir
    run_date = datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '_seed_' + str(args.seed)
    args.ckpt_dir = os.path.join('./results', args.dataset, args.model_name + "_enhanced", run_date)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    set_seed(args.seed)
    train()


if __name__ == '__main__':
    main()
