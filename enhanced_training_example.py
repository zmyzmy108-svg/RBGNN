# 增强的训练循环示例，包含warm-up机制和特征对齐
import os
import torch
import argparse
import numpy as np
import torch.nn as nn
from tqdm import tqdm
from datetime import datetime

from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, accuracy_score
from models import GNNNets
from utils.util import set_seed, format_timedelta
from utils.load_dataset import get_dataset, get_dataloader, get_random_walk_dataset
from utils.configures import args


def test(test_graph, model, old_feature_dim):
    model.eval()
    acc_list, all_labels, all_preds, all_probs = [], [], [], []

    for batch in test_graph:
        batch = batch.to(args.device)
        with torch.no_grad():
            output = model(batch)
            if isinstance(output, tuple):
                if len(output) == 2:
                    logits, _ = output
                else:
                    logits, _, _, _ = output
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
        print(f"Edge Add Ratio: {args.add_edge_ratio}, Edge Remove Ratio: {args.remove_edge_ratio}")
    print(f"Epochs: {args.epochs}")
    print("============================================================\n")

    # 数据加载
    dataset = get_dataset(args.dataset_dir, args.dataset, args)
    dataset = get_random_walk_dataset(dataset, args)
    hidden_dim = args.hidden_dim
    gnn_output_dim = int(dataset.num_classes)

    dataloader = get_dataloader(dataset, args.dataset, args.batch_size,
                                data_split_ratio=args.data_split_ratio, seed=args.seed)

    model = GNNNets(dataset.num_features, hidden_dim, gnn_output_dim, args).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    contrast_weight = args.contrast_weight
    align_weight = args.align_weight  # 新增对齐损失权重

    pbar = tqdm(range(args.epochs), unit='epoch')
    is_noise_ckpt = "_noise_" + str(int(args.noise_percentage * 100)) if args.add_noise else ""
    ckpt_path = os.path.join(args.ckpt_dir, args.model_name + is_noise_ckpt + '_checkpoint.pth')
    best_val_loss = float('inf')

    # 存储更新后的特征用于下一轮迭代
    updated_features_storage = {}

    # 训练循环
    for epoch in pbar:
        model.train()
        model.update_epoch(epoch)  # 更新当前epoch用于warm-up判断
        
        total_loss = 0
        total_ce_loss = 0
        total_contrast_loss = 0
        total_align_loss = 0
        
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
            else:
                logits = output
                L_C = torch.tensor(0.0, device=logits.device)
                L_align = torch.tensor(0.0, device=logits.device)

            # 计算损失
            ce_loss = criterion(logits, batch.y)
            
            # Warm-up阶段：只使用分类损失
            if epoch <= args.warmup_epochs:
                loss = ce_loss
            else:
                # Warm-up后：加入对比损失和对齐损失
                loss = ce_loss + contrast_weight * L_C + align_weight * L_align
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_ce_loss += ce_loss.item()
            total_contrast_loss += L_C.item()
            total_align_loss += L_align.item()

        avg_loss = total_loss / len(dataloader['train'])
        avg_ce = total_ce_loss / len(dataloader['train'])
        avg_contrast = total_contrast_loss / len(dataloader['train'])
        avg_align = total_align_loss / len(dataloader['train'])
        
        # 更新进度条描述
        if epoch <= args.warmup_epochs:
            pbar.set_description(f'Epoch {epoch+1}/{args.epochs} [Warm-up] Loss: {avg_loss:.4f}')
        else:
            pbar.set_description(f'Epoch {epoch+1}/{args.epochs} Loss: {avg_loss:.4f} (CE: {avg_ce:.4f}, C: {avg_contrast:.4f}, A: {avg_align:.4f})')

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
                            logits, L_C, L_align, _ = output
                        else:
                            logits, L_C = output
                            L_align = torch.tensor(0.0, device=logits.device)
                    else:
                        logits = output
                        L_C = torch.tensor(0.0, device=logits.device)
                        L_align = torch.tensor(0.0, device=logits.device)
                    
                    ce_loss = criterion(logits, batch.y)
                    if epoch <= args.warmup_epochs:
                        v_loss = ce_loss
                    else:
                        v_loss = ce_loss + contrast_weight * L_C + align_weight * L_align
                    val_loss += v_loss.item()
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
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default="cuda:0")
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--data_split_ratio', nargs='+', type=float, default=[0.6,0.2,0.2])

    # ====== 随机游走参数 ======
    parser.add_argument('--num_walks', type=int, default=10)
    parser.add_argument('--walk_length', type=int, default=10)

    # ====== 噪声与对抗扰动 ======
    parser.add_argument('--add_noise', action='store_true')
    parser.add_argument('--noise_percentage', type=float, default=0.1)
    parser.add_argument('--add_edge_ratio', type=float, default=0.1)
    parser.add_argument('--remove_edge_ratio', type=float, default=0.1)
    parser.add_argument('--targeted', action='store_true')

    # ====== R-SCR 超参 ======
    parser.add_argument('--tau', type=float, default=0.5)
    parser.add_argument('--M', type=int, default=4)
    parser.add_argument('--nu', type=float, default=3.0)
    parser.add_argument('--theta', type=float, default=0.5)
    parser.add_argument('--p_m', type=float, default=0.8)
    parser.add_argument('--mh_beta', type=float, default=1.0)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--contrast_weight', type=float, default=0.5)

    # ====== Warm-up 和对齐参数 ======
    parser.add_argument('--warmup_epochs', type=int, default=50)
    parser.add_argument('--align_weight', type=float, default=0.1)
    parser.add_argument('--lambda_wass', type=float, default=0.4)
    parser.add_argument('--eta_weight', type=float, default=0.4)

    # ====== 额外损失 ======
    parser.add_argument('--reg_weight', type=float, default=0.1)
    parser.add_argument('--edge_weight', type=float, default=0.1)

    input_args = parser.parse_args()

    # ====== 全局 args 赋值 ======
    for k, v in vars(input_args).items():
        setattr(args, k, v)

    # checkpoint dir
    run_date = datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '_seed_' + str(args.seed)
    args.ckpt_dir = os.path.join('./results', args.dataset, args.model_name + "_enhanced", run_date)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    set_seed(args.seed)
    train()


if __name__ == '__main__':
    main()