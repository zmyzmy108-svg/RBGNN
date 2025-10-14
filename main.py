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
from utils.load_dataset import get_dataset, get_dataloader
from utils.configures import args


def test(test_graph, model, old_feature_dim):
    model.eval()
    acc_list, all_labels, all_preds, all_probs = [], [], [], []

    for batch in test_graph:
        batch = batch.to(args.device)
        with torch.no_grad():
            output = model(batch)
            if isinstance(output, tuple):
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
    print("=== Training Start ===")
    print(f"Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model_name}")
    print(f"Seed: {args.seed}")
    print(f"Device: {args.device}")
    print(f"Add Noise: {args.add_noise}")
    if args.add_noise:
        print(f"Noise Percentage: {args.noise_percentage * 100:.1f}%")
    if args.add_struct_perturb:
        print(f"perturb_ratio: {args.perturb_ratio}")
    print(f"Epochs: {args.epochs}")
    print("======================\n")

    # 数据加载
    dataset = get_dataset(args.dataset_dir, args.dataset, args)
 
    hidden_dim = args.hidden_dim
    gnn_output_dim = int(dataset.num_classes)

    dataloader = get_dataloader(dataset, args.dataset, args.batch_size,
                                data_split_ratio=args.data_split_ratio, seed=args.seed)

    model = GNNNets(dataset.num_features, hidden_dim, gnn_output_dim, args).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    contrast_weight = args.contrast_weight

    pbar = tqdm(range(args.epochs), unit='epoch')
    is_noise_ckpt = "_noise_" + str(int(args.noise_percentage * 100)) if args.add_noise else ""
    ckpt_path = os.path.join(args.ckpt_dir, args.model_name + is_noise_ckpt + '_checkpoint.pth')
    best_val_loss = float('inf')

    # 训练循环
    for epoch in pbar:
        model.train()
        total_loss = 0
        for batch in dataloader['train']:
            batch = batch.to(args.device)
            optimizer.zero_grad()
            output = model(batch)
            if isinstance(output, tuple):
                logits, L_C = output
            else:
                logits = output
                L_C = torch.tensor(0.0, device=logits.device)

            ce_loss = criterion(logits, batch.y)
            loss = ce_loss + contrast_weight * L_C
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader['train'])
        pbar.set_description(f'Epoch {epoch+1}/{args.epochs}, Loss: {avg_loss:.4f}')

        # 每50轮验证一次
        if epoch % 50 == 0 and epoch > 0:
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch in dataloader['eval']:
                    batch = batch.to(args.device)
                    output = model(batch)
                    if isinstance(output, tuple):
                        logits, L_C = output
                    else:
                        logits = output
                        L_C = torch.tensor(0.0, device=logits.device)
                    ce_loss = criterion(logits, batch.y)
                    v_loss = ce_loss + contrast_weight * L_C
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
    print("\n=== Test Results ===")
    print(f"F1-score:  {result['f1']}")
    print(f"Accuracy:  {result['accuracy']}")
    print(f"AUC:       {result['auc']}")
    print(f"Precision: {result['precision']}")
    print(f"Recall:    {result['recall']}")
    print(f"Run Time:  {format_timedelta(run_time)}")
    print("====================\n")

    # 写入文件
    with open(output_file, 'a') as file:
        file.write(f"{result['f1']},{result['accuracy']},{result['auc']},{result['precision']},{result['recall']}\n\n")
        file.write(f"End Time: {formatted_time}\n")
        file.write(f"Run Time: {format_timedelta(run_time)}\n")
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
    parser.add_argument('--add_noise', type=bool, default=True)
    parser.add_argument('--noise_percentage', type=float, default=0.1)
    parser.add_argument('--add_struct_perturb', type=bool, default=True, help='add structural perturbation')
    parser.add_argument('--perturb_type', type=str, default='flip', choices=['add', 'remove', 'flip'], help='type of structural perturbation')
    parser.add_argument('--perturb_ratio', type=float, default=0.1, help='ratio of perturbations')

    # ====== R-SCR 超参 ======
    parser.add_argument('--tau', type=float, default=0.5)
    parser.add_argument('--M', type=int, default=4)
    parser.add_argument('--nu', type=float, default=3.0)
    parser.add_argument('--theta', type=float, default=0.5)
    parser.add_argument('--p_m', type=float, default=0.8)
    parser.add_argument('--mh_beta', type=float, default=1.0)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--contrast_weight', type=float, default=0.5)

    # ====== 额外损失 ======
    parser.add_argument('--lambda_wass', type=float, default=0.4)
    parser.add_argument('--eta_weight', type=float, default=0.4)
    parser.add_argument('--reg_weight', type=float, default=0.1)
    parser.add_argument('--edge_weight', type=float, default=0.1)

    input_args = parser.parse_args()

    # ====== 全局 args 赋值 ======
    for k, v in vars(input_args).items():
        setattr(args, k, v)

    # checkpoint dir
    run_date = datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '_seed_' + str(args.seed)
    args.ckpt_dir = os.path.join('./results', args.dataset, args.model_name + "_robust", run_date)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    set_seed(args.seed) 
    train()


if __name__ == '__main__':
    main()
#python main.py --dataset MUTAG --model_name RSCR --seed 42 --add_noise --noise_percentage 0.1 --add_edge_ratio 0.05 --remove_edge_ratio 0.05
# python main.py --dataset MUTAG --model_name RSCR --seed 15 --add_struct_perturb True --perturb_type flip --perturb_ratio 0.1 --add_noise True --noise_percentage 0.1
