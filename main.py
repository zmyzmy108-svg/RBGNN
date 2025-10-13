import os
import torch
import argparse
import numpy as np
import torch.nn as nn
from tqdm import tqdm
from datetime import datetime

from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, accuracy_score
# Placeholder imports; adapt to your project structure
# from models import GNNNets
# from utils.util import set_seed, format_timedelta
# from utils.load_dataset import get_dataset, get_dataloader, get_random_walk_dataset
# from utils.configures import args


def safe_format_auc(auc_value):
    if auc_value is None or (isinstance(auc_value, float) and (np.isnan(auc_value) or np.isinf(auc_value))):
        return "nan"
    return f"{auc_value:.4f}"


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
    avg_auc = np.mean(auc_list) if auc_list else float('nan')

    return {
        'accuracy': f"{avg_acc:.4f}",
        'precision': f"{avg_precision:.4f}",
        'recall': f"{avg_recall:.4f}",
        'f1': f"{avg_f1:.4f}",
        'auc': safe_format_auc(avg_auc)
    }
