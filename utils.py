import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import matplotlib
matplotlib.use("Agg")  # ✅ 强制使用无界面后端，避免 Tk 相关问题
import matplotlib.pyplot as plt

import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    auc as sk_auc,
)
from sklearn.decomposition import PCA

# ========================
# 基础工具函数
# ========================

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def save_metrics(metrics_list, save_path):
    import pandas as pd
    df = pd.DataFrame(metrics_list)
    df.to_csv(save_path, index=False)
    print(f"✅ Metrics saved to {save_path}")

def compute_metrics(y_true, y_pred, y_probs):
    """
    y_true: 1D array-like, 0/1 标签
    y_pred: 1D array-like, 0/1 预测（在某个阈值下得到，比如 0.5 或 best_threshold）
    y_probs: 1D array-like, 正类概率 (P(y=1))

    返回：
      - 基本分类指标：accuracy, precision, recall, f1-score
      - 排序指标：auc (ROC-AUC), pr_auc (PR-AUC)
      - 混淆矩阵元素：TP, FP, TN, FN
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_probs = np.asarray(y_probs)

    # -------------------------
    # 混淆矩阵四个元素
    # -------------------------
    TP = int(np.sum((y_pred == 1) & (y_true == 1)))
    FP = int(np.sum((y_pred == 1) & (y_true == 0)))
    TN = int(np.sum((y_pred == 0) & (y_true == 0)))
    FN = int(np.sum((y_pred == 0) & (y_true == 1)))

    # -------------------------
    # ROC-AUC & PR-AUC（基于概率，和阈值无关）
    # -------------------------
    if len(np.unique(y_true)) > 1:
        roc_auc = roc_auc_score(y_true, y_probs)
        precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_probs)
        pr_auc = sk_auc(recall_curve, precision_curve)
    else:
        roc_auc = 0.0
        pr_auc = 0.0

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1-score": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc,
        "pr_auc": pr_auc,
        "TP": TP,
        "FP": FP,
        "TN": TN,
        "FN": FN,
    }

# ========================
# 可视化函数
# ========================

def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ Confusion matrix saved to {save_path}")

def plot_train_dynamic_curve(history, save_dir, model_name, split, run):
    ensure_dir(save_dir)
    epochs = range(1, len(history) + 1)
    metrics = history[0].keys()

    plt.figure(figsize=(8, 6))
    for metric in metrics:
        values = [epoch_metrics[metric] for epoch_metrics in history]
        plt.plot(epochs, values, label=metric)
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.legend()
    plt.title(f"Training Dynamics — {model_name} Split {split} Run {run}")
    save_path = os.path.join(save_dir, f"{model_name}_split{split}_run{run}_curve.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ Training curve saved to {save_path}")

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def save_embeddings(model, loader, device, save_path, max_samples=2000):
    """
    只采样最多 max_samples 个节点做 PCA 可视化，
    避免在内存中堆积所有样本的 embedding。
    """
    model.eval()
    sampled_embeddings = []
    sampled_labels = []
    collected = 0

    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data)                 # [N, D]
            emb = out.detach().cpu().numpy()
            lab = data.y.detach().cpu().numpy()

            # 保证形状正确
            if emb.ndim == 1:
                emb = emb.reshape(1, -1)
            if lab.ndim > 1:
                lab = lab.reshape(-1)

            n = emb.shape[0]
            remain = max_samples - collected
            if remain <= 0:
                break

            # 本 batch 中最多取 remain 个样本
            take = min(n, remain)
            idx = np.random.choice(n, size=take, replace=False)

            sampled_embeddings.append(emb[idx])
            sampled_labels.append(lab[idx])

            collected += take
            if collected >= max_samples:
                break

    if len(sampled_embeddings) == 0:
        print("⚠️ No embeddings collected, skip visualization.")
        return

    X = np.concatenate(sampled_embeddings, axis=0).astype(np.float32)
    y = np.concatenate(sampled_labels, axis=0)

    # 维度小于 2 时做个兜底
    n_components = 2 if X.shape[1] >= 2 else 1
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(X)

    plt.figure(figsize=(6, 6))
    if n_components == 2:
        scatter = plt.scatter(
            reduced[:, 0],
            reduced[:, 1],
            c=y,
            cmap="coolwarm",
            s=10,
            alpha=0.7,
        )
    else:
        scatter = plt.scatter(
            reduced[:, 0],
            np.zeros_like(reduced[:, 0]),
            c=y,
            cmap="coolwarm",
            s=10,
            alpha=0.7,
        )
    plt.legend(*scatter.legend_elements(), title="Classes")
    plt.title(f"Embedding Visualization (PCA, n={len(X)})")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ Embeddings saved to {save_path}")

# ========================
# Loss 函数 ✅
# ========================

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction="mean"):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss

class ClassBalancedLoss(nn.Module):
    def __init__(self, beta=0.9999, reduction="mean"):
        super(ClassBalancedLoss, self).__init__()
        self.beta = beta
        self.reduction = reduction

    def forward(self, logits, targets):
        num_classes = logits.size(1)
        counts = torch.bincount(targets, minlength=num_classes).float().to(logits.device)

        # effective number
        effective_num = 1.0 - torch.pow(self.beta, counts)
        class_weights = (1.0 - self.beta) / (effective_num + 1e-8)
        class_weights = class_weights / class_weights.sum()

        loss = F.cross_entropy(
            logits,
            targets,
            weight=class_weights,
            reduction=self.reduction,
        )
        return loss

class MixedLoss(nn.Module):
    def __init__(self, alpha=0.5, focal_alpha=1, focal_gamma=2, beta=0.9999, reduction="mean"):
        super(MixedLoss, self).__init__()
        self.alpha = alpha
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, reduction=reduction)
        self.cb = ClassBalancedLoss(beta=beta, reduction=reduction)

    def forward(self, logits, targets):
        return self.alpha * self.focal(logits, targets) + (1 - self.alpha) * self.cb(logits, targets)
