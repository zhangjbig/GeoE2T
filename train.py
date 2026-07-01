import os
import torch
from tqdm import tqdm
import numpy as np

from utils import (
    compute_metrics,
    plot_confusion_matrix,
    save_embeddings,
)
from sklearn.metrics import (
    f1_score,
    average_precision_score,  # PR-AUC
    roc_auc_score,            # ROC-AUC（可选参考）
)


def find_best_threshold(labels, probs):
    """
    在给定 labels / probs 上，网格搜索阈值，找 F1 最大的 threshold。
    只会在“整个训练结束之后”调用一次。
    """
    # 步长 0.05，19 个点，已经够细，计算量比 0.01 网格小很多
    thresholds = np.linspace(0.05, 0.95, 19)
    best_f1 = 0.0
    best_t = 0.5
    for t in thresholds:
        preds = (probs >= t).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t, best_f1


def train_and_evaluate(
    model,
    train_loader,
    val_loader,
    device,
    criterion,
    optimizer,
    num_epochs,
    early_stopping_patience,
    results_dir,
    model_name,
    run,
    split,
    epoch_offset: int = 0,
):
    """
    训练 + 验证主循环

    训练过程中：
      - 每个 epoch 只计算 PR-AUC / ROC-AUC / F1@0.5，用于监控训练动态。
      - 使用 PR-AUC 作为 early stopping & best model 选择的指标。
      - 不做阈值搜索。

    训练结束后：
      - 用 best_state 在完整验证集上计算：
          * 最终 PR-AUC / ROC-AUC
          * 0.5 阈值下的一套指标（含 TP/FP/TN/FN）
          * F1 最大的最佳阈值及其对应的一套指标（含 TP/FP/TN/FN）
      - 用 @best 阈值画混淆矩阵 + embeddings 可视化。

    返回:
      - best_state: 最优 epoch 的 model.state_dict()
      - history:    list[dict]，每个元素是一个 epoch 的指标，用于画曲线
      - best_metrics: 最优模型在 val 上的最终指标字典
                      （含 best_threshold, best_f1, auc, pr_auc,
                       TP/FP/TN/FN@0.5 & @best）
    """

    best_pr_auc = -float("inf")
    best_state = None
    best_metrics = None
    best_epoch = -1
    early_stopping_counter = 0

    history = []  # list[dict]，每个元素一个 epoch 记录

    for epoch in range(num_epochs):
        epoch_id = epoch_offset + epoch + 1

        # =========================
        # 训练阶段
        # =========================
        model.train()
        total_loss = 0.0
        num_batches = len(train_loader)

        with tqdm(
            total=num_batches,
            desc=f"Epoch {epoch_id} (train)",
            leave=False,
            dynamic_ncols=True,
        ) as pbar:
            for data in train_loader:
                data = data.to(device)
                optimizer.zero_grad()
                out = model(data)
                loss = criterion(out, data.y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                pbar.update(1)

        avg_train_loss = total_loss / max(num_batches, 1)

        # =========================
        # 验证阶段（只算排序 + F1@0.5）
        # =========================
        model.eval()
        all_labels = []
        all_probs = []
        all_preds_05 = []
        val_loss = 0.0

        with torch.no_grad():
            for data in val_loader:
                data = data.to(device)
                out = model(data)
                loss = criterion(out, data.y)
                val_loss += loss.item()

                probs = torch.softmax(out, dim=1).cpu().numpy()   # [N, 2]
                labels = data.y.cpu().numpy()

                all_probs.extend(probs[:, 1])                     # 正类概率 p(y=1)
                all_labels.extend(labels)

                preds_05 = (probs[:, 1] >= 0.5).astype(int)       # 固定阈值 0.5
                all_preds_05.extend(preds_05)

        val_loss /= max(len(val_loader), 1)

        all_labels_np = np.asarray(all_labels)
        all_probs_np = np.asarray(all_probs)
        all_preds_05_np = np.asarray(all_preds_05)

        # ===== 排序指标：PR-AUC / ROC-AUC =====
        try:
            pr_auc = average_precision_score(all_labels_np, all_probs_np)
        except ValueError:
            pr_auc = 0.0

        try:
            roc_auc = roc_auc_score(all_labels_np, all_probs_np)
        except ValueError:
            roc_auc = 0.0

        # ===== 固定阈值 0.5 下的 F1（仅用作 sanity-check）=====
        f1_05 = f1_score(all_labels_np, all_preds_05_np, zero_division=0)

        epoch_record = {
            "epoch": epoch_id,
            "train_loss": float(avg_train_loss),
            "val_loss": float(val_loss),
            "val_pr_auc": float(pr_auc),
            "val_roc_auc": float(roc_auc),
            "val_f1@0.5": float(f1_05),
        }
        history.append(epoch_record)

        # 打印监控信息（主看 PR-AUC）
        print(
            f"[Epoch {epoch_id:03d}] "
            f"TrainLoss={avg_train_loss:.4f}  "
            f"ValLoss={val_loss:.4f}  "
            f"PR-AUC={pr_auc:.4f}  "
            f"ROC-AUC={roc_auc:.4f}  "
            f"F1@0.5={f1_05:.4f}"
        )

        # =========================
        # Early Stopping（按 PR-AUC）
        # =========================
        # 如果你更想按 val_loss 早停，把这里改回 val_loss 逻辑即可
        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_state = model.state_dict()
            best_epoch = epoch_id
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1

        if early_stopping_counter >= early_stopping_patience:
            print(f"⏹ Early stopping at epoch {epoch_id}")
            break

    # =========================
    # 训练完成后：统一做最终评估
    # =========================

    # 兜底：如果训练过程中从未更新过 best_state，就用当前模型
    if best_state is None:
        best_state = model.state_dict()

    # 加载最优模型
    model.load_state_dict(best_state)

    # ---------- 用完整 val_loader 再跑一遍 ----------
    all_labels = []
    all_probs = []

    model.eval()
    with torch.no_grad():
        for data in val_loader:
            data = data.to(device)
            out = model(data)

            probs = torch.softmax(out, dim=1).cpu().numpy()
            labels = data.y.cpu().numpy()

            all_probs.extend(probs[:, 1])
            all_labels.extend(labels)

    all_labels_np = np.asarray(all_labels)
    all_probs_np = np.asarray(all_probs)

    # ---------- 最终排序指标 ----------
    try:
        final_pr_auc = average_precision_score(all_labels_np, all_probs_np)
    except ValueError:
        final_pr_auc = 0.0

    try:
        final_roc_auc = roc_auc_score(all_labels_np, all_probs_np)
    except ValueError:
        final_roc_auc = 0.0

    # ---------- 0.5 阈值下完整指标 ----------
    preds_05 = (all_probs_np >= 0.5).astype(int)
    metrics_05 = compute_metrics(all_labels_np, preds_05, all_probs_np)

    # ---------- 搜索最佳阈值（按 F1） ----------
    best_t, best_f1 = find_best_threshold(all_labels_np, all_probs_np)
    preds_best = (all_probs_np >= best_t).astype(int)
    metrics_best = compute_metrics(all_labels_np, preds_best, all_probs_np)

    # ---------- 汇总最终 best_metrics ----------
    best_metrics = {
        "epoch": int(best_epoch),

        # 排序指标（阈值无关）
        "auc": float(final_roc_auc),
        "pr_auc": float(final_pr_auc),

        # 最优阈值信息
        "best_threshold": float(best_t),
        "best_f1": float(best_f1),

        # 最优阈值下的分类指标
        "accuracy": float(metrics_best.get("accuracy", 0.0)),
        "precision": float(metrics_best.get("precision", 0.0)),
        "recall": float(metrics_best.get("recall", 0.0)),      # sensitivity@best
        "f1-score": float(metrics_best.get("f1-score", 0.0)),  # @best_t

        "TP@best": int(metrics_best.get("TP", 0)),
        "FP@best": int(metrics_best.get("FP", 0)),
        "TN@best": int(metrics_best.get("TN", 0)),
        "FN@best": int(metrics_best.get("FN", 0)),

        # 0.5 阈值下的混淆矩阵（对照用）
        "TP@0.5": int(metrics_05.get("TP", 0)),
        "FP@0.5": int(metrics_05.get("FP", 0)),
        "TN@0.5": int(metrics_05.get("TN", 0)),
        "FN@0.5": int(metrics_05.get("FN", 0)),
    }

    # ---------- 用 best_threshold 画最终混淆矩阵 ----------
    cm_path = os.path.join(
        results_dir,
        f"{model_name}_split{split}_run{run}_confusion.png",
    )
    plot_confusion_matrix(all_labels_np, preds_best, save_path=cm_path)

    # ---------- 最优模型下的 embeddings 可视化 ----------
    emb_path = os.path.join(
        results_dir,
        f"{model_name}_split{split}_run{run}_embeddings.png",
    )
    save_embeddings(model, val_loader, device, save_path=emb_path)

    print(f"✅ Confusion matrix saved to {cm_path}")
    print(f"✅ Embeddings visualization saved to {emb_path}")

    return best_state, history, best_metrics
