import os
import random
import itertools
import json
import pandas as pd
import torch
import numpy as np
from tqdm import tqdm

from dataset_utils import NodeBasedBalancedBatchLoader, stratified_split
from models import get_model
from train import train_and_evaluate
from utils import (
    ensure_dir,
    save_metrics,
    plot_train_dynamic_curve as plot_curves,
    compute_metrics,
    FocalLoss,
    ClassBalancedLoss,
    MixedLoss,
)


# =====================================
# 固定随机种子
# =====================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =====================================
# 超参数搜索空间（稍微收窄一点，更稳）
# =====================================
SEARCH_SPACE = {
    "LEARNING_RATE": [2e-3],   # 只用一个！5e-4
    "HIDDEN_DIM": [96],
    "BATCH_SIZE": [64],

}

EPOCHS = 80                    # 一般 80 + early stopping 已经足够
EARLY_STOPPING_PATIENCE = 3
SPLITS = 5
RUNS_PER_SPLIT = 1
SEED = 42
POSITIVE_OVERSAMPLE_FACTOR = 5
NEGATIVE_SAMPLE_FACTOR = 1
torch.set_num_threads(os.cpu_count())

def dynamic_alpha(pos_count, neg_count):
    """根据正负样本比例动态调整 MixedLoss 中 focal vs CB 的权重"""
    ratio = pos_count / (pos_count + neg_count + 1e-8)
    return max(0.2, min(0.8, ratio))


if __name__ == "__main__":
    print(">>> step4train.py started")

    # =====================================
    # 设备 & 结果目录
    # =====================================
    device = torch.device("cuda")
    print(f"✅ Using device: {device}")

    RESULTS_DIR = "results"
    ensure_dir(RESULTS_DIR)
    os.makedirs(os.path.join(RESULTS_DIR, "models"), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "logs"), exist_ok=True)
    # =====================================
    # 加载数据集
    # =====================================
    print("\n✅ Loading dataset...")
    dataset = torch.load("data/processed/dataset.pt", weights_only=False)

    total_pos = sum(data.y.sum().item() for data in dataset)
    total_neg = sum(data.y.shape[0] for data in dataset) - total_pos
    print(f"✅ Total dataset summary — Pos: {total_pos}, Neg: {total_neg}")

    # 这里只训主力模型（Geo-E2T，用旧名字 'ProteinGraphTransformerV2' 调用）
    #model_names = ["ProteinGraphTransformerV2"]
    model_names = [
        "GeoE2T_noedge",
        "GeoE2T_nonge",
        "GeoE2T_nogate"
    ]

    all_metrics = []

    # 构建超参数组合
    param_grid = list(itertools.product(*SEARCH_SPACE.values()))
    param_keys = list(SEARCH_SPACE.keys())

    # =====================================
    # 训练循环（多 split，多超参）
    # =====================================
    for split_seed in range(SPLITS):
        print(f"\n�� Split {split_seed + 1}/{SPLITS}")

        # 图级 stratified 划分
        train_idx, val_idx = stratified_split(dataset, split_seed)
        train_set = [dataset[i] for i in train_idx]
        val_set = [dataset[i] for i in val_idx]

        train_pos = sum(data.y.sum().item() for data in train_set)
        train_neg = sum(data.y.shape[0] for data in train_set) - train_pos
        val_pos = sum(data.y.sum().item() for data in val_set)
        val_neg = sum(data.y.shape[0] for data in val_set) - val_pos

        print(f"✅ Train set summary — Pos: {train_pos}, Neg: {train_neg}")
        print(f"✅ Val set summary   — Pos: {val_pos},  Neg: {val_neg}")

        for model_name in model_names:
            for params in tqdm(param_grid, desc=f"{model_name} Split {split_seed + 1}"):
                config = dict(zip(param_keys, params))
                batch_size = config["BATCH_SIZE"]
                hidden_dim = config["HIDDEN_DIM"]
                lr = config["LEARNING_RATE"]

                for run in range(RUNS_PER_SPLIT):
                    print(
                        f"\n⚙️ Training {model_name} Split {split_seed + 1} "
                        f"Run {run + 1} | Params: {config}"
                    )
                    # 让 split + run 一起影响随机性
                    set_seed(SEED + split_seed * 100 + run)

                    # 构建 Loader
                    train_loader = NodeBasedBalancedBatchLoader(
                        train_set,
                        batch_size=batch_size,
                        positive_oversample_factor=POSITIVE_OVERSAMPLE_FACTOR,
                        negative_sample_factor=NEGATIVE_SAMPLE_FACTOR,
                    )
                    # 验证集保持原始分布（不重采样）
                    val_loader = NodeBasedBalancedBatchLoader(
                        val_set,
                        batch_size=batch_size,
                        positive_oversample_factor=1,
                        negative_sample_factor=1,
                    )

                    # 模型构建：这里的 ProteinGraphTransformerV2 实际就是 GeoE2T
                    input_dim = dataset[0].num_node_features
                    model = get_model(model_name, input_dim, hidden_dim, 2).to(device)

                    # ✅ 使用 AdamW + weight decay 抑制过拟合
                    optimizer = torch.optim.AdamW(
                        model.parameters(),
                        lr=lr,
                        weight_decay=1e-4,
                    )

                    alpha = dynamic_alpha(train_pos, train_neg)
                    criterion = MixedLoss(
                        alpha=alpha, focal_alpha=0.75, focal_gamma=2, beta=0.9999
                    ).to(device)

                    # 约定 train_and_evaluate 返回：
                    # - best_state: 最优 epoch 的模型参数
                    # - history: 每个 epoch 的指标字典列表
                    # - metrics: 最优模型在 val 上的 summary 指标
                    best_state, history, metrics = train_and_evaluate(
                        model,
                        train_loader,
                        val_loader,
                        device,
                        criterion,
                        optimizer,
                        EPOCHS,
                        EARLY_STOPPING_PATIENCE,
                        results_dir=RESULTS_DIR,
                        model_name=model_name,
                        run=run + 1,
                        split=split_seed + 1,
                    )

                    # 画训练曲线
                    plot_curves(history, RESULTS_DIR, model_name, split_seed + 1, run + 1)

                    # ✅ 保存 history 到 JSON，方便之后分析最佳 epoch
                    history_save_dir = os.path.join(RESULTS_DIR, "logs")
                    ensure_dir(history_save_dir)
                    history_path = os.path.join(
                        history_save_dir,
                        f"{model_name}_split{split_seed + 1}_run{run + 1}"
                        f"_lr{lr}_hd{hidden_dim}_bs{batch_size}_history.json",
                    )
                    with open(history_path, "w") as f:
                        json.dump(history, f, indent=2)
                    print(f"✅ History saved to {history_path}")

                    # ✅ 保存最佳模型参数（每个组合只保存“最优”一个）
                    model_path = os.path.join(
                        RESULTS_DIR,
                        "models",
                        f"{model_name}_split{split_seed + 1}_run{run + 1}"
                        f"_best_lr{lr}_hd{hidden_dim}_bs{batch_size}.pth",
                    )
                    torch.save(best_state, model_path)
                    print(f"✅ Saved best model: {model_path}")


                    TP_b = metrics["TP@best"]
                    FP_b = metrics["FP@best"]
                    TN_b = metrics["TN@best"]
                    FN_b = metrics["FN@best"]

                    # baseline（阈值 0.5）
                    TP0 = metrics["TP@0.5"]
                    FP0 = metrics["FP@0.5"]
                    TN0 = metrics["TN@0.5"]
                    FN0 = metrics["FN@0.5"]

                    # 真实样本数
                    pos_samples = TP0 + FN0
                    neg_samples = TN0 + FP0

                    # 最佳阈值下的专业指标
                    sensitivity = TP_b / (TP_b + FN_b + 1e-8)       # Recall
                    specificity = TN_b / (TN_b + FP_b + 1e-8)
                    fpr = FP_b / (FP_b + TN_b + 1e-8)
                    fnr = FN_b / (FN_b + TP_b + 1e-8)
                    balanced_acc = (sensitivity + specificity) / 2

                    metrics_record = {
                        "Split": split_seed + 1,
                        "Run": run + 1,
                        "Model": model_name,
                        "LearningRate": lr,
                        "HiddenDim": hidden_dim,
                        "BatchSize": batch_size,

                        # ===== 排序指标（无阈值） =====
                        "PR_AUC": metrics["pr_auc"],
                        "ROC_AUC": metrics["auc"],

                        # ===== 最优阈值 =====
                        "Best_Threshold": metrics["best_threshold"],
                        "Best_F1": metrics["best_f1"],

                        # ===== 最优阈值下的分类指标 =====
                        "Accuracy_best": metrics["accuracy"],
                        "Precision_best": metrics["precision"],
                        "Recall_best": metrics["recall"],
                        "Specificity_best": specificity,
                        "BalancedAcc_best": balanced_acc,
                        "FPR_best": fpr,
                        "FNR_best": fnr,

                        # 最优阈值下的混淆矩阵
                        "TP_best": TP_b,
                        "FP_best": FP_b,
                        "TN_best": TN_b,
                        "FN_best": FN_b,

                        # ===== baseline（0.5 阈值） =====
                        "TP_0.5": TP0,
                        "FP_0.5": FP0,
                        "TN_0.5": TN0,
                        "FN_0.5": FN0,

                        # ===== 样本量 =====
                        "PosSamples": pos_samples,
                        "NegSamples": neg_samples,

                        # ===== 路径 =====
                        "ModelPath": model_path,
                        "HistoryPath": history_path,
                    }

                    csv_path = os.path.join(RESULTS_DIR, "all_metrics.csv")
                    if not os.path.exists(csv_path):
                        with open(csv_path, "w") as f:
                            f.write(",".join(metrics_record.keys()) + "\n")
                    # 写入一行结果到 CSV
                    with open("results/all_metrics.csv", "a") as f:
                        f.write(",".join([str(v) for v in metrics_record.values()]) + "\n")

                    # 写入完即可释放
                    del model, optimizer, train_loader, val_loader, best_state, history, metrics_record
    # 汇总所有 run 的指标成 CSV
    print("\n✅ Training complete. Results saved.")
