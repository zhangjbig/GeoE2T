# check_leakage_full.py
# PyTorch 2.6+ compatible (loads PyG Data objects) + exact-duplicate + near-duplicate checks
# Usage:
#   python check_leakage_full.py
# or:
#   python check_leakage_full.py --dataset_path data/processed/dataset.pt --cosine_threshold 0.9995

import os
import hashlib
import argparse
import numpy as np
import torch

from sklearn.neighbors import NearestNeighbors


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def sha1_of_bytes(b: bytes) -> str:
    h = hashlib.sha1()
    h.update(b)
    return h.hexdigest()


def stable_graph_fingerprint(data, round_decimals=3, include_y=True) -> str:
    """
    对图做“稳定指纹”（hash），用于精确重复检查。
    - float 四舍五入：避免微小数值误差导致 hash 不同
    - edge_index 排序：避免边存储顺序影响
    """
    x = to_numpy(data.x).astype(np.float32)
    ei = to_numpy(data.edge_index).astype(np.int64)
    ea = to_numpy(data.edge_attr).astype(np.float32)

    # round float
    x = np.round(x, round_decimals)
    ea = np.round(ea, round_decimals)

    # sort edges by (src, dst)
    order = np.lexsort((ei[1], ei[0]))
    ei = ei[:, order]
    ea = ea[order]

    payload = [x.tobytes(), ei.tobytes(), ea.tobytes()]

    if include_y and hasattr(data, "y") and data.y is not None:
        y = to_numpy(data.y).astype(np.int64)
        payload.append(y.tobytes())

    return sha1_of_bytes(b"".join(payload))


def graph_summary_vector(data) -> np.ndarray:
    """
    用于“近似重复”检索的图级统计向量（轻量、无需序列/ID）。
    """
    x = to_numpy(data.x).astype(np.float32)
    ei = to_numpy(data.edge_index).astype(np.int64)
    ea = to_numpy(data.edge_attr).astype(np.float32)

    n = x.shape[0]
    e = ei.shape[1]

    if hasattr(data, "y") and data.y is not None:
        y = to_numpy(data.y).astype(np.int64)
        pos_rate = float(y.mean()) if y.size > 0 else 0.0
    else:
        pos_rate = 0.0

    # node feature stats
    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0)

    # edge feature stats
    if ea.size:
        ea_mean = ea.mean(axis=0)
        ea_std = ea.std(axis=0)
        ea_dim = ea.shape[1]
    else:
        # fallback if empty
        ea_dim = 0
        ea_mean = np.zeros((0,), dtype=np.float32)
        ea_std = np.zeros((0,), dtype=np.float32)

    vec = np.concatenate(
        [
            np.array([n, e, pos_rate], dtype=np.float32),
            x_mean.astype(np.float32),
            x_std.astype(np.float32),
            ea_mean.astype(np.float32),
            ea_std.astype(np.float32),
        ],
        axis=0,
    )
    return vec


def check_exact_duplicates(dataset, round_decimals=3):
    fp_map = {}
    for i, data in enumerate(dataset):
        fp = stable_graph_fingerprint(data, round_decimals=round_decimals, include_y=True)
        fp_map.setdefault(fp, []).append(i)

    dups = {k: v for k, v in fp_map.items() if len(v) > 1}
    return dups


def check_near_duplicates(dataset, top_k=3, cosine_threshold=0.9995):
    """
    用 summary 向量做最近邻检索，找“几乎一样”的图。
    cosine_threshold 越接近 1 越严格。
    """
    feats = np.stack([graph_summary_vector(d) for d in dataset], axis=0)

    # z-score 标准化（避免 n,e 主导）
    mu = feats.mean(axis=0, keepdims=True)
    sd = feats.std(axis=0, keepdims=True) + 1e-8
    feats_z = (feats - mu) / sd

    nn = NearestNeighbors(
        n_neighbors=min(top_k + 1, len(dataset)),
        metric="cosine",
        algorithm="auto",
    )
    nn.fit(feats_z)
    dist, idx = nn.kneighbors(feats_z, return_distance=True)

    suspicious = []
    for i in range(len(dataset)):
        for jpos in range(1, idx.shape[1]):  # skip itself
            j = int(idx[i, jpos])
            cos_sim = 1.0 - float(dist[i, jpos])
            if cos_sim >= cosine_threshold:
                suspicious.append((i, j, cos_sim))

    # 去重 pair
    uniq = {}
    for i, j, s in suspicious:
        a, b = (i, j) if i < j else (j, i)
        uniq[(a, b)] = max(uniq.get((a, b), 0.0), s)

    out = [(a, b, s) for (a, b), s in sorted(uniq.items(), key=lambda x: -x[1])]
    return out


def safe_load_dataset(dataset_path: str):
    """
    PyTorch 2.6+：默认 weights_only=True 会拒绝 Data 对象。
    对于你“自己生成”的 data/processed/dataset.pt，直接 weights_only=False 最省事。
    """
    if not os.path.isfile(dataset_path):
        raise FileNotFoundError(f"Not found: {dataset_path}")

    try:
        ds = torch.load(dataset_path, map_location="cpu", weights_only=False)
    except TypeError:
        # 兼容更老的 torch 版本（没有 weights_only 参数）
        ds = torch.load(dataset_path, map_location="cpu")
    return ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, default="data/processed/dataset.pt")
    parser.add_argument("--round_decimals", type=int, default=3)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--cosine_threshold", type=float, default=0.9995)
    parser.add_argument("--show_exact_groups", type=int, default=30)
    parser.add_argument("--show_near_pairs", type=int, default=50)
    args = parser.parse_args()

    dataset_path = args.dataset_path
    dataset = safe_load_dataset(dataset_path)

    if not isinstance(dataset, (list, tuple)):
        raise TypeError(
            f"data/processed/dataset.pt should be a list/tuple of graphs, but got: {type(dataset)}"
        )

    print(f"✅ Loaded: {dataset_path}")
    print(f"   Total graphs: {len(dataset)}")

    # -------- 1) 精确重复 --------
    dups = check_exact_duplicates(dataset, round_decimals=args.round_decimals)
    if not dups:
        print("✅ No exact duplicates found (hash-based).")
    else:
        print(f"⚠️ Found {len(dups)} exact-duplicate groups:")
        shown = 0
        for fp, ids in dups.items():
            print(f"  - idx={ids} (count={len(ids)}) fp={fp[:12]}...")
            shown += 1
            if shown >= args.show_exact_groups:
                break
        if len(dups) > args.show_exact_groups:
            print(f"  ... omitted {len(dups) - args.show_exact_groups} groups")

    # -------- 2) 近似重复 --------
    near = check_near_duplicates(
        dataset,
        top_k=args.top_k,
        cosine_threshold=args.cosine_threshold,
    )
    if not near:
        print("✅ No near-duplicates above threshold.")
    else:
        print(f"⚠️ Near-duplicate pairs (top {args.show_near_pairs}):")
        for (a, b, s) in near[: args.show_near_pairs]:
            da, db = dataset[a], dataset[b]
            na = int(da.x.size(0))
            nb = int(db.x.size(0))
            ea = int(da.edge_index.size(1))
            eb = int(db.edge_index.size(1))
            pa = float(to_numpy(da.y).mean()) if hasattr(da, "y") and da.y is not None else 0.0
            pb = float(to_numpy(db.y).mean()) if hasattr(db, "y") and db.y is not None else 0.0
            print(
                f"  - ({a}, {b}) cos_sim={s:.6f} | "
                f"nodes {na}/{nb} | edges {ea}/{eb} | pos_rate {pa:.4f}/{pb:.4f}"
            )

    print("\n✅ Done.")
    print(
        "Tip: 如果 near-duplicate 很多且相似度接近 1，说明随机 split 可能会高估泛化。"
    )
    # ===== 统计 near-duplicate 覆盖的图比例 =====
    similar_graph_ids = set()
    for a, b, s in near:
        similar_graph_ids.add(a)
        similar_graph_ids.add(b)

    num_similar = len(similar_graph_ids)
    ratio = num_similar / len(dataset)

    print("\n===== Near-duplicate coverage =====")
    print(f"Similarity threshold: {args.cosine_threshold}")
    print(f"Graphs involved in near-duplicates: {num_similar}")
    print(f"Total graphs: {len(dataset)}")
    print(f"Near-duplicate graph ratio: {ratio:.4%}")


if __name__ == "__main__":
    main()
