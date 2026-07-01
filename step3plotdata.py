import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from torch_geometric.utils import to_networkx

# =========================================================
# Global style (STRICTLY UNIFIED)
# =========================================================
FONT_SIZE = 9  # <<< 全局唯一字号

sns.set_theme(
    context="paper",
    style="white",
    font_scale=1.0
)

plt.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": False,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.left": True,
    "axes.spines.bottom": True,
})

# =========================================================
# Config
# =========================================================
DATASET_PATH = "data/processed/dataset.pt"
OUTDIR = "figures"

FIGSIZE_SINGLE = (4, 3)
FIGSIZE_SQUARE = (4, 4)

# Fixed axes (IDENTICAL data area)
AX_LEFT = 0.18
AX_BOTTOM = 0.18
AX_WIDTH = 0.65
AX_HEIGHT = 0.65

AX_LEFT_SQ = 0.15
AX_BOTTOM_SQ = 0.15
AX_WIDTH_SQ = 0.70
AX_HEIGHT_SQ = 0.70

# Colors
COLOR_NON = "#4C72B0"
COLOR_EPI = "#C44E52"
EDGE_COLOR = "black"

# Sample graphs
NUM_SAMPLES = 4
SAMPLE_SEED = 42

# =========================================================
# Helpers
# =========================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def create_fixed_axes(figsize, left, bottom, width, height):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([left, bottom, width, height])
    return fig, ax

def save_fig(fig, path):
    fig.savefig(path)
    plt.close(fig)

def safe_bincount(idx, minlength):
    if idx.numel() == 0:
        return torch.zeros(minlength, dtype=torch.long)
    return torch.bincount(idx, minlength=minlength)

# =========================================================
# Load dataset
# =========================================================
ensure_dir(OUTDIR)
dataset = torch.load(DATASET_PATH, weights_only=False)

# =========================================================
# Fig 1: Node count distribution
# =========================================================
node_counts = [data.num_nodes for data in dataset]

fig, ax = create_fixed_axes(FIGSIZE_SINGLE, AX_LEFT, AX_BOTTOM, AX_WIDTH, AX_HEIGHT)
sns.histplot(node_counts, bins=20, kde=True, edgecolor="black", ax=ax)
ax.set_xlabel("Number of nodes")
ax.set_ylabel("Count")
save_fig(fig, f"{OUTDIR}/fig1_node_count.png")

# =========================================================
# Fig 2: Edge count per graph
# =========================================================
edge_counts = [data.edge_index.shape[1] // 2 for data in dataset]

fig, ax = create_fixed_axes(FIGSIZE_SINGLE, AX_LEFT, AX_BOTTOM, AX_WIDTH, AX_HEIGHT)
sns.boxplot(x=edge_counts, fliersize=0, ax=ax)
sns.stripplot(x=edge_counts, color="black", size=2, alpha=0.35, ax=ax)
ax.set_xlabel("Number of edges (undirected)")
save_fig(fig, f"{OUTDIR}/fig2_edge_count.png")

# =========================================================
# Fig 3: Epitope ratio per graph
# =========================================================
epi_ratios = [data.y.sum().item() / data.num_nodes for data in dataset]

fig, ax = create_fixed_axes(FIGSIZE_SINGLE, AX_LEFT, AX_BOTTOM, AX_WIDTH, AX_HEIGHT)
sns.violinplot(y=epi_ratios, inner=None, cut=0, ax=ax)
sns.boxplot(
    y=epi_ratios,
    width=0.25,
    boxprops={"facecolor": "white"},
    medianprops={"color": "black"},
    ax=ax
)
ax.set_ylabel("Epitope ratio")
save_fig(fig, f"{OUTDIR}/fig3_epitope_ratio.png")

# =========================================================
# Fig 4: Overall class balance
# =========================================================
total_pos = sum(data.y.sum().item() for data in dataset)
total_nodes = sum(data.num_nodes for data in dataset)

fig, ax = create_fixed_axes(FIGSIZE_SINGLE, AX_LEFT, AX_BOTTOM, AX_WIDTH, AX_HEIGHT)
sns.barplot(x=["Epitope", "Non-epitope"],
            y=[total_pos, total_nodes - total_pos],
            ax=ax)
ax.set_ylabel("Number of residues")
save_fig(fig, f"{OUTDIR}/fig4_class_balance.png")

# =========================================================
# Fig 5: Node degree distribution
# =========================================================
degrees = []
for data in dataset:
    deg = safe_bincount(data.edge_index[0], data.num_nodes)
    degrees.extend(deg.tolist())

fig, ax = create_fixed_axes(FIGSIZE_SINGLE, AX_LEFT, AX_BOTTOM, AX_WIDTH, AX_HEIGHT)
sns.histplot(degrees, bins=25, edgecolor="black", ax=ax)
ax.set_yscale("log")
ax.set_xlabel("Node degree")
ax.set_ylabel("Frequency (log)")
save_fig(fig, f"{OUTDIR}/fig5_degree_dist.png")

# =========================================================
# Fig 6: Multiple sample graphs (LEGEND OUTSIDE, NO TITLE)
# =========================================================
rng = np.random.RandomState(SAMPLE_SEED)
sample_ids = rng.choice(len(dataset), size=NUM_SAMPLES, replace=False)

for i, gid in enumerate(sample_ids, start=1):
    data = dataset[gid]
    G = to_networkx(data, to_undirected=True)

    labels = data.y.cpu().numpy()
    deg = safe_bincount(data.edge_index[0], data.num_nodes).numpy()
    node_sizes = (deg + 1) * 10

    fig, ax = create_fixed_axes(
        FIGSIZE_SQUARE,
        AX_LEFT_SQ, AX_BOTTOM_SQ,
        AX_WIDTH_SQ, AX_HEIGHT_SQ
    )

    pos = nx.spring_layout(G, seed=int(gid), k=0.35)

    nx.draw_networkx_edges(G, pos, ax=ax, width=0.5,
                           alpha=0.35, edge_color=EDGE_COLOR)

    nodes_non = [n for n, l in enumerate(labels) if l == 0]
    nodes_epi = [n for n, l in enumerate(labels) if l == 1]

    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        nodelist=nodes_non,
        node_color=COLOR_NON,
        node_size=node_sizes[nodes_non],
        alpha=0.85,
        label="Non-epitope"
    )

    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        nodelist=nodes_epi,
        node_color=COLOR_EPI,
        node_size=node_sizes[nodes_epi],
        alpha=0.95,
        label="Epitope"
    )

    ax.axis("off")

    # ===== Legend OUTSIDE =====
    ax.legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0
    )

    save_fig(fig, f"{OUTDIR}/fig6_sample_graph_{i}.png")

# =========================================================
# Fig 7: Numeric node features by class
# =========================================================
numeric_idx = list(range(20, 25))
numeric_names = ["heavy_atoms", "avg_B", "rms_radius", "neighbor_cnt", "surface_flag"]

feat_epi, feat_non = [], []

for data in dataset:
    x = data.x.numpy()
    y = data.y.numpy()
    feat_epi.append(x[y == 1][:, numeric_idx])
    feat_non.append(x[y == 0][:, numeric_idx])

feat_epi = np.vstack(feat_epi)
feat_non = np.vstack(feat_non)

for j, name in enumerate(numeric_names):
    df = pd.DataFrame({
        "value": np.concatenate([feat_non[:, j], feat_epi[:, j]]),
        "class": (["Non-epitope"] * feat_non.shape[0] +
                  ["Epitope"] * feat_epi.shape[0])
    })

    fig, ax = create_fixed_axes(FIGSIZE_SINGLE, AX_LEFT, AX_BOTTOM, AX_WIDTH, AX_HEIGHT)
    sns.violinplot(data=df, x="class", y="value", inner=None, cut=0, ax=ax)
    sns.boxplot(
        data=df, x="class", y="value",
        width=0.25,
        boxprops={"facecolor": "white"},
        medianprops={"color": "black"},
        ax=ax
    )
    ax.set_xlabel("")
    ax.set_ylabel(name)
    save_fig(fig, f"{OUTDIR}/fig7_{name}.png")

print("✅ All figures generated with fixed axes, unified fonts, no titles, legends outside.")
