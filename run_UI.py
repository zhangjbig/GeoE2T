import os
import json
import ctypes


def enable_windows_hidpi():
    """Enable crisp per-monitor rendering on Windows before Tk initializes."""
    if os.name != "nt":
        return "Native"

    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return "Per-Monitor V2"
    except Exception:
        pass

    try:
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return "Per-Monitor"
    except Exception:
        pass

    try:
        ctypes.windll.user32.SetProcessDPIAware()
        return "System DPI Aware"
    except Exception:
        return "Legacy"


WINDOWS_DPI_MODE = enable_windows_hidpi()
import argparse
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Bio.PDB import PDBParser, NeighborSearch
from torch_geometric.data import Data
from torch_geometric.nn import TransformerConv


# =========================================================
# 1. GeoE2T model definition
# =========================================================
class GeoE2T(nn.Module):
    """
    Geo-E2T (Edge-aware Epitope Transformer)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        raw_edge_dim: int = 5,
        edge_hidden_dim: Optional[int] = None,
        geo_dim: Optional[int] = None,
        gate_hidden: int = 128,
        dropout_rate: float = 0.4,
    ):
        super().__init__()

        if edge_hidden_dim is None:
            edge_hidden_dim = max(16, hidden_dim // 2)
        if geo_dim is None:
            geo_dim = max(16, hidden_dim // 2)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.raw_edge_dim = raw_edge_dim
        self.edge_hidden_dim = edge_hidden_dim
        self.geo_dim = geo_dim

        # Node feature projection
        self.node_proj = nn.Linear(input_dim, hidden_dim)

        # Edge feature encoding
        self.edge_mlp = nn.Sequential(
            nn.Linear(raw_edge_dim, edge_hidden_dim),
            nn.ReLU(),
            nn.Linear(edge_hidden_dim, edge_hidden_dim),
            nn.ReLU(),
        )

        # Neighborhood Geometry Encoder
        self.geo_mlp = nn.Sequential(
            nn.Linear(hidden_dim + edge_hidden_dim, geo_dim),
            nn.ReLU(),
            nn.Linear(geo_dim, hidden_dim),
            nn.ReLU(),
        )

        # Three TransformerConv layers
        self.conv1 = TransformerConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=4,
            concat=True,
            edge_dim=edge_hidden_dim,
        )
        self.norm1 = nn.LayerNorm(4 * hidden_dim)

        self.conv2 = TransformerConv(
            in_channels=4 * hidden_dim,
            out_channels=hidden_dim,
            heads=4,
            concat=True,
            edge_dim=edge_hidden_dim,
        )
        self.norm2 = nn.LayerNorm(4 * hidden_dim)

        self.conv3 = TransformerConv(
            in_channels=4 * hidden_dim,
            out_channels=hidden_dim,
            heads=2,
            concat=False,
            edge_dim=edge_hidden_dim,
        )
        self.norm3 = nn.LayerNorm(hidden_dim)

        # gate: [x_geo, surface_flag] -> hidden_dim
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 1, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, hidden_dim),
        )

        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def neighborhood_geometry_encoder(self, x, edge_index, edge_geo):
        """
        x: [N, hidden_dim]
        edge_geo: [E, edge_hidden_dim]
        edge_index: [2, E]
        """
        row = edge_index[0]
        N = x.size(0)

        agg = torch.zeros(
            N, edge_geo.size(1),
            device=x.device,
            dtype=x.dtype
        )
        agg.index_add_(0, row, edge_geo)

        deg = torch.bincount(row, minlength=N).float().to(x.device).unsqueeze(1)
        agg = agg / (deg + 1e-8)

        geo_input = torch.cat([x, agg], dim=-1)
        x_geo = self.geo_mlp(geo_input)
        return x_geo

    def forward(self, data):
        x_raw = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        # 1) Encode nodes and edges
        x = self.node_proj(x_raw)
        edge_geo = self.edge_mlp(edge_attr)

        # 2) TransformerConv blocks
        x1 = self.conv1(x, edge_index, edge_attr=edge_geo)
        x1 = F.relu(self.norm1(x1))
        x1 = self.dropout(x1)

        x2 = self.conv2(x1, edge_index, edge_attr=edge_geo)
        x2 = F.relu(self.norm2(x2))
        x2 = self.dropout(x2)

        x3 = self.conv3(x2, edge_index, edge_attr=edge_geo)
        x3 = F.relu(self.norm3(x3))
        x3 = self.dropout(x3)

        # 3) Neighborhood Geometry Encoder
        x_geo = self.neighborhood_geometry_encoder(x3, edge_index, edge_geo)

        # 4) gate with surface_flag
        surface_flag = x_raw[:, -1:].clone()
        gate_input = torch.cat([x_geo, surface_flag], dim=-1)
        gate = torch.sigmoid(self.gate_mlp(gate_input))

        # 5) Fuse geometry and transformer features
        x_out = gate * x_geo + (1.0 - gate) * x3
        x_out = self.dropout(x_out)

        # 6) Output logits
        logits = self.fc(x_out)
        return logits


# =========================================================
# 2. Basic configuration
# =========================================================
AA_LIST = [
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS',
    'GLU', 'GLN', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO',
    'SER', 'THR', 'TRP', 'TYR', 'VAL'
]


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def residue_one_hot(resname: str) -> List[int]:
    one_hot = [0] * len(AA_LIST)
    if resname in AA_LIST:
        one_hot[AA_LIST.index(resname)] = 1
    return one_hot


# =========================================================
# 3. Residue numerical features consistent with training
# =========================================================
def compute_residue_features(
    residue,
    center,
    neighbor_search,
    neighbor_radius: float = 5.0,
    surface_neighbor_cutoff: int = 6
):
    """
    Returns:
    [heavy_atom_count, avg_bfactor, rms_radius, neighbor_count, surface_flag]
    """
    heavy_atom_count = sum(1 for atom in residue if atom.element != 'H')

    b_factors = [atom.bfactor for atom in residue]
    avg_bfactor = float(np.mean(b_factors)) if b_factors else 0.0

    coords = np.array([atom.coord for atom in residue], dtype=np.float32)
    rms_radius = (
        float(np.sqrt(np.mean(np.sum((coords - center) ** 2, axis=1))))
        if len(coords) > 0 else 0.0
    )

    neighbors = neighbor_search.search(center, neighbor_radius, level='R')
    neighbor_count = len(neighbors) - 1 if residue in neighbors else len(neighbors)

    surface_flag = 1 if neighbor_count < surface_neighbor_cutoff else 0

    return [heavy_atom_count, avg_bfactor, rms_radius, neighbor_count, surface_flag]


# =========================================================
# 4. Build an inference graph from target protein chains only
# =========================================================
def build_inference_graph_from_pdb(
    pdb_file: str,
    target_chains: List[str],
    distance_threshold: float = 5.0,
    neighbor_radius: float = 5.0,
    surface_neighbor_cutoff: int = 6,
    raw_edge_dim: int = 5
) -> Tuple[Data, List[dict], np.ndarray]:
    """
    Graph construction must match the training pipeline:
      x = one_hot(20) + 5 numeric features  -> 25 dimensions
      edge_attr = [dist, dir_x, dir_y, dir_z, relative_index] -> 5 dimensions
    """
    parser = PDBParser(QUIET=True, PERMISSIVE=True)
    structure = parser.get_structure('protein', pdb_file)
    model = structure[0]

    all_atoms = list(model.get_atoms())
    neighbor_search = NeighborSearch(all_atoms)

    residue_meta = []
    node_features = []
    ca_positions = []

    idx = 0
    for chain in model:
        if chain.id not in target_chains:
            continue

        for residue in chain.get_residues():
            # Keep standard residues only
            if residue.id[0] != ' ':
                continue

            atom_coords = np.array([atom.coord for atom in residue], dtype=np.float32)
            if len(atom_coords) == 0:
                continue

            center = atom_coords.mean(axis=0)
            ca_coord = next((atom.coord for atom in residue if atom.get_id() == 'CA'), center)

            one_hot = residue_one_hot(residue.resname)
            numeric_feats = compute_residue_features(
                residue,
                center,
                neighbor_search,
                neighbor_radius=neighbor_radius,
                surface_neighbor_cutoff=surface_neighbor_cutoff
            )
            feature_vec = one_hot + numeric_feats

            node_features.append(feature_vec)
            ca_positions.append(ca_coord)

            residue_meta.append({
                "node_index": idx,
                "chain": chain.id,
                "residue_number": int(residue.id[1]),
                "icode": str(residue.id[2]).strip(),
                "resname3": residue.resname
            })
            idx += 1

    if len(node_features) == 0:
        raise ValueError("No residues were extracted from the selected target chains. Check target_chains.")

    node_features = torch.tensor(node_features, dtype=torch.float)
    ca_positions_np = np.array(ca_positions, dtype=np.float32)

    edge_index = []
    edge_attr = []

    for i in range(len(ca_positions_np)):
        for j in range(i + 1, len(ca_positions_np)):
            vec_ij = ca_positions_np[j] - ca_positions_np[i]
            dist = np.linalg.norm(vec_ij)

            if dist <= distance_threshold:
                direction = vec_ij / (dist + 1e-8)
                direction = direction.tolist()
                relative_index = j - i

                forward_features = [dist] + direction + [relative_index]
                reverse_features = [dist] + (-np.array(direction)).tolist() + [-relative_index]

                if raw_edge_dim < 5:
                    forward_features = forward_features[:raw_edge_dim]
                    reverse_features = reverse_features[:raw_edge_dim]
                elif raw_edge_dim > 5:
                    padding = [0.0] * (raw_edge_dim - 5)
                    forward_features = forward_features + padding
                    reverse_features = reverse_features + padding

                # i -> j
                edge_index.append([i, j])
                edge_attr.append(forward_features)

                # j -> i
                edge_index.append([j, i])
                edge_attr.append(reverse_features)

    if len(edge_index) == 0:
        raise ValueError("No graph edges were created. Check the distance threshold.")

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    data = Data(
        x=node_features,
        edge_index=edge_index,
        edge_attr=edge_attr
    )

    return data, residue_meta, ca_positions_np


# =========================================================
# 5. Model loading and inference
# =========================================================
def load_model(
    model_path: str,
    input_dim: int,
    hidden_dim: int,
    device: torch.device,
    output_dim: int = 2,
    raw_edge_dim: int = 5,
    edge_hidden_dim: Optional[int] = None,
    geo_dim: Optional[int] = None,
    gate_hidden: int = 128,
    dropout_rate: float = 0.4
):
    model = GeoE2T(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        raw_edge_dim=raw_edge_dim,
        edge_hidden_dim=edge_hidden_dim,
        geo_dim=geo_dim,
        gate_hidden=gate_hidden,
        dropout_rate=dropout_rate
    ).to(device)

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


@torch.no_grad()
def predict_probabilities(
    model,
    data: Data,
    device: torch.device,
    positive_class_index: int = 1
):
    data = data.to(device)
    logits = model(data)
    if positive_class_index < 0 or positive_class_index >= logits.shape[1]:
        raise ValueError(
            f"Positive class index {positive_class_index} is outside the model output range 0-{logits.shape[1] - 1}."
        )
    probs = torch.softmax(logits, dim=1)[:, positive_class_index].detach().cpu().numpy()
    return probs


# =========================================================
# 6. Save prediction tables
# =========================================================
def save_prediction_csv(residue_meta, probs, threshold, out_csv):
    rows = []
    for meta, prob in zip(residue_meta, probs):
        rows.append({
            "NodeIndex": meta["node_index"],
            "Chain": meta["chain"],
            "ResidueNumber": meta["residue_number"],
            "InsertionCode": meta["icode"],
            "ResidueName3": meta["resname3"],
            "Probability": float(prob),
            "PredLabel": int(prob >= threshold)
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


# =========================================================
# 7. Probability curve
# =========================================================
def plot_probability_curve(df, out_png, threshold=0.5, dpi=300):
    plot_df = df.copy().reset_index(drop=True)

    plt.figure(figsize=(14, 4))
    plt.plot(np.arange(1, len(plot_df) + 1), plot_df["Probability"].values, linewidth=2)
    plt.axhline(threshold, linestyle="--", linewidth=1.2)
    plt.xlabel("Residue order")
    plt.ylabel("Predicted epitope probability")
    plt.title("Residue-level epitope probability")
    plt.tight_layout()
    plt.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close()


# =========================================================
# 8. Python 3D structure plot with highlighted epitopes
# =========================================================
def draw_structure_with_epitopes(
    coords: np.ndarray,
    df: pd.DataFrame,
    out_png: str,
    threshold: float = 0.5,
    elev: float = 20,
    azim: float = 45,
    dpi: int = 300
):
    pos_mask = df["Probability"].values >= threshold

    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Backbone trace
    ax.plot(x, y, z, linewidth=2.0, color="lightgray", alpha=0.95)

    # All residues
    ax.scatter(x, y, z, s=18, color="gray", alpha=0.85)

    # Predicted epitopes
    ax.scatter(
        x[pos_mask], y[pos_mask], z[pos_mask],
        s=90, color="red", edgecolors="darkred", linewidths=0.9, alpha=1.0
    )

    # Label positive residues
    pos_df = df[pos_mask].reset_index(drop=True)
    pos_coords = coords[pos_mask]
    for i in range(len(pos_df)):
        ax.text(
            pos_coords[i, 0],
            pos_coords[i, 1],
            pos_coords[i, 2],
            str(int(pos_df.loc[i, "ResidueNumber"])),
            color="darkred",
            fontsize=8
        )

    ax.view_init(elev=elev, azim=azim)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.grid(False)

    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    ax.set_title("Predicted epitopes mapped on protein structure", pad=18)
    plt.tight_layout()
    plt.savefig(out_png, dpi=dpi, bbox_inches="tight", transparent=True)
    plt.close()


def draw_structure_two_views(
    coords,
    df,
    out_png,
    threshold=0.5,
    elev=20,
    azim1=45,
    azim2=135,
    dpi=300
):
    pos_mask = df["Probability"].values >= threshold

    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    fig = plt.figure(figsize=(14, 6))

    for idx, (view_elev, azim) in enumerate([(elev, azim1), (elev, azim2)], start=1):
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        ax.plot(x, y, z, linewidth=2.0, color="lightgray", alpha=0.95)
        ax.scatter(x, y, z, s=18, color="gray", alpha=0.85)
        ax.scatter(
            x[pos_mask], y[pos_mask], z[pos_mask],
            s=90, color="red", edgecolors="darkred", linewidths=0.9, alpha=1.0
        )

        ax.view_init(elev=view_elev, azim=azim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.grid(False)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

    plt.suptitle("Predicted epitope residues on protein structure", y=0.95)
    plt.tight_layout()
    plt.savefig(out_png, dpi=dpi, bbox_inches="tight", transparent=True)
    plt.close()
# =========================================================
# 7b. Wrapped sequence heat strip
def plot_sequence_heatstrip_wrapped(df, out_png, threshold=0.5, wrap=80, dpi=300):
    """
    Wrapped sequence heat-strip plot:
    - Below threshold: gray
    - At or above threshold: red gradient
    - Label residues at or above the threshold only
    - Wrap automatically using the selected row length
    - Arrange labels compactly in two levels
    """

    AA3_to_AA1 = {
        "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C",
        "GLU":"E","GLN":"Q","GLY":"G","HIS":"H","ILE":"I",
        "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P",
        "SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"
    }

    probs = df["Probability"].values
    N = len(probs)
    n_rows = int(np.ceil(N / wrap))

    # Increase canvas height for each wrapped row
    fig_h = max(1, n_rows * 1)
    fig_w = max(1, wrap * 0.05)
    fig, axes = plt.subplots(n_rows, 1, figsize=(fig_w, fig_h), squeeze=False)
    axes = axes.flatten()

    for row_idx in range(n_rows):
        ax = axes[row_idx]

        start = row_idx * wrap
        end = min((row_idx + 1) * wrap, N)

        seg_df = df.iloc[start:end].reset_index(drop=True)
        seg_probs = seg_df["Probability"].values
        seg_len = len(seg_df)

        colors = []
        for p in seg_probs:
            if p < threshold:
                colors.append((0.85, 0.85, 0.85))
            else:
                red_intensity = (p - threshold) / (1 - threshold + 1e-8)
                colors.append((1.0, 0.35 * (1 - red_intensity), 0.35 * (1 - red_intensity)))

        # Heat strip
        for i, c in enumerate(colors):
            ax.add_patch(plt.Rectangle((i, 0), 1, 0.42, color=c, ec=None))

        # Compact two-level labels
        label_positions = [0.62, 0.82]
        placed_x = {0: [], 1: []}
        min_sep = 1.6  # Compact spacing

        for i, row in seg_df.iterrows():
            p = row["Probability"]
            if p < threshold:
                continue

            aa1 = AA3_to_AA1.get(row["ResidueName3"], "X")
            x = i + 0.5

            chosen_level = None
            for level in range(len(label_positions)):
                if all(abs(x - prev_x) >= min_sep for prev_x in placed_x[level]):
                    chosen_level = level
                    placed_x[level].append(x)
                    break

            if chosen_level is None:
                # If both levels are crowded, use the less populated one
                chosen_level = 0 if len(placed_x[0]) <= len(placed_x[1]) else 1
                placed_x[chosen_level].append(x)

            y_text = label_positions[chosen_level]
            y_line_end = y_text - 0.045

            # Leader line
            ax.plot([x, x], [0.42, y_line_end], color="black", linewidth=0.45, alpha=0.8)

            # Residue letter
            ax.text(
                x, y_text, aa1,
                ha="center", va="center",
                fontsize=7.5, fontweight="normal", color="black"
            )

        # Residue range shown on the left
        ax.text(
            -2.2, 0.21,
            f"{start + 1}-{end}",
            ha="right", va="center",
            fontsize=8
        )

        ax.set_xlim(0, seg_len)
        ax.set_ylim(0, 0.95)
        ax.set_yticks([])

        # Display global residue order on the x-axis
        tick_positions = np.arange(0, seg_len, 10)
        tick_labels = [str(start + t + 1) for t in tick_positions]
        ax.set_xticks(tick_positions + 0.5)
        ax.set_xticklabels(tick_labels, fontsize=7)

        # Hide unnecessary spines
        for spine in ["left", "right", "top"]:
            ax.spines[spine].set_visible(False)

        if row_idx != n_rows - 1:
            ax.spines["bottom"].set_visible(False)

    axes[0].set_title("Residue-level epitope probability map", fontsize=11, pad=8)
    axes[-1].set_xlabel("Residue position", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close()

# =========================================================
# 9. Graphical interface and execution workflow
# =========================================================
import queue
import subprocess
import sys
import threading
import traceback
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText


@dataclass
class PredictionConfig:
    pdb: str
    model_path: str
    outdir: str
    target_chains: str
    hidden_dim: int = 96
    edge_hidden_dim: Optional[int] = None
    geo_dim: Optional[int] = None
    gate_hidden: int = 128
    dropout_rate: float = 0.4
    output_dim: int = 2
    positive_class_index: int = 1
    raw_edge_dim: int = 5
    threshold: float = 0.5
    distance_threshold: float = 5.0
    neighbor_radius: float = 5.0
    surface_neighbor_cutoff: int = 6
    top_n: int = 20
    heatstrip_wrap: int = 80
    image_dpi: int = 300
    structure_elev: float = 20.0
    structure_azim: float = 45.0
    two_view_elev: float = 20.0
    two_view_azim1: float = 45.0
    two_view_azim2: float = 135.0
    device_choice: str = "auto"


def choose_device(device_choice: str) -> torch.device:
    choice = device_choice.strip().lower()
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected, but no available CUDA device was detected.")
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_chain_ids(pdb_file: str) -> List[str]:
    parser = PDBParser(QUIET=True, PERMISSIVE=True)
    structure = parser.get_structure("protein", pdb_file)
    model = structure[0]
    chain_ids = []
    for chain in model:
        has_standard_residue = any(residue.id[0] == " " for residue in chain.get_residues())
        if has_standard_residue:
            chain_ids.append(chain.id)
    return chain_ids


def normalize_state_dict(state_dict):
    if isinstance(state_dict, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = state_dict.get(key)
            if isinstance(value, dict):
                state_dict = value
                break

    if not isinstance(state_dict, dict):
        raise TypeError("The model file does not contain a recognizable state_dict.")

    if state_dict and all(str(k).startswith("module.") for k in state_dict.keys()):
        state_dict = {str(k)[7:]: v for k, v in state_dict.items()}

    return state_dict


def load_model(
    model_path: str,
    input_dim: int,
    hidden_dim: int,
    device: torch.device,
    output_dim: int = 2,
    raw_edge_dim: int = 5,
    edge_hidden_dim: Optional[int] = None,
    geo_dim: Optional[int] = None,
    gate_hidden: int = 128,
    dropout_rate: float = 0.4
):
    model = GeoE2T(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        raw_edge_dim=raw_edge_dim,
        edge_hidden_dim=edge_hidden_dim,
        geo_dim=geo_dim,
        gate_hidden=gate_hidden,
        dropout_rate=dropout_rate
    ).to(device)

    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location=device)

    state_dict = normalize_state_dict(state_dict)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def run_prediction(config: PredictionConfig, log):
    ensure_dir(config.outdir)

    device = choose_device(config.device_choice)
    log(f"Using device: {device}")

    target_chains = [c.strip() for c in config.target_chains.split("|") if c.strip()]
    if not target_chains:
        raise ValueError("Target chains cannot be empty. Separate multiple chains with |, for example A|B.")
    log(f"Target chains used for inference: {target_chains}")

    log("Parsing the PDB file and building the graph...")
    data, residue_meta, coords = build_inference_graph_from_pdb(
        pdb_file=config.pdb,
        target_chains=target_chains,
        distance_threshold=config.distance_threshold,
        neighbor_radius=config.neighbor_radius,
        surface_neighbor_cutoff=config.surface_neighbor_cutoff,
        raw_edge_dim=config.raw_edge_dim
    )

    log(
        "Graph built successfully | "
        f"Nodes: {data.x.shape[0]} | "
        f"Edges: {data.edge_index.shape[1]} | "
        f"Node dim: {data.x.shape[1]} | "
        f"Edge dim: {data.edge_attr.shape[1]}"
    )

    log("Loading the model...")
    model = load_model(
        model_path=config.model_path,
        input_dim=data.x.shape[1],
        hidden_dim=config.hidden_dim,
        device=device,
        output_dim=config.output_dim,
        raw_edge_dim=config.raw_edge_dim,
        edge_hidden_dim=config.edge_hidden_dim,
        geo_dim=config.geo_dim,
        gate_hidden=config.gate_hidden,
        dropout_rate=config.dropout_rate
    )
    log(f"Loaded model from: {config.model_path}")

    log("Running residue-level epitope prediction...")
    probs = predict_probabilities(
        model, data, device, positive_class_index=config.positive_class_index
    )

    pred_csv = os.path.join(config.outdir, "residue_predictions.csv")
    df = save_prediction_csv(residue_meta, probs, config.threshold, pred_csv)
    log(f"Saved prediction table: {pred_csv}")

    top_csv = os.path.join(config.outdir, f"top{config.top_n}_epitopes.csv")
    df.sort_values("Probability", ascending=False).head(config.top_n).to_csv(top_csv, index=False)
    log(f"Saved top{config.top_n} table: {top_csv}")

    prob_png = os.path.join(config.outdir, "probability_curve.png")
    plot_probability_curve(
        df, prob_png, threshold=config.threshold, dpi=config.image_dpi
    )
    log(f"Saved probability plot: {prob_png}")

    heat_png = os.path.join(config.outdir, "sequence_heatstrip.png")
    plot_sequence_heatstrip_wrapped(
        df,
        heat_png,
        threshold=config.threshold,
        wrap=config.heatstrip_wrap,
        dpi=config.image_dpi
    )
    log(f"Saved sequence heatstrip: {heat_png}")

    structure_png = os.path.join(config.outdir, "epitope_structure.png")
    draw_structure_with_epitopes(
        coords,
        df,
        structure_png,
        threshold=config.threshold,
        elev=config.structure_elev,
        azim=config.structure_azim,
        dpi=config.image_dpi
    )
    log(f"Saved structure plot: {structure_png}")

    structure_2view_png = os.path.join(config.outdir, "epitope_structure_two_views.png")
    draw_structure_two_views(
        coords,
        df,
        structure_2view_png,
        threshold=config.threshold,
        elev=config.two_view_elev,
        azim1=config.two_view_azim1,
        azim2=config.two_view_azim2,
        dpi=config.image_dpi
    )
    log(f"Saved two-view structure plot: {structure_2view_png}")

    cfg = {
        "pdb": config.pdb,
        "model_path": config.model_path,
        "outdir": config.outdir,
        "target_chains": config.target_chains,
        "hidden_dim": config.hidden_dim,
        "edge_hidden_dim": config.edge_hidden_dim,
        "geo_dim": config.geo_dim,
        "gate_hidden": config.gate_hidden,
        "dropout_rate": config.dropout_rate,
        "output_dim": config.output_dim,
        "positive_class_index": config.positive_class_index,
        "raw_edge_dim": config.raw_edge_dim,
        "threshold": config.threshold,
        "distance_threshold": config.distance_threshold,
        "neighbor_radius": config.neighbor_radius,
        "surface_neighbor_cutoff": config.surface_neighbor_cutoff,
        "top_n": config.top_n,
        "heatstrip_wrap": config.heatstrip_wrap,
        "image_dpi": config.image_dpi,
        "structure_elev": config.structure_elev,
        "structure_azim": config.structure_azim,
        "two_view_elev": config.two_view_elev,
        "two_view_azim1": config.two_view_azim1,
        "two_view_azim2": config.two_view_azim2,
        "device_choice": config.device_choice,
        "device": str(device),
        "node_dim": int(data.x.shape[1]),
        "edge_dim": int(data.edge_attr.shape[1]),
        "target_chains_used": target_chains
    }

    config_json = os.path.join(config.outdir, "run_config.json")
    with open(config_json, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    log(f"Saved run configuration: {config_json}")

    pos_df = df[df["Probability"] >= config.threshold].copy()
    pos_df = pos_df.sort_values("Probability", ascending=False).reset_index(drop=True)

    log("")
    log("=== Summary ===")
    log(f"Total residues: {len(df)}")
    log(f"Predicted epitope residues (threshold={config.threshold}): {len(pos_df)}")
    if len(pos_df) > 0:
        log(
            pos_df[["Chain", "ResidueNumber", "ResidueName3", "Probability"]]
            .head(20)
            .to_string(index=False)
        )

    output_files = [
        pred_csv,
        top_csv,
        prob_png,
        heat_png,
        structure_png,
        structure_2view_png,
        config_json
    ]

    return {
        "all_predictions": df,
        "positive_predictions": pos_df,
        "output_files": output_files,
        "outdir": config.outdir,
        "device": str(device)
    }


def open_path(path: str):
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    if sys.platform.startswith("win"):
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


class GeoE2TApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self._configure_hidpi_scaling()
        self.title("GeoE2T Epitope Prediction Studio")
        self.geometry("1240x820")
        self.minsize(1040, 700)
        self.configure(bg="#F3F6FB")

        self.event_queue = queue.Queue()
        self.worker = None
        self.latest_result = None

        self.pdb_var = tk.StringVar()
        self.model_var = tk.StringVar()
        self.outdir_var = tk.StringVar(value=str(Path.cwd() / "epitope_prediction_output"))
        self.chain_var = tk.StringVar(value="A")

        self.hidden_dim_var = tk.StringVar(value="96")
        self.edge_hidden_dim_var = tk.StringVar(value="auto")
        self.geo_dim_var = tk.StringVar(value="auto")
        self.gate_hidden_var = tk.StringVar(value="128")
        self.dropout_rate_var = tk.StringVar(value="0.4")
        self.output_dim_var = tk.StringVar(value="2")
        self.positive_class_index_var = tk.StringVar(value="1")
        self.raw_edge_dim_var = tk.StringVar(value="5")

        self.threshold_var = tk.StringVar(value="0.5")
        self.distance_var = tk.StringVar(value="5.0")
        self.neighbor_radius_var = tk.StringVar(value="5.0")
        self.surface_neighbor_cutoff_var = tk.StringVar(value="6")
        self.top_n_var = tk.StringVar(value="20")

        self.heatstrip_wrap_var = tk.StringVar(value="80")
        self.image_dpi_var = tk.StringVar(value="300")
        self.structure_elev_var = tk.StringVar(value="20")
        self.structure_azim_var = tk.StringVar(value="45")
        self.two_view_elev_var = tk.StringVar(value="20")
        self.two_view_azim1_var = tk.StringVar(value="45")
        self.two_view_azim2_var = tk.StringVar(value="135")

        self.device_var = tk.StringVar(value="auto")
        self.status_var = tk.StringVar(value="Select a PDB structure file and a model file.")
        self.summary_var = tk.StringVar(value="Not run yet")

        self._setup_styles()
        self._build_ui()
        self.after(100, self._poll_queue)

    def _configure_hidpi_scaling(self):
        """Match Tk point scaling to the active monitor DPI for crisp text."""
        try:
            dpi = float(self.winfo_fpixels("1i"))
            scaling = max(1.0, dpi / 72.0)
            self.tk.call("tk", "scaling", scaling)
            self.ui_dpi = int(round(dpi))
            self.ui_scale = round(scaling, 3)
        except Exception:
            self.ui_dpi = 96
            self.ui_scale = 96 / 72

    def _setup_styles(self):
        self.colors = {
            "bg": "#F3F6FB",
            "card": "#FFFFFF",
            "navy": "#152238",
            "navy_2": "#20344F",
            "accent": "#3B82F6",
            "accent_hover": "#2563EB",
            "accent_soft": "#EAF2FF",
            "text": "#1F2937",
            "muted": "#6B7280",
            "border": "#D9E2EF",
            "success": "#16A34A",
            "warning": "#B45309",
            "danger": "#DC2626",
            "log_bg": "#101827",
            "log_text": "#DCE7F7",
        }

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        default_font = ("Segoe UI", 9)
        self.option_add("*Font", default_font)

        style.configure("App.TFrame", background=self.colors["bg"])
        style.configure("Card.TFrame", background=self.colors["card"], relief="flat")
        style.configure("Card.TLabelframe", background=self.colors["card"], bordercolor=self.colors["border"], relief="solid")
        style.configure(
            "Card.TLabelframe.Label",
            background=self.colors["card"],
            foreground=self.colors["text"],
            font=("Segoe UI", 10, "bold")
        )
        style.configure("TLabel", background=self.colors["card"], foreground=self.colors["text"])
        style.configure("Muted.TLabel", background=self.colors["card"], foreground=self.colors["muted"])
        style.configure("Warning.TLabel", background=self.colors["card"], foreground=self.colors["warning"])
        style.configure("Section.TLabel", background=self.colors["card"], foreground=self.colors["text"], font=("Segoe UI", 11, "bold"))
        style.configure("Status.TLabel", background=self.colors["bg"], foreground=self.colors["muted"])
        style.configure("Summary.TLabel", background=self.colors["accent_soft"], foreground=self.colors["accent_hover"], font=("Segoe UI", 10, "bold"), padding=(10, 6))

        style.configure(
            "TEntry",
            fieldbackground="#F9FBFE",
            foreground=self.colors["text"],
            bordercolor=self.colors["border"],
            lightcolor=self.colors["border"],
            darkcolor=self.colors["border"],
            padding=7
        )
        style.map("TEntry", bordercolor=[("focus", self.colors["accent"])])
        style.configure(
            "TCombobox",
            fieldbackground="#F9FBFE",
            background="#F9FBFE",
            bordercolor=self.colors["border"],
            arrowcolor=self.colors["muted"],
            padding=6
        )

        style.configure(
            "Accent.TButton",
            background=self.colors["accent"],
            foreground="#FFFFFF",
            borderwidth=0,
            focuscolor="none",
            padding=(18, 9),
            font=("Segoe UI", 10, "bold")
        )
        style.map(
            "Accent.TButton",
            background=[("active", self.colors["accent_hover"]), ("disabled", "#9DBEF5")],
            foreground=[("disabled", "#EEF4FF")]
        )
        style.configure(
            "Secondary.TButton",
            background="#EDF2F8",
            foreground=self.colors["navy_2"],
            borderwidth=0,
            focuscolor="none",
            padding=(12, 7)
        )
        style.map("Secondary.TButton", background=[("active", "#DDE7F3")])
        style.configure(
            "Ghost.TButton",
            background=self.colors["card"],
            foreground=self.colors["accent_hover"],
            bordercolor=self.colors["border"],
            borderwidth=1,
            focuscolor="none",
            padding=(11, 6)
        )
        style.map("Ghost.TButton", background=[("active", self.colors["accent_soft"])])

        style.configure("TNotebook", background=self.colors["card"], borderwidth=0, tabmargins=(0, 4, 0, 0))
        style.configure(
            "TNotebook.Tab",
            background="#EDF2F8",
            foreground=self.colors["muted"],
            padding=(18, 9),
            borderwidth=0,
            font=("Segoe UI", 9)
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", self.colors["accent_soft"]), ("active", "#E6EDF7")],
            foreground=[("selected", self.colors["accent_hover"])],
            font=[("selected", ("Segoe UI", 9, "bold"))]
        )

        style.configure(
            "Treeview",
            background="#FFFFFF",
            fieldbackground="#FFFFFF",
            foreground=self.colors["text"],
            rowheight=29,
            bordercolor=self.colors["border"],
            borderwidth=1
        )
        style.configure(
            "Treeview.Heading",
            background="#EAF0F8",
            foreground=self.colors["navy_2"],
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padding=(6, 7)
        )
        style.map("Treeview", background=[("selected", "#DCEAFF")], foreground=[("selected", self.colors["navy"])])
        style.configure(
            "Accent.Horizontal.TProgressbar",
            troughcolor="#DCE6F3",
            background=self.colors["accent"],
            bordercolor="#DCE6F3",
            lightcolor=self.colors["accent"],
            darkcolor=self.colors["accent"]
        )

    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        header = tk.Frame(self, bg=self.colors["navy"], height=92)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)
        header.columnconfigure(0, weight=1)

        title_wrap = tk.Frame(header, bg=self.colors["navy"])
        title_wrap.grid(row=0, column=0, sticky="w", padx=28, pady=18)
        tk.Label(
            title_wrap,
            text="GeoE2T",
            bg=self.colors["navy"],
            fg="#FFFFFF",
            font=("Segoe UI", 22, "bold")
        ).pack(side="left")
        tk.Label(
            title_wrap,
            text="  Epitope Prediction Studio",
            bg=self.colors["navy"],
            fg="#D6E4F7",
            font=("Segoe UI", 13)
        ).pack(side="left", pady=(5, 0))
        tk.Label(
            title_wrap,
            text="Local inference · Adjustable parameters · Automatic export",
            bg=self.colors["navy"],
            fg="#9FB7D5",
            font=("Segoe UI", 9)
        ).pack(side="left", padx=(22, 0), pady=(8, 0))

        device_badge = tk.Label(
            header,
            text="  LOCAL AI  ",
            bg="#284565",
            fg="#EAF2FF",
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=5
        )
        device_badge.grid(row=0, column=1, padx=28)

        top_area = ttk.Frame(self, style="App.TFrame", padding=(18, 14, 18, 6))
        top_area.grid(row=1, column=0, sticky="ew")
        top_area.columnconfigure(0, weight=1)

        settings = ttk.LabelFrame(top_area, text="  Inputs and Parameters  ", style="Card.TLabelframe", padding=14)
        settings.grid(row=0, column=0, sticky="ew")
        settings.columnconfigure(0, weight=1)

        notebook = ttk.Notebook(settings)
        notebook.grid(row=0, column=0, sticky="ew")

        input_tab = ttk.Frame(notebook, style="Card.TFrame", padding=14)
        model_tab = ttk.Frame(notebook, style="Card.TFrame", padding=14)
        graph_tab = ttk.Frame(notebook, style="Card.TFrame", padding=14)
        output_tab = ttk.Frame(notebook, style="Card.TFrame", padding=14)
        notebook.add(input_tab, text="Input and Prediction")
        notebook.add(model_tab, text="Model Architecture")
        notebook.add(graph_tab, text="Graph Parameters")
        notebook.add(output_tab, text="Output and Plots")

        input_tab.columnconfigure(1, weight=1)
        file_rows = [
            ("PDB Structure File", self.pdb_var, self._choose_pdb, "Browse", self._detect_chains, "Detect Chains"),
            ("Model Weights File", self.model_var, self._choose_model, "Browse", self._infer_model_parameters, "Read Parameters"),
            ("Output Directory", self.outdir_var, self._choose_outdir, "Browse", self._open_output_dir, "Open Folder"),
        ]
        for r, (label, var, cmd1, txt1, cmd2, txt2) in enumerate(file_rows):
            ttk.Label(input_tab, text=label, font=("Segoe UI", 9, "bold")).grid(row=r, column=0, sticky="w", padx=(0, 12), pady=6)
            ttk.Entry(input_tab, textvariable=var).grid(row=r, column=1, sticky="ew", pady=6)
            ttk.Button(input_tab, text=txt1, command=cmd1, style="Ghost.TButton").grid(row=r, column=2, padx=(8, 0), pady=6)
            ttk.Button(input_tab, text=txt2, command=cmd2, style="Secondary.TButton").grid(row=r, column=3, padx=(6, 0), pady=6)

        ttk.Separator(input_tab, orient="horizontal").grid(row=3, column=0, columnspan=4, sticky="ew", pady=(8, 10))
        input_params = ttk.Frame(input_tab, style="Card.TFrame")
        input_params.grid(row=4, column=0, columnspan=4, sticky="ew")
        for col in (1, 3, 5, 7):
            input_params.columnconfigure(col, weight=1)
        self._add_param(input_params, 0, 0, "Target Chains", self.chain_var)
        self._add_param(input_params, 0, 2, "Probability Threshold", self.threshold_var)
        self._add_param(input_params, 0, 4, "Top N", self.top_n_var)
        ttk.Label(input_params, text="Compute Device", font=("Segoe UI", 9, "bold")).grid(row=0, column=6, sticky="w", padx=(10, 6), pady=4)
        ttk.Combobox(
            input_params,
            textvariable=self.device_var,
            values=("auto", "cpu", "cuda"),
            state="readonly",
            width=10
        ).grid(row=0, column=7, sticky="ew", pady=4)
        ttk.Label(input_tab, text="Separate multiple target chains with |, for example A|B. Chains can be detected after selecting a PDB file.", style="Muted.TLabel").grid(
            row=5, column=0, columnspan=4, sticky="w", pady=(8, 0)
        )

        for col in (1, 3, 5, 7):
            model_tab.columnconfigure(col, weight=1)
        self._add_param(model_tab, 0, 0, "hidden_dim", self.hidden_dim_var)
        self._add_param(model_tab, 0, 2, "edge_hidden_dim", self.edge_hidden_dim_var)
        self._add_param(model_tab, 0, 4, "geo_dim", self.geo_dim_var)
        self._add_param(model_tab, 0, 6, "gate_hidden", self.gate_hidden_var)
        self._add_param(model_tab, 1, 0, "dropout_rate", self.dropout_rate_var)
        self._add_param(model_tab, 1, 2, "output_dim", self.output_dim_var)
        self._add_param(model_tab, 1, 4, "Positive Class Index", self.positive_class_index_var)
        self._add_param(model_tab, 1, 6, "raw_edge_dim", self.raw_edge_dim_var)
        ttk.Label(
            model_tab,
            text="Model architecture parameters must match the training weights. edge_hidden_dim and geo_dim may be set to auto.",
            style="Warning.TLabel"
        ).grid(row=2, column=0, columnspan=8, sticky="w", pady=(12, 0))

        for col in (1, 3, 5, 7):
            graph_tab.columnconfigure(col, weight=1)
        self._add_param(graph_tab, 0, 0, "Edge Distance Threshold", self.distance_var)
        self._add_param(graph_tab, 0, 2, "Neighbor Search Radius", self.neighbor_radius_var)
        self._add_param(graph_tab, 0, 4, "Surface Neighbor Cutoff", self.surface_neighbor_cutoff_var)
        ttk.Label(
            graph_tab,
            text="These parameters change graph edges or residue features and should normally match the training settings.",
            style="Warning.TLabel"
        ).grid(row=1, column=0, columnspan=8, sticky="w", pady=(12, 0))

        for col in (1, 3, 5, 7):
            output_tab.columnconfigure(col, weight=1)
        self._add_param(output_tab, 0, 0, "Residues per Heat-Strip Row", self.heatstrip_wrap_var)
        self._add_param(output_tab, 0, 2, "Image DPI", self.image_dpi_var)
        self._add_param(output_tab, 0, 4, "Single-View Elevation", self.structure_elev_var)
        self._add_param(output_tab, 0, 6, "Single-View Azimuth", self.structure_azim_var)
        self._add_param(output_tab, 1, 0, "Two-View Elevation", self.two_view_elev_var)
        self._add_param(output_tab, 1, 2, "View 1 Azimuth", self.two_view_azim1_var)
        self._add_param(output_tab, 1, 4, "View 2 Azimuth", self.two_view_azim2_var)

        config_buttons = ttk.Frame(settings, style="Card.TFrame")
        config_buttons.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        ttk.Button(config_buttons, text="Load Config", command=self._load_parameter_config, style="Secondary.TButton").pack(side="left")
        ttk.Button(config_buttons, text="Save Config", command=self._save_parameter_config, style="Secondary.TButton").pack(side="left", padx=(7, 0))
        ttk.Button(config_buttons, text="Reset Defaults", command=self._reset_default_parameters, style="Secondary.TButton").pack(side="left", padx=(7, 0))

        body = ttk.Frame(self, style="App.TFrame", padding=(18, 6, 18, 8))
        body.grid(row=2, column=0, sticky="nsew")
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left_card = ttk.LabelFrame(body, text="  Run Log  ", style="Card.TLabelframe", padding=10)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        left_card.rowconfigure(0, weight=1)
        left_card.columnconfigure(0, weight=1)
        self.log_text = ScrolledText(
            left_card,
            wrap=tk.WORD,
            font=("Cascadia Mono", 9),
            state="disabled",
            bg=self.colors["log_bg"],
            fg=self.colors["log_text"],
            insertbackground="#FFFFFF",
            relief="flat",
            borderwidth=0,
            padx=12,
            pady=10
        )
        self.log_text.grid(row=0, column=0, sticky="nsew")

        right_card = ttk.Frame(body, style="Card.TFrame", padding=0)
        right_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        right_card.columnconfigure(0, weight=1)
        right_card.rowconfigure(2, weight=3)
        right_card.rowconfigure(5, weight=2)

        summary_box = ttk.Frame(right_card, style="Card.TFrame", padding=(12, 10))
        summary_box.grid(row=0, column=0, sticky="ew")
        summary_box.columnconfigure(0, weight=1)
        ttk.Label(summary_box, text="Prediction Results", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(summary_box, textvariable=self.summary_var, style="Summary.TLabel").grid(row=0, column=1, sticky="e")

        ttk.Label(right_card, text="Positive Residues (Descending Probability)", style="Muted.TLabel").grid(row=1, column=0, sticky="w", padx=12, pady=(2, 6))
        columns = ("chain", "number", "name", "probability")
        self.result_tree = ttk.Treeview(right_card, columns=columns, show="headings", height=14)
        headings = {
            "chain": ("Chain", 58),
            "number": ("Residue", 82),
            "name": ("AA", 64),
            "probability": ("Probability", 108),
        }
        for key, (title, width) in headings.items():
            self.result_tree.heading(key, text=title)
            self.result_tree.column(key, width=width, anchor="center")
        self.result_tree.grid(row=2, column=0, sticky="nsew", padx=(12, 0))
        tree_scroll = ttk.Scrollbar(right_card, orient="vertical", command=self.result_tree.yview)
        tree_scroll.grid(row=2, column=1, sticky="ns", padx=(0, 12))
        self.result_tree.configure(yscrollcommand=tree_scroll.set)
        self.result_tree.tag_configure("odd", background="#F7FAFE")
        self.result_tree.tag_configure("even", background="#FFFFFF")

        ttk.Separator(right_card, orient="horizontal").grid(row=3, column=0, columnspan=2, sticky="ew", padx=12, pady=12)
        ttk.Label(right_card, text="Output Files - Double-click to Open", style="Muted.TLabel").grid(row=4, column=0, sticky="w", padx=12, pady=(0, 6))
        self.file_list = tk.Listbox(
            right_card,
            height=7,
            bg="#F8FAFD",
            fg=self.colors["text"],
            selectbackground="#DCEAFF",
            selectforeground=self.colors["navy"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=self.colors["border"],
            activestyle="none",
            font=("Segoe UI", 9)
        )
        self.file_list.grid(row=5, column=0, columnspan=2, sticky="nsew", padx=12, pady=(0, 12))
        self.file_list.bind("<Double-Button-1>", self._open_selected_output)

        footer = ttk.Frame(self, style="App.TFrame", padding=(18, 6, 18, 14))
        footer.grid(row=3, column=0, sticky="ew")
        footer.columnconfigure(1, weight=1)

        self.run_button = ttk.Button(footer, text="Run Prediction", command=self._start_run, style="Accent.TButton")
        self.run_button.grid(row=0, column=0, padx=(0, 14))
        self.progress = ttk.Progressbar(footer, mode="indeterminate", style="Accent.Horizontal.TProgressbar", length=240)
        self.progress.grid(row=0, column=1, sticky="w")
        ttk.Label(footer, textvariable=self.status_var, style="Status.TLabel").grid(row=0, column=2, sticky="e", padx=(14, 0))

    @staticmethod
    def _add_param(parent, row, col, label, variable, width=12):
        ttk.Label(parent, text=label, font=("Segoe UI", 9, "bold")).grid(
            row=row, column=col, sticky="w", padx=(10 if col else 0, 6), pady=5
        )
        ttk.Entry(parent, textvariable=variable, width=width).grid(
            row=row, column=col + 1, sticky="ew", pady=5
        )

    def _parameter_variable_map(self):
        return {
            "pdb": self.pdb_var,
            "model_path": self.model_var,
            "outdir": self.outdir_var,
            "target_chains": self.chain_var,
            "hidden_dim": self.hidden_dim_var,
            "edge_hidden_dim": self.edge_hidden_dim_var,
            "geo_dim": self.geo_dim_var,
            "gate_hidden": self.gate_hidden_var,
            "dropout_rate": self.dropout_rate_var,
            "output_dim": self.output_dim_var,
            "positive_class_index": self.positive_class_index_var,
            "raw_edge_dim": self.raw_edge_dim_var,
            "threshold": self.threshold_var,
            "distance_threshold": self.distance_var,
            "neighbor_radius": self.neighbor_radius_var,
            "surface_neighbor_cutoff": self.surface_neighbor_cutoff_var,
            "top_n": self.top_n_var,
            "heatstrip_wrap": self.heatstrip_wrap_var,
            "image_dpi": self.image_dpi_var,
            "structure_elev": self.structure_elev_var,
            "structure_azim": self.structure_azim_var,
            "two_view_elev": self.two_view_elev_var,
            "two_view_azim1": self.two_view_azim1_var,
            "two_view_azim2": self.two_view_azim2_var,
            "device_choice": self.device_var
        }

    def _reset_default_parameters(self):
        defaults = {
            "target_chains": "A",
            "hidden_dim": "96",
            "edge_hidden_dim": "auto",
            "geo_dim": "auto",
            "gate_hidden": "128",
            "dropout_rate": "0.4",
            "output_dim": "2",
            "positive_class_index": "1",
            "raw_edge_dim": "5",
            "threshold": "0.5",
            "distance_threshold": "5.0",
            "neighbor_radius": "5.0",
            "surface_neighbor_cutoff": "6",
            "top_n": "20",
            "heatstrip_wrap": "80",
            "image_dpi": "300",
            "structure_elev": "20",
            "structure_azim": "45",
            "two_view_elev": "20",
            "two_view_azim1": "45",
            "two_view_azim2": "135",
            "device_choice": "auto"
        }
        variables = self._parameter_variable_map()
        for key, value in defaults.items():
            variables[key].set(value)
        self._append_log("Default parameters restored.")

    def _infer_model_parameters(self):
        model_path = self.model_var.get().strip()
        if not model_path or not os.path.isfile(model_path):
            messagebox.showwarning("Unable to Read", "Select a valid .pth or .pt model file first.")
            return
        try:
            try:
                checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
            except TypeError:
                checkpoint = torch.load(model_path, map_location="cpu")
            state_dict = normalize_state_dict(checkpoint)

            detected = {}
            if "node_proj.weight" in state_dict:
                detected["hidden_dim"] = int(state_dict["node_proj.weight"].shape[0])
            if "edge_mlp.0.weight" in state_dict:
                detected["edge_hidden_dim"] = int(state_dict["edge_mlp.0.weight"].shape[0])
                detected["raw_edge_dim"] = int(state_dict["edge_mlp.0.weight"].shape[1])
            if "geo_mlp.0.weight" in state_dict:
                detected["geo_dim"] = int(state_dict["geo_mlp.0.weight"].shape[0])
            if "gate_mlp.0.weight" in state_dict:
                detected["gate_hidden"] = int(state_dict["gate_mlp.0.weight"].shape[0])
            if "fc.weight" in state_dict:
                detected["output_dim"] = int(state_dict["fc.weight"].shape[0])

            if not detected:
                raise ValueError("Standard GeoE2T parameter names were not found in the model.")

            variables = self._parameter_variable_map()
            for key, value in detected.items():
                variables[key].set(str(value))

            if int(self.positive_class_index_var.get()) >= int(self.output_dim_var.get()):
                self.positive_class_index_var.set(str(max(0, int(self.output_dim_var.get()) - 1)))

            summary = ", ".join(f"{key}={value}" for key, value in detected.items())
            self._append_log(f"Parameters read from model: {summary}")
            messagebox.showinfo("Parameters Loaded", f"Recognized model architecture parameters were loaded:\n{summary}\n\nDropout cannot be inferred from a weight file. Enter the value used during training.")
        except Exception as exc:
            messagebox.showerror("Failed to Read Model Parameters", str(exc))

    def _save_parameter_config(self):
        path = filedialog.asksaveasfilename(
            title="Save Parameter Configuration",
            defaultextension=".json",
            filetypes=[("JSON Configuration", "*.json"), ("All Files", "*.*")]
        )
        if not path:
            return
        values = {key: var.get() for key, var in self._parameter_variable_map().items()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(values, f, indent=2, ensure_ascii=False)
        self._append_log(f"Parameter configuration saved: {path}")

    def _load_parameter_config(self):
        path = filedialog.askopenfilename(
            title="Load Parameter Configuration",
            filetypes=[("JSON Configuration", "*.json"), ("All Files", "*.*")]
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                values = json.load(f)
            if not isinstance(values, dict):
                raise ValueError("The configuration file must contain a JSON object.")
            variables = self._parameter_variable_map()
            loaded = []
            for key, var in variables.items():
                if key in values and values[key] is not None:
                    var.set(str(values[key]))
                    loaded.append(key)
            self._append_log(f"Parameter configuration loaded: {path}")
            self._append_log(f"Loaded fields: {', '.join(loaded)}")
        except Exception as exc:
            messagebox.showerror("Failed to Load Configuration", str(exc))

    @staticmethod
    def _parse_optional_positive_int(value: str, name: str) -> Optional[int]:
        text = value.strip().lower()
        if text in ("", "auto", "none", "0"):
            return None
        parsed = int(text)
        if parsed <= 0:
            raise ValueError(f"{name} must be a positive integer or auto.")
        return parsed


    def _toggle_console(self):
        self._set_console_expanded(not self.console_visible)

    def _set_console_expanded(self, expanded: bool):
        self.console_visible = bool(expanded)
        if self.console_visible:
            self.console_card.grid()
            self.workspace.grid_rowconfigure(2, weight=2, minsize=185)
            self.console_toggle_button.configure(text="Hide console")
        else:
            self.console_card.grid_remove()
            self.workspace.grid_rowconfigure(2, weight=0, minsize=0)
            self.console_toggle_button.configure(text="Show console")

    def _toggle_parameter_focus(self):
        self.parameter_focus_mode = not self.parameter_focus_mode
        if self.parameter_focus_mode:
            self.result_card.grid_remove()
            self.parameter_card.grid_configure(
                row=1, column=0, columnspan=2, sticky="nsew", padx=0
            )
            self.parameter_focus_button.configure(text="Restore split view")
        else:
            self.parameter_card.grid_configure(
                row=1, column=0, columnspan=1, sticky="nsew", padx=(0, 7)
            )
            self.result_card.grid(
                row=1, column=1, sticky="nsew", padx=(7, 0)
            )
            self.parameter_focus_button.configure(text="Expand parameters")

    def _choose_pdb(self):
        path = filedialog.askopenfilename(
            title="Select PDB Structure File",
            filetypes=[("PDB/Structure Files", "*.pdb *.ent *.pdb1 *.cif"), ("All Files", "*.*")]
        )
        if path:
            self.pdb_var.set(path)
            if not self.outdir_var.get().strip() or self.outdir_var.get().endswith("epitope_prediction_output"):
                stem = Path(path).stem
                self.outdir_var.set(str(Path(path).parent / f"{stem}_GeoE2T_result"))
            self._detect_chains(silent=True)

    def _choose_model(self):
        path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("PyTorch Models", "*.pth *.pt"), ("All Files", "*.*")]
        )
        if path:
            self.model_var.set(path)

    def _choose_outdir(self):
        path = filedialog.askdirectory(title="Select Output Directory")
        if path:
            self.outdir_var.set(path)

    def _detect_chains(self, silent=False):
        pdb_path = self.pdb_var.get().strip()
        if not pdb_path or not os.path.isfile(pdb_path):
            if not silent:
                messagebox.showwarning("Unable to Detect Chains", "Select a valid PDB file first.")
            return
        try:
            chain_ids = extract_chain_ids(pdb_path)
            if not chain_ids:
                raise ValueError("No chain containing standard residues was detected.")
            self.chain_var.set("|".join(chain_ids))
            self._append_log(f"Detected chains: {' | '.join(chain_ids)}")
        except Exception as exc:
            if not silent:
                messagebox.showerror("Chain Detection Failed", str(exc))

    def _collect_config(self) -> PredictionConfig:
        pdb_path = self.pdb_var.get().strip()
        model_path = self.model_var.get().strip()
        outdir = self.outdir_var.get().strip()
        target_chains = self.chain_var.get().strip()

        if not pdb_path or not os.path.isfile(pdb_path):
            raise ValueError("Select a valid PDB file.")
        if not model_path or not os.path.isfile(model_path):
            raise ValueError("Select a valid .pth or .pt model file.")
        if not outdir:
            raise ValueError("Select or enter an output directory.")
        if not target_chains:
            raise ValueError("Target chains cannot be empty.")

        hidden_dim = int(self.hidden_dim_var.get().strip())
        edge_hidden_dim = self._parse_optional_positive_int(
            self.edge_hidden_dim_var.get(), "edge_hidden_dim"
        )
        geo_dim = self._parse_optional_positive_int(self.geo_dim_var.get(), "geo_dim")
        gate_hidden = int(self.gate_hidden_var.get().strip())
        dropout_rate = float(self.dropout_rate_var.get().strip())
        output_dim = int(self.output_dim_var.get().strip())
        positive_class_index = int(self.positive_class_index_var.get().strip())
        raw_edge_dim = int(self.raw_edge_dim_var.get().strip())

        threshold = float(self.threshold_var.get().strip())
        distance_threshold = float(self.distance_var.get().strip())
        neighbor_radius = float(self.neighbor_radius_var.get().strip())
        surface_neighbor_cutoff = int(self.surface_neighbor_cutoff_var.get().strip())
        top_n = int(self.top_n_var.get().strip())

        heatstrip_wrap = int(self.heatstrip_wrap_var.get().strip())
        image_dpi = int(self.image_dpi_var.get().strip())
        structure_elev = float(self.structure_elev_var.get().strip())
        structure_azim = float(self.structure_azim_var.get().strip())
        two_view_elev = float(self.two_view_elev_var.get().strip())
        two_view_azim1 = float(self.two_view_azim1_var.get().strip())
        two_view_azim2 = float(self.two_view_azim2_var.get().strip())

        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer.")
        if gate_hidden <= 0:
            raise ValueError("gate_hidden must be a positive integer.")
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in the range [0, 1).")
        if output_dim <= 0:
            raise ValueError("output_dim must be a positive integer.")
        if not 0 <= positive_class_index < output_dim:
            raise ValueError("Positive class index must be between 0 and output_dim - 1.")
        if raw_edge_dim <= 0:
            raise ValueError("raw_edge_dim must be a positive integer.")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Probability threshold must be between 0 and 1.")
        if distance_threshold <= 0:
            raise ValueError("Edge distance threshold must be greater than 0.")
        if neighbor_radius <= 0:
            raise ValueError("Neighbor search radius must be greater than 0.")
        if surface_neighbor_cutoff <= 0:
            raise ValueError("Surface neighbor cutoff must be a positive integer.")
        if top_n <= 0:
            raise ValueError("Top N must be a positive integer.")
        if heatstrip_wrap <= 0:
            raise ValueError("Residues per heat-strip row must be a positive integer.")
        if image_dpi < 72:
            raise ValueError("Image DPI must be at least 72.")

        return PredictionConfig(
            pdb=os.path.abspath(pdb_path),
            model_path=os.path.abspath(model_path),
            outdir=os.path.abspath(outdir),
            target_chains=target_chains,
            hidden_dim=hidden_dim,
            edge_hidden_dim=edge_hidden_dim,
            geo_dim=geo_dim,
            gate_hidden=gate_hidden,
            dropout_rate=dropout_rate,
            output_dim=output_dim,
            positive_class_index=positive_class_index,
            raw_edge_dim=raw_edge_dim,
            threshold=threshold,
            distance_threshold=distance_threshold,
            neighbor_radius=neighbor_radius,
            surface_neighbor_cutoff=surface_neighbor_cutoff,
            top_n=top_n,
            heatstrip_wrap=heatstrip_wrap,
            image_dpi=image_dpi,
            structure_elev=structure_elev,
            structure_azim=structure_azim,
            two_view_elev=two_view_elev,
            two_view_azim1=two_view_azim1,
            two_view_azim2=two_view_azim2,
            device_choice=self.device_var.get()
        )

    def _start_run(self):
        if self.worker and self.worker.is_alive():
            return

        try:
            config = self._collect_config()
        except Exception as exc:
            messagebox.showerror("Invalid Parameters", str(exc))
            return

        self.latest_result = None
        self.summary_var.set("Running...")
        self._clear_results()
        self._append_log("=" * 70)
        self._append_log("Starting GeoE2T epitope prediction")
        self._append_log(f"PDB: {config.pdb}")
        self._append_log(f"Model: {config.model_path}")
        self._append_log(f"Output: {config.outdir}")
        self._append_log(
            "Parameters: " + json.dumps({
                "target_chains": config.target_chains,
                "hidden_dim": config.hidden_dim,
                "edge_hidden_dim": config.edge_hidden_dim,
                "geo_dim": config.geo_dim,
                "gate_hidden": config.gate_hidden,
                "dropout_rate": config.dropout_rate,
                "output_dim": config.output_dim,
                "positive_class_index": config.positive_class_index,
                "raw_edge_dim": config.raw_edge_dim,
                "threshold": config.threshold,
                "distance_threshold": config.distance_threshold,
                "neighbor_radius": config.neighbor_radius,
                "surface_neighbor_cutoff": config.surface_neighbor_cutoff,
                "top_n": config.top_n,
                "heatstrip_wrap": config.heatstrip_wrap,
                "image_dpi": config.image_dpi
            }, ensure_ascii=False)
        )

        self.run_button.configure(state="disabled")
        self.progress.start(12)
        self.status_var.set("Prediction is running...")

        self.worker = threading.Thread(
            target=self._worker_run,
            args=(config,),
            daemon=True
        )
        self.worker.start()

    def _worker_run(self, config):
        try:
            result = run_prediction(
                config,
                log=lambda message: self.event_queue.put(("log", message))
            )
            self.event_queue.put(("success", result))
        except Exception:
            self.event_queue.put(("error", traceback.format_exc()))

    def _poll_queue(self):
        try:
            while True:
                event, payload = self.event_queue.get_nowait()
                if event == "log":
                    self._append_log(payload)
                elif event == "success":
                    self._handle_success(payload)
                elif event == "error":
                    self._handle_error(payload)
        except queue.Empty:
            pass
        finally:
            self.after(100, self._poll_queue)

    def _handle_success(self, result):
        self.latest_result = result
        self.progress.stop()
        self.run_button.configure(state="normal")
        positive_n = len(result["positive_predictions"])
        total_n = len(result["all_predictions"])
        self.status_var.set(f"Completed - Device {result['device']}")
        self.summary_var.set(f"{positive_n} / {total_n} positive")

        self._populate_results(result["positive_predictions"])
        self._populate_files(result["output_files"])
        self._append_log("Prediction and result export completed.")
        messagebox.showinfo(
            "Prediction Completed",
            f"Prediction completed.\nPositive residues:{len(result['positive_predictions'])}\nOutput directory:{result['outdir']}"
        )

    def _handle_error(self, error_text):
        self.progress.stop()
        self.run_button.configure(state="normal")
        self.status_var.set("Prediction failed.")
        self.summary_var.set("Prediction Failed")
        self._append_log(error_text)
        last_line = error_text.strip().splitlines()[-1] if error_text.strip() else "Unknown error"
        messagebox.showerror("Prediction Failed", last_line)

    def _append_log(self, text):
        self.log_text.configure(state="normal")
        self.log_text.insert(tk.END, str(text) + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state="disabled")

    def _clear_results(self):
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)
        self.file_list.delete(0, tk.END)

    def _populate_results(self, df):
        for index, (_, row) in enumerate(df.iterrows()):
            residue_label = str(int(row["ResidueNumber"]))
            insertion_code = str(row.get("InsertionCode", "")).strip()
            if insertion_code and insertion_code.lower() != "nan":
                residue_label += insertion_code
            self.result_tree.insert(
                "",
                tk.END,
                values=(
                    row["Chain"],
                    residue_label,
                    row["ResidueName3"],
                    f"{float(row['Probability']):.6f}"
                ),
                tags=(("even" if index % 2 == 0 else "odd"),)
            )

    def _populate_files(self, paths):
        self.file_list.delete(0, tk.END)
        for path in paths:
            self.file_list.insert(tk.END, path)

    def _open_selected_output(self, _event=None):
        selection = self.file_list.curselection()
        if not selection:
            return
        path = self.file_list.get(selection[0])
        try:
            open_path(path)
        except Exception as exc:
            messagebox.showerror("Unable to Open", str(exc))

    def _open_output_dir(self):
        path = self.outdir_var.get().strip()
        if not path:
            return
        try:
            ensure_dir(path)
            open_path(path)
        except Exception as exc:
            messagebox.showerror("Unable to Open Folder", str(exc))



class GeoE2TModernApp(GeoE2TApp):
    """A clearly differentiated modern dark UI while reusing all prediction logic."""

    UI_VERSION = "English HiDPI v4"

    def __init__(self):
        super().__init__()
        self.title(f"GeoE2T Studio - {self.UI_VERSION}")
        self.geometry("1360x880")
        self.minsize(1180, 780)
        print(f"[GeoE2T] {self.UI_VERSION} loaded")
        self._append_log(f"Interface version: {self.UI_VERSION}")
        self._append_log(f"DPI mode: {WINDOWS_DPI_MODE} | DPI: {self.ui_dpi} | Tk scale: {self.ui_scale}")

    def _setup_styles(self):
        self.colors = {
            "bg": "#0B1020",
            "sidebar": "#11182B",
            "sidebar_hover": "#1B2640",
            "card": "#141D31",
            "card_2": "#19243B",
            "input": "#0E1628",
            "border": "#2A3957",
            "accent": "#35B6FF",
            "accent_hover": "#149EE8",
            "accent_soft": "#173A54",
            "purple": "#8B7CFF",
            "text": "#F4F7FC",
            "muted": "#9AA9C2",
            "success": "#35D39A",
            "warning": "#FFBE55",
            "danger": "#FF6B7A",
            "log_bg": "#080D18",
            "log_text": "#CFE5FF",
        }
        self.configure(bg=self.colors["bg"])

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        self.option_add("*Font", ("Segoe UI", 10))

        style.configure("Modern.TFrame", background=self.colors["bg"])
        style.configure("ModernCard.TFrame", background=self.colors["card"])
        style.configure("ModernCard2.TFrame", background=self.colors["card_2"])
        style.configure("Modern.TLabel", background=self.colors["card"], foreground=self.colors["text"])
        style.configure("ModernMuted.TLabel", background=self.colors["card"], foreground=self.colors["muted"])
        style.configure("ModernWarning.TLabel", background=self.colors["card"], foreground=self.colors["warning"])
        style.configure(
            "ModernSection.TLabel",
            background=self.colors["card"],
            foreground=self.colors["text"],
            font=("Segoe UI", 11, "bold")
        )
        style.configure(
            "ModernStatus.TLabel",
            background=self.colors["bg"],
            foreground=self.colors["muted"]
        )
        style.configure(
            "ModernSummary.TLabel",
            background=self.colors["accent_soft"],
            foreground=self.colors["accent"],
            font=("Segoe UI", 10, "bold"),
            padding=(12, 7)
        )

        style.configure(
            "TLabel",
            background=self.colors["card"],
            foreground=self.colors["text"]
        )
        style.configure(
            "TEntry",
            fieldbackground=self.colors["input"],
            foreground=self.colors["text"],
            insertcolor=self.colors["text"],
            bordercolor=self.colors["border"],
            lightcolor=self.colors["border"],
            darkcolor=self.colors["border"],
            padding=8
        )
        style.map(
            "TEntry",
            bordercolor=[("focus", self.colors["accent"])],
            lightcolor=[("focus", self.colors["accent"])],
            darkcolor=[("focus", self.colors["accent"])]
        )
        style.configure(
            "TCombobox",
            fieldbackground=self.colors["input"],
            background=self.colors["input"],
            foreground=self.colors["text"],
            arrowcolor=self.colors["accent"],
            bordercolor=self.colors["border"],
            padding=7
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", self.colors["input"])],
            foreground=[("readonly", self.colors["text"])],
            selectbackground=[("readonly", self.colors["input"])],
            selectforeground=[("readonly", self.colors["text"])]
        )

        style.configure(
            "ModernAccent.TButton",
            background=self.colors["accent"],
            foreground="#06111D",
            borderwidth=0,
            focuscolor="none",
            padding=(20, 10),
            font=("Segoe UI", 10, "bold")
        )
        style.map(
            "ModernAccent.TButton",
            background=[("active", self.colors["accent_hover"]), ("disabled", "#31536A")],
            foreground=[("disabled", "#9BB0C0")]
        )
        style.configure(
            "ModernSecondary.TButton",
            background=self.colors["card_2"],
            foreground=self.colors["text"],
            bordercolor=self.colors["border"],
            borderwidth=1,
            focuscolor="none",
            padding=(12, 8)
        )
        style.map(
            "ModernSecondary.TButton",
            background=[("active", self.colors["sidebar_hover"])],
            bordercolor=[("active", self.colors["accent"])]
        )
        style.configure(
            "ModernGhost.TButton",
            background=self.colors["card"],
            foreground=self.colors["accent"],
            bordercolor=self.colors["border"],
            borderwidth=1,
            focuscolor="none",
            padding=(11, 7)
        )
        style.map(
            "ModernGhost.TButton",
            background=[("active", self.colors["accent_soft"])],
            bordercolor=[("active", self.colors["accent"])]
        )

        style.configure(
            "Modern.TNotebook",
            background=self.colors["card"],
            borderwidth=0,
            tabmargins=(0, 0, 0, 0)
        )
        style.configure(
            "Modern.TNotebook.Tab",
            background=self.colors["card_2"],
            foreground=self.colors["muted"],
            padding=(20, 10),
            borderwidth=0,
            font=("Segoe UI", 9)
        )
        style.map(
            "Modern.TNotebook.Tab",
            background=[("selected", self.colors["accent_soft"]), ("active", self.colors["sidebar_hover"])],
            foreground=[("selected", self.colors["accent"]), ("active", self.colors["text"])],
            font=[("selected", ("Segoe UI", 9, "bold"))]
        )

        style.configure(
            "Modern.Treeview",
            background=self.colors["input"],
            fieldbackground=self.colors["input"],
            foreground=self.colors["text"],
            rowheight=30,
            bordercolor=self.colors["border"],
            borderwidth=1
        )
        style.configure(
            "Modern.Treeview.Heading",
            background=self.colors["card_2"],
            foreground=self.colors["text"],
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padding=(6, 8)
        )
        style.map(
            "Modern.Treeview",
            background=[("selected", self.colors["accent_soft"])],
            foreground=[("selected", self.colors["text"])]
        )
        style.configure(
            "Modern.Horizontal.TProgressbar",
            troughcolor=self.colors["card_2"],
            background=self.colors["accent"],
            bordercolor=self.colors["card_2"],
            lightcolor=self.colors["accent"],
            darkcolor=self.colors["accent"]
        )
        style.configure(
            "Modern.Vertical.TScrollbar",
            background=self.colors["card_2"],
            troughcolor=self.colors["input"],
            bordercolor=self.colors["input"],
            arrowcolor=self.colors["muted"]
        )
        style.configure("TSeparator", background=self.colors["border"])

    def _build_ui(self):
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # ---------- left sidebar ----------
        sidebar = tk.Frame(self, bg=self.colors["sidebar"], width=236)
        sidebar.grid(row=0, column=0, sticky="nsw")
        sidebar.grid_propagate(False)
        sidebar.columnconfigure(0, weight=1)
        sidebar.rowconfigure(8, weight=1)

        brand = tk.Frame(sidebar, bg=self.colors["sidebar"])
        brand.grid(row=0, column=0, sticky="ew", padx=22, pady=(24, 18))
        tk.Label(
            brand,
            text="GeoE2T",
            bg=self.colors["sidebar"],
            fg=self.colors["text"],
            font=("Segoe UI", 23, "bold")
        ).pack(anchor="w")
        tk.Label(
            brand,
            text="EPITOPE PREDICTION STUDIO",
            bg=self.colors["sidebar"],
            fg=self.colors["muted"],
            font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", pady=(2, 0))
        tk.Label(
            brand,
            text="ENGLISH / HIDPI V4",
            bg=self.colors["accent_soft"],
            fg=self.colors["accent"],
            font=("Segoe UI", 8, "bold"),
            padx=9,
            pady=4
        ).pack(anchor="w", pady=(12, 0))

        tk.Frame(sidebar, bg=self.colors["border"], height=1).grid(row=1, column=0, sticky="ew", padx=18)

        tk.Label(
            sidebar,
            text="WORKSPACE",
            bg=self.colors["sidebar"],
            fg="#63728E",
            font=("Segoe UI", 8, "bold")
        ).grid(row=2, column=0, sticky="w", padx=22, pady=(20, 8))

        side_button_opts = dict(
            bg=self.colors["sidebar_hover"],
            fg=self.colors["text"],
            activebackground=self.colors["accent_soft"],
            activeforeground=self.colors["accent"],
            relief="flat",
            borderwidth=0,
            anchor="w",
            padx=16,
            pady=10,
            cursor="hand2",
            font=("Segoe UI", 9)
        )
        tk.Button(sidebar, text="  Load Parameter Configuration", command=self._load_parameter_config, **side_button_opts).grid(
            row=3, column=0, sticky="ew", padx=16, pady=3
        )
        tk.Button(sidebar, text="  Save Parameter Configuration", command=self._save_parameter_config, **side_button_opts).grid(
            row=4, column=0, sticky="ew", padx=16, pady=3
        )
        tk.Button(sidebar, text="  Reset Defaults", command=self._reset_default_parameters, **side_button_opts).grid(
            row=5, column=0, sticky="ew", padx=16, pady=3
        )
        tk.Button(sidebar, text="  Open Output Folder", command=self._open_output_dir, **side_button_opts).grid(
            row=6, column=0, sticky="ew", padx=16, pady=3
        )

        env_card = tk.Frame(sidebar, bg=self.colors["card"], highlightthickness=1, highlightbackground=self.colors["border"])
        env_card.grid(row=9, column=0, sticky="ew", padx=16, pady=18)
        tk.Label(
            env_card,
            text="LOCAL RUNTIME",
            bg=self.colors["card"],
            fg=self.colors["success"],
            font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", padx=12, pady=(10, 3))
        tk.Label(
            env_card,
            text=f"Local processing · {WINDOWS_DPI_MODE}",
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=("Segoe UI", 8)
        ).pack(anchor="w", padx=12, pady=(0, 10))

        # ---------- main workspace ----------
        main = tk.Frame(self, bg=self.colors["bg"])
        main.grid(row=0, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(2, weight=1)

        header = tk.Frame(main, bg=self.colors["bg"])
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 12))
        header.columnconfigure(0, weight=1)
        title_block = tk.Frame(header, bg=self.colors["bg"])
        title_block.grid(row=0, column=0, sticky="w")
        tk.Label(
            title_block,
            text="Structural Epitope Prediction",
            bg=self.colors["bg"],
            fg=self.colors["text"],
            font=("Segoe UI", 20, "bold")
        ).pack(anchor="w")
        tk.Label(
            title_block,
            text="Select local structure and model files, adjust parameters, and generate complete prediction outputs",
            bg=self.colors["bg"],
            fg=self.colors["muted"],
            font=("Segoe UI", 9)
        ).pack(anchor="w", pady=(4, 0))
        tk.Label(
            header,
            textvariable=self.summary_var,
            bg=self.colors["accent_soft"],
            fg=self.colors["accent"],
            font=("Segoe UI", 10, "bold"),
            padx=14,
            pady=8
        ).grid(row=0, column=1, sticky="e")

        # Parameter card
        params_card = tk.Frame(
            main,
            bg=self.colors["card"],
            highlightthickness=1,
            highlightbackground=self.colors["border"]
        )
        params_card.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 12))
        params_card.columnconfigure(0, weight=1)

        card_header = tk.Frame(params_card, bg=self.colors["card"])
        card_header.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 8))
        card_header.columnconfigure(0, weight=1)
        tk.Label(
            card_header,
            text="Inputs and Parameters",
            bg=self.colors["card"],
            fg=self.colors["text"],
            font=("Segoe UI", 11, "bold")
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            card_header,
            text="All parameters are editable",
            bg=self.colors["card"],
            fg=self.colors["success"],
            font=("Segoe UI", 8, "bold")
        ).grid(row=0, column=1, sticky="e")

        notebook = ttk.Notebook(params_card, style="Modern.TNotebook")
        notebook.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 14))

        input_tab = ttk.Frame(notebook, style="ModernCard.TFrame", padding=14)
        model_tab = ttk.Frame(notebook, style="ModernCard.TFrame", padding=14)
        graph_tab = ttk.Frame(notebook, style="ModernCard.TFrame", padding=14)
        output_tab = ttk.Frame(notebook, style="ModernCard.TFrame", padding=14)
        notebook.add(input_tab, text="01  Input and Prediction")
        notebook.add(model_tab, text="02  Model Architecture")
        notebook.add(graph_tab, text="03  Graph Parameters")
        notebook.add(output_tab, text="04  Output and Plots")

        input_tab.columnconfigure(1, weight=1)
        file_rows = [
            ("PDB Structure File", self.pdb_var, self._choose_pdb, "Browse", self._detect_chains, "Detect Chains"),
            ("Model Weights File", self.model_var, self._choose_model, "Browse", self._infer_model_parameters, "Read Model Parameters"),
            ("Output Directory", self.outdir_var, self._choose_outdir, "Browse", self._open_output_dir, "Open Folder"),
        ]
        for r, (label, var, cmd1, txt1, cmd2, txt2) in enumerate(file_rows):
            ttk.Label(input_tab, text=label, style="Modern.TLabel", font=("Segoe UI", 9, "bold")).grid(
                row=r, column=0, sticky="w", padx=(0, 12), pady=6
            )
            ttk.Entry(input_tab, textvariable=var).grid(row=r, column=1, sticky="ew", pady=6)
            ttk.Button(input_tab, text=txt1, command=cmd1, style="ModernGhost.TButton").grid(
                row=r, column=2, padx=(8, 0), pady=6
            )
            ttk.Button(input_tab, text=txt2, command=cmd2, style="ModernSecondary.TButton").grid(
                row=r, column=3, padx=(6, 0), pady=6
            )

        ttk.Separator(input_tab, orient="horizontal").grid(row=3, column=0, columnspan=4, sticky="ew", pady=(9, 11))
        input_params = ttk.Frame(input_tab, style="ModernCard.TFrame")
        input_params.grid(row=4, column=0, columnspan=4, sticky="ew")
        for col in (1, 3, 5, 7):
            input_params.columnconfigure(col, weight=1)
        self._add_param(input_params, 0, 0, "Target Chains", self.chain_var)
        self._add_param(input_params, 0, 2, "Probability Threshold", self.threshold_var)
        self._add_param(input_params, 0, 4, "Top N", self.top_n_var)
        ttk.Label(input_params, text="Compute Device", style="Modern.TLabel", font=("Segoe UI", 9, "bold")).grid(
            row=0, column=6, sticky="w", padx=(10, 6), pady=5
        )
        ttk.Combobox(
            input_params,
            textvariable=self.device_var,
            values=("auto", "cpu", "cuda"),
            state="readonly",
            width=10
        ).grid(row=0, column=7, sticky="ew", pady=5)
        ttk.Label(
            input_tab,
            text="Separate multiple target chains with |, for example A|B. Chains can be detected after selecting a PDB file.",
            style="ModernMuted.TLabel"
        ).grid(row=5, column=0, columnspan=4, sticky="w", pady=(8, 0))

        for col in (1, 3, 5, 7):
            model_tab.columnconfigure(col, weight=1)
        self._add_param(model_tab, 0, 0, "hidden_dim", self.hidden_dim_var)
        self._add_param(model_tab, 0, 2, "edge_hidden_dim", self.edge_hidden_dim_var)
        self._add_param(model_tab, 0, 4, "geo_dim", self.geo_dim_var)
        self._add_param(model_tab, 0, 6, "gate_hidden", self.gate_hidden_var)
        self._add_param(model_tab, 1, 0, "dropout_rate", self.dropout_rate_var)
        self._add_param(model_tab, 1, 2, "output_dim", self.output_dim_var)
        self._add_param(model_tab, 1, 4, "Positive Class Index", self.positive_class_index_var)
        self._add_param(model_tab, 1, 6, "raw_edge_dim", self.raw_edge_dim_var)
        ttk.Label(
            model_tab,
            text="Model architecture parameters must match the training weights. auto is supported only for edge_hidden_dim and geo_dim.",
            style="ModernWarning.TLabel"
        ).grid(row=2, column=0, columnspan=8, sticky="w", pady=(12, 0))

        for col in (1, 3, 5, 7):
            graph_tab.columnconfigure(col, weight=1)
        self._add_param(graph_tab, 0, 0, "Edge Distance Threshold", self.distance_var)
        self._add_param(graph_tab, 0, 2, "Neighbor Search Radius", self.neighbor_radius_var)
        self._add_param(graph_tab, 0, 4, "Surface Neighbor Cutoff", self.surface_neighbor_cutoff_var)
        ttk.Label(
            graph_tab,
            text="These parameters change graph edges or residue features and should match the training settings.",
            style="ModernWarning.TLabel"
        ).grid(row=1, column=0, columnspan=8, sticky="w", pady=(12, 0))

        for col in (1, 3, 5, 7):
            output_tab.columnconfigure(col, weight=1)
        self._add_param(output_tab, 0, 0, "Residues per Heat-Strip Row", self.heatstrip_wrap_var)
        self._add_param(output_tab, 0, 2, "Image DPI", self.image_dpi_var)
        self._add_param(output_tab, 0, 4, "Single-View Elevation", self.structure_elev_var)
        self._add_param(output_tab, 0, 6, "Single-View Azimuth", self.structure_azim_var)
        self._add_param(output_tab, 1, 0, "Two-View Elevation", self.two_view_elev_var)
        self._add_param(output_tab, 1, 2, "View 1 Azimuth", self.two_view_azim1_var)
        self._add_param(output_tab, 1, 4, "View 2 Azimuth", self.two_view_azim2_var)

        # Lower workspace: logs + result table
        body = tk.Frame(main, bg=self.colors["bg"])
        body.grid(row=2, column=0, sticky="nsew", padx=24, pady=(0, 12))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        log_card = tk.Frame(body, bg=self.colors["card"], highlightthickness=1, highlightbackground=self.colors["border"])
        log_card.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        log_card.columnconfigure(0, weight=1)
        log_card.rowconfigure(1, weight=1)
        tk.Label(
            log_card,
            text="Run Console",
            bg=self.colors["card"],
            fg=self.colors["text"],
            font=("Segoe UI", 10, "bold")
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 8))
        self.log_text = ScrolledText(
            log_card,
            wrap=tk.WORD,
            font=("Cascadia Mono", 9),
            state="disabled",
            bg=self.colors["log_bg"],
            fg=self.colors["log_text"],
            insertbackground=self.colors["text"],
            relief="flat",
            borderwidth=0,
            padx=13,
            pady=11
        )
        self.log_text.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

        result_card = tk.Frame(body, bg=self.colors["card"], highlightthickness=1, highlightbackground=self.colors["border"])
        result_card.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        result_card.columnconfigure(0, weight=1)
        result_card.rowconfigure(2, weight=3)
        result_card.rowconfigure(5, weight=2)
        tk.Label(
            result_card,
            text="Positive Residues",
            bg=self.colors["card"],
            fg=self.colors["text"],
            font=("Segoe UI", 10, "bold")
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 2))
        tk.Label(
            result_card,
            text="Sorted by predicted probability in descending order",
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=("Segoe UI", 8)
        ).grid(row=1, column=0, sticky="w", padx=14, pady=(0, 7))

        columns = ("chain", "number", "name", "probability")
        self.result_tree = ttk.Treeview(
            result_card,
            columns=columns,
            show="headings",
            height=11,
            style="Modern.Treeview"
        )
        headings = {
            "chain": ("Chain", 58),
            "number": ("Residue", 82),
            "name": ("AA", 64),
            "probability": ("Probability", 108),
        }
        for key, (title, width) in headings.items():
            self.result_tree.heading(key, text=title)
            self.result_tree.column(key, width=width, anchor="center")
        self.result_tree.grid(row=2, column=0, sticky="nsew", padx=(12, 0))
        tree_scroll = ttk.Scrollbar(
            result_card,
            orient="vertical",
            command=self.result_tree.yview,
            style="Modern.Vertical.TScrollbar"
        )
        tree_scroll.grid(row=2, column=1, sticky="ns", padx=(0, 12))
        self.result_tree.configure(yscrollcommand=tree_scroll.set)
        self.result_tree.tag_configure("odd", background="#111B2D", foreground=self.colors["text"])
        self.result_tree.tag_configure("even", background=self.colors["input"], foreground=self.colors["text"])

        tk.Frame(result_card, bg=self.colors["border"], height=1).grid(
            row=3, column=0, columnspan=2, sticky="ew", padx=12, pady=10
        )
        tk.Label(
            result_card,
            text="Output Files - Double-click to Open",
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=("Segoe UI", 8)
        ).grid(row=4, column=0, sticky="w", padx=14, pady=(0, 6))
        self.file_list = tk.Listbox(
            result_card,
            height=6,
            bg=self.colors["input"],
            fg=self.colors["text"],
            selectbackground=self.colors["accent_soft"],
            selectforeground=self.colors["accent"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=self.colors["border"],
            highlightcolor=self.colors["accent"],
            activestyle="none",
            font=("Segoe UI", 8)
        )
        self.file_list.grid(row=5, column=0, columnspan=2, sticky="nsew", padx=12, pady=(0, 12))
        self.file_list.bind("<Double-Button-1>", self._open_selected_output)

        footer = tk.Frame(main, bg=self.colors["bg"])
        footer.grid(row=3, column=0, sticky="ew", padx=24, pady=(0, 18))
        footer.columnconfigure(1, weight=1)
        self.run_button = ttk.Button(
            footer,
            text="Run Prediction",
            command=self._start_run,
            style="ModernAccent.TButton"
        )
        self.run_button.grid(row=0, column=0, padx=(0, 14))
        self.progress = ttk.Progressbar(
            footer,
            mode="indeterminate",
            style="Modern.Horizontal.TProgressbar",
            length=280
        )
        self.progress.grid(row=0, column=1, sticky="w")
        tk.Label(
            footer,
            textvariable=self.status_var,
            bg=self.colors["bg"],
            fg=self.colors["muted"],
            font=("Segoe UI", 9)
        ).grid(row=0, column=2, sticky="e", padx=(14, 0))



# =========================================================
# 10. Professional CustomTkinter interface
# =========================================================
try:
    import customtkinter as ctk
except ImportError:
    _missing_root = tk.Tk()
    _missing_root.withdraw()
    messagebox.showerror(
        "Missing GUI Package",
        "CustomTkinter is required for the professional interface.\n\n"
        "Install it with:\n"
        "python -m pip install customtkinter -i https://mirrors.aliyun.com/pypi/simple/"
    )
    _missing_root.destroy()
    raise SystemExit(1)


ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")


class GeoE2TProfessionalApp(ctk.CTk):
    UI_VERSION = "Professional UI v6 - Expanded Workspace"

    BG = "#F4F6FA"
    CARD = "#FFFFFF"
    CARD_ALT = "#F8FAFD"
    TEXT = "#172033"
    MUTED = "#6C7484"
    BORDER = "#E2E6EE"
    ACCENT = "#635BFF"
    ACCENT_HOVER = "#5148E5"
    ACCENT_SOFT = "#EEECFF"
    SUCCESS = "#0E9F78"
    WARNING = "#B7791F"
    DANGER = "#D64555"
    CONSOLE = "#11141B"
    CONSOLE_TEXT = "#D8DEE9"

    def __init__(self):
        super().__init__()
        self.title(f"GeoE2T Studio - {self.UI_VERSION}")
        self.configure(fg_color=self.BG)

        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        width = min(1580, max(1240, screen_w - 60))
        height = min(980, max(820, screen_h - 70))
        x = max(20, (screen_w - width) // 2)
        y = max(20, (screen_h - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(1180, 780)

        self.event_queue = queue.Queue()
        self.worker = None
        self.latest_result = None

        self.pdb_var = tk.StringVar()
        self.model_var = tk.StringVar()
        self.outdir_var = tk.StringVar(value=str(Path.cwd() / "epitope_prediction_output"))
        self.chain_var = tk.StringVar(value="A")

        self.hidden_dim_var = tk.StringVar(value="96")
        self.edge_hidden_dim_var = tk.StringVar(value="auto")
        self.geo_dim_var = tk.StringVar(value="auto")
        self.gate_hidden_var = tk.StringVar(value="128")
        self.dropout_rate_var = tk.StringVar(value="0.4")
        self.output_dim_var = tk.StringVar(value="2")
        self.positive_class_index_var = tk.StringVar(value="1")
        self.raw_edge_dim_var = tk.StringVar(value="5")

        self.threshold_var = tk.StringVar(value="0.5")
        self.distance_var = tk.StringVar(value="5.0")
        self.neighbor_radius_var = tk.StringVar(value="5.0")
        self.surface_neighbor_cutoff_var = tk.StringVar(value="6")
        self.top_n_var = tk.StringVar(value="20")

        self.heatstrip_wrap_var = tk.StringVar(value="80")
        self.image_dpi_var = tk.StringVar(value="300")
        self.structure_elev_var = tk.StringVar(value="20")
        self.structure_azim_var = tk.StringVar(value="45")
        self.two_view_elev_var = tk.StringVar(value="20")
        self.two_view_azim1_var = tk.StringVar(value="45")
        self.two_view_azim2_var = tk.StringVar(value="135")

        self.device_var = tk.StringVar(value="auto")
        self.status_var = tk.StringVar(value="Ready. Select a structure file and model weights.")
        self.summary_var = tk.StringVar(value="Not run")

        self._configure_tree_style()
        self._build_professional_ui()
        self.after(100, self._poll_queue)
        self._append_log(f"GeoE2T Studio {self.UI_VERSION}")
        self._append_log(f"Windows DPI mode: {WINDOWS_DPI_MODE}")

    def _configure_tree_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Pro.Treeview",
            background=self.CARD,
            fieldbackground=self.CARD,
            foreground=self.TEXT,
            borderwidth=0,
            relief="flat",
            rowheight=34,
            font=("Segoe UI", 10)
        )
        style.configure(
            "Pro.Treeview.Heading",
            background="#F0F3F8",
            foreground="#465064",
            borderwidth=0,
            relief="flat",
            padding=(8, 10),
            font=("Segoe UI Semibold", 10)
        )
        style.map(
            "Pro.Treeview",
            background=[("selected", self.ACCENT_SOFT)],
            foreground=[("selected", self.TEXT)]
        )
        style.configure(
            "Pro.Horizontal.TProgressbar",
            troughcolor="#E8EBF2",
            background=self.ACCENT,
            bordercolor="#E8EBF2",
            lightcolor=self.ACCENT,
            darkcolor=self.ACCENT,
            thickness=7
        )

    def _build_professional_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._build_topbar()

        workspace = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        workspace.grid(row=1, column=0, sticky="nsew", padx=22, pady=(0, 14))
        self.workspace = workspace
        workspace.grid_columnconfigure(0, weight=10, minsize=760)
        workspace.grid_columnconfigure(1, weight=4, minsize=340)
        workspace.grid_rowconfigure(1, weight=6, minsize=470)
        workspace.grid_rowconfigure(2, weight=0)

        self.parameter_focus_mode = False
        self.console_visible = True

        self._build_file_card(workspace)
        self._build_parameter_card(workspace)
        self._build_result_card(workspace)
        self._build_console_card(workspace)
        self._build_footer()

        # Give parameters the largest possible area by default.
        self.after_idle(lambda: self._set_console_expanded(False))

    def _build_topbar(self):
        topbar = ctk.CTkFrame(self, height=76, fg_color=self.CARD, corner_radius=0)
        topbar.grid(row=0, column=0, sticky="ew", pady=(0, 16))
        topbar.grid_columnconfigure(1, weight=1)
        topbar.grid_propagate(False)

        brand = ctk.CTkFrame(topbar, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="w", padx=(24, 18), pady=13)
        ctk.CTkLabel(
            brand,
            text="GeoE2T",
            text_color=self.TEXT,
            font=ctk.CTkFont("Segoe UI", 23, "bold")
        ).pack(side="left")
        ctk.CTkLabel(
            brand,
            text="  Structural Epitope Prediction",
            text_color=self.MUTED,
            font=ctk.CTkFont("Segoe UI", 14)
        ).pack(side="left", pady=(4, 0))

        version = ctk.CTkLabel(
            topbar,
            text="PRO UI v6",
            width=82,
            height=28,
            corner_radius=14,
            fg_color=self.ACCENT_SOFT,
            text_color=self.ACCENT,
            font=ctk.CTkFont("Segoe UI", 10, "bold")
        )
        version.grid(row=0, column=1, sticky="w")

        actions = ctk.CTkFrame(topbar, fg_color="transparent")
        actions.grid(row=0, column=2, sticky="e", padx=24)
        self._top_action(actions, "Load config", self._load_parameter_config).pack(side="left", padx=4)
        self._top_action(actions, "Save config", self._save_parameter_config).pack(side="left", padx=4)
        self._top_action(actions, "Reset", self._reset_default_parameters).pack(side="left", padx=4)

    def _top_action(self, parent, text, command):
        return ctk.CTkButton(
            parent,
            text=text,
            command=command,
            width=96,
            height=34,
            corner_radius=9,
            fg_color="transparent",
            hover_color="#EEF1F6",
            border_width=1,
            border_color=self.BORDER,
            text_color=self.TEXT,
            font=ctk.CTkFont("Segoe UI", 11)
        )

    def _card(self, parent, **grid_kwargs):
        card = ctk.CTkFrame(
            parent,
            fg_color=self.CARD,
            corner_radius=16,
            border_width=1,
            border_color=self.BORDER
        )
        card.grid(**grid_kwargs)
        return card

    def _section_header(self, parent, title, subtitle=None, badge=None):
        header = ctk.CTkFrame(parent, fg_color="transparent")
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header,
            text=title,
            text_color=self.TEXT,
            anchor="w",
            font=ctk.CTkFont("Segoe UI", 15, "bold")
        ).grid(row=0, column=0, sticky="w")
        if subtitle:
            ctk.CTkLabel(
                header,
                text=subtitle,
                text_color=self.MUTED,
                anchor="w",
                font=ctk.CTkFont("Segoe UI", 10)
            ).grid(row=1, column=0, sticky="w", pady=(2, 0))
        if badge:
            ctk.CTkLabel(
                header,
                text=badge,
                height=26,
                corner_radius=13,
                fg_color="#E9F8F3",
                text_color=self.SUCCESS,
                font=ctk.CTkFont("Segoe UI", 10, "bold")
            ).grid(row=0, column=1, rowspan=2, sticky="e", padx=(12, 0))
        return header

    def _build_file_card(self, parent):
        card = self._card(parent, row=0, column=0, columnspan=2, sticky="ew", pady=(0, 14))
        card.grid_columnconfigure(0, weight=1)

        header = self._section_header(
            card,
            "Project files",
            "Choose the local structure, trained weights, and output directory.",
            "Local processing"
        )
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(16, 10))

        rows = ctk.CTkFrame(card, fg_color="transparent")
        rows.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 16))
        rows.grid_columnconfigure(1, weight=1)

        self._file_row(
            rows, 0, "PDB structure", self.pdb_var,
            self._choose_pdb, "Browse", self._detect_chains, "Detect chains"
        )
        self._file_row(
            rows, 1, "Model weights", self.model_var,
            self._choose_model, "Browse", self._infer_model_parameters, "Auto-fill model"
        )
        self._file_row(
            rows, 2, "Output directory", self.outdir_var,
            self._choose_outdir, "Browse", self._open_output_dir, "Open folder"
        )

    def _file_row(self, parent, row, label, variable, primary_command, primary_text, secondary_command, secondary_text):
        ctk.CTkLabel(
            parent,
            text=label,
            width=128,
            anchor="w",
            text_color=self.TEXT,
            font=ctk.CTkFont("Segoe UI", 11, "bold")
        ).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=6)
        ctk.CTkEntry(
            parent,
            textvariable=variable,
            height=38,
            corner_radius=9,
            border_width=1,
            border_color=self.BORDER,
            fg_color=self.CARD_ALT,
            text_color=self.TEXT,
            placeholder_text="Select a local file"
        ).grid(row=row, column=1, sticky="ew", pady=6)
        ctk.CTkButton(
            parent,
            text=primary_text,
            command=primary_command,
            width=86,
            height=36,
            corner_radius=9,
            fg_color=self.ACCENT,
            hover_color=self.ACCENT_HOVER,
            font=ctk.CTkFont("Segoe UI", 10, "bold")
        ).grid(row=row, column=2, padx=(10, 6), pady=6)
        ctk.CTkButton(
            parent,
            text=secondary_text,
            command=secondary_command,
            width=126,
            height=36,
            corner_radius=9,
            fg_color="transparent",
            hover_color="#F0F2F7",
            border_width=1,
            border_color=self.BORDER,
            text_color=self.TEXT,
            font=ctk.CTkFont("Segoe UI", 10)
        ).grid(row=row, column=3, padx=(0, 0), pady=6)

    def _build_parameter_card(self, parent):
        card = self._card(parent, row=1, column=0, sticky="nsew", padx=(0, 7))
        self.parameter_card = card
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)

        header = self._section_header(
            card,
            "Parameters",
            "Architecture, graph construction, prediction, and export settings.",
            "Expanded"
        )
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(16, 8))
        self.parameter_focus_button = ctk.CTkButton(
            header,
            text="Expand parameters",
            command=self._toggle_parameter_focus,
            width=132,
            height=30,
            corner_radius=8,
            fg_color=self.ACCENT_SOFT,
            hover_color="#E2DEFF",
            text_color=self.ACCENT,
            font=ctk.CTkFont("Segoe UI", 10, "bold")
        )
        self.parameter_focus_button.grid(row=0, column=2, rowspan=2, sticky="e", padx=(10, 0))

        self.parameter_tabs = ctk.CTkTabview(
            card,
            fg_color=self.CARD_ALT,
            segmented_button_fg_color="#ECEFF5",
            segmented_button_selected_color=self.ACCENT,
            segmented_button_selected_hover_color=self.ACCENT_HOVER,
            segmented_button_unselected_color="#ECEFF5",
            segmented_button_unselected_hover_color="#E2E6EE",
            text_color=self.TEXT,
            corner_radius=12,
            border_width=0
        )
        self.parameter_tabs.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))

        prediction_tab = self.parameter_tabs.add("Prediction")
        model_tab = self.parameter_tabs.add("Model")
        graph_tab = self.parameter_tabs.add("Graph")
        output_tab = self.parameter_tabs.add("Output")

        prediction_form = self._scrollable_tab(prediction_tab)
        model_form = self._scrollable_tab(model_tab)
        graph_form = self._scrollable_tab(graph_tab)
        output_form = self._scrollable_tab(output_tab)

        self._form_field(prediction_form, 0, 0, "Target chains", self.chain_var, "Example: A or A|B")
        self._form_field(prediction_form, 0, 1, "Probability threshold", self.threshold_var, "Range: 0 to 1")
        self._form_field(prediction_form, 1, 0, "Top N residues", self.top_n_var, "Number of ranked residues to export")
        self._option_field(prediction_form, 1, 1, "Compute device", self.device_var, ("auto", "cpu", "cuda"), "Auto uses CUDA when available")

        model_fields = [
            ("Hidden dimension", self.hidden_dim_var, "hidden_dim"),
            ("Edge hidden dimension", self.edge_hidden_dim_var, "Use auto or a positive integer"),
            ("Geometry dimension", self.geo_dim_var, "Use auto or a positive integer"),
            ("Gate hidden dimension", self.gate_hidden_var, "gate_hidden"),
            ("Dropout rate", self.dropout_rate_var, "Range: 0 to <1"),
            ("Output dimension", self.output_dim_var, "Number of output classes"),
            ("Positive class index", self.positive_class_index_var, "Zero-based class index"),
            ("Raw edge dimension", self.raw_edge_dim_var, "Usually 5")
        ]
        for i, (label, var, hint) in enumerate(model_fields):
            self._form_field(model_form, i // 2, i % 2, label, var, hint)

        self._form_field(graph_form, 0, 0, "Edge distance threshold", self.distance_var, "Angstrom")
        self._form_field(graph_form, 0, 1, "Neighbor search radius", self.neighbor_radius_var, "Angstrom")
        self._form_field(graph_form, 1, 0, "Surface neighbor cutoff", self.surface_neighbor_cutoff_var, "Residues below this count are marked as surface")
        ctk.CTkLabel(
            graph_form,
            text="Graph settings should match the values used during model training.",
            text_color=self.WARNING,
            anchor="w",
            justify="left",
            font=ctk.CTkFont("Segoe UI", 10)
        ).grid(row=2, column=0, columnspan=2, sticky="ew", padx=10, pady=(6, 10))

        output_fields = [
            ("Residues per heat-strip row", self.heatstrip_wrap_var, "wrap"),
            ("Image DPI", self.image_dpi_var, "Minimum: 72"),
            ("Single-view elevation", self.structure_elev_var, "Degrees"),
            ("Single-view azimuth", self.structure_azim_var, "Degrees"),
            ("Two-view elevation", self.two_view_elev_var, "Degrees"),
            ("View 1 azimuth", self.two_view_azim1_var, "Degrees"),
            ("View 2 azimuth", self.two_view_azim2_var, "Degrees")
        ]
        for i, (label, var, hint) in enumerate(output_fields):
            self._form_field(output_form, i // 2, i % 2, label, var, hint)

    def _scrollable_tab(self, tab):
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)
        form = ctk.CTkScrollableFrame(
            tab,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color="#C8CEDA",
            scrollbar_button_hover_color="#AAB2C2"
        )
        form.grid(row=0, column=0, sticky="nsew")
        form.grid_columnconfigure(0, weight=1)
        form.grid_columnconfigure(1, weight=1)
        return form

    def _form_field(self, parent, row, column, label, variable, hint=""):
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.grid(row=row, column=column, sticky="ew", padx=10, pady=8)
        box.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            box,
            text=label,
            text_color=self.TEXT,
            anchor="w",
            font=ctk.CTkFont("Segoe UI", 11, "bold")
        ).grid(row=0, column=0, sticky="ew")
        ctk.CTkEntry(
            box,
            textvariable=variable,
            height=38,
            corner_radius=9,
            border_width=1,
            border_color=self.BORDER,
            fg_color=self.CARD,
            text_color=self.TEXT
        ).grid(row=1, column=0, sticky="ew", pady=(5, 0))
        if hint:
            ctk.CTkLabel(
                box,
                text=hint,
                text_color=self.MUTED,
                anchor="w",
                font=ctk.CTkFont("Segoe UI", 9)
            ).grid(row=2, column=0, sticky="ew", pady=(3, 0))

    def _option_field(self, parent, row, column, label, variable, values, hint=""):
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.grid(row=row, column=column, sticky="ew", padx=10, pady=8)
        box.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            box,
            text=label,
            text_color=self.TEXT,
            anchor="w",
            font=ctk.CTkFont("Segoe UI", 11, "bold")
        ).grid(row=0, column=0, sticky="ew")
        ctk.CTkOptionMenu(
            box,
            variable=variable,
            values=list(values),
            height=38,
            corner_radius=9,
            fg_color=self.CARD,
            button_color=self.ACCENT,
            button_hover_color=self.ACCENT_HOVER,
            text_color=self.TEXT,
            dropdown_fg_color=self.CARD,
            dropdown_text_color=self.TEXT,
            dropdown_hover_color=self.ACCENT_SOFT
        ).grid(row=1, column=0, sticky="ew", pady=(5, 0))
        if hint:
            ctk.CTkLabel(
                box,
                text=hint,
                text_color=self.MUTED,
                anchor="w",
                font=ctk.CTkFont("Segoe UI", 9)
            ).grid(row=2, column=0, sticky="ew", pady=(3, 0))

    def _build_result_card(self, parent):
        card = self._card(parent, row=1, column=1, sticky="nsew", padx=(7, 0))
        self.result_card = card
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)

        header = self._section_header(
            card,
            "Prediction results",
            "Positive residues and generated output files."
        )
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(16, 8))

        summary = ctk.CTkLabel(
            header,
            textvariable=self.summary_var,
            width=106,
            height=28,
            corner_radius=14,
            fg_color=self.ACCENT_SOFT,
            text_color=self.ACCENT,
            font=ctk.CTkFont("Segoe UI", 10, "bold")
        )
        summary.grid(row=0, column=1, rowspan=2, sticky="e")

        result_tabs = ctk.CTkTabview(
            card,
            fg_color=self.CARD_ALT,
            segmented_button_fg_color="#ECEFF5",
            segmented_button_selected_color=self.ACCENT,
            segmented_button_selected_hover_color=self.ACCENT_HOVER,
            segmented_button_unselected_color="#ECEFF5",
            segmented_button_unselected_hover_color="#E2E6EE",
            corner_radius=12
        )
        result_tabs.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))
        residues_tab = result_tabs.add("Residues")
        files_tab = result_tabs.add("Output files")
        residues_tab.grid_columnconfigure(0, weight=1)
        residues_tab.grid_rowconfigure(0, weight=1)
        files_tab.grid_columnconfigure(0, weight=1)
        files_tab.grid_rowconfigure(0, weight=1)

        columns = ("chain", "number", "name", "probability")
        self.result_tree = ttk.Treeview(
            residues_tab,
            columns=columns,
            show="headings",
            style="Pro.Treeview"
        )
        headings = {
            "chain": ("Chain", 62),
            "number": ("Residue", 90),
            "name": ("AA", 68),
            "probability": ("Probability", 118)
        }
        for key, (title, width) in headings.items():
            self.result_tree.heading(key, text=title)
            self.result_tree.column(key, width=width, minwidth=55, anchor="center", stretch=True)
        self.result_tree.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=6)
        tree_scroll = ctk.CTkScrollbar(
            residues_tab,
            orientation="vertical",
            command=self.result_tree.yview,
            fg_color="transparent",
            button_color="#C8CEDA",
            button_hover_color="#AAB2C2"
        )
        tree_scroll.grid(row=0, column=1, sticky="ns", padx=(4, 6), pady=6)
        self.result_tree.configure(yscrollcommand=tree_scroll.set)
        self.result_tree.tag_configure("odd", background="#FAFBFD", foreground=self.TEXT)
        self.result_tree.tag_configure("even", background=self.CARD, foreground=self.TEXT)

        list_frame = ctk.CTkFrame(files_tab, fg_color="transparent")
        list_frame.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        list_frame.grid_columnconfigure(0, weight=1)
        list_frame.grid_rowconfigure(0, weight=1)
        self.file_list = tk.Listbox(
            list_frame,
            bg=self.CARD,
            fg=self.TEXT,
            selectbackground=self.ACCENT_SOFT,
            selectforeground=self.TEXT,
            relief="flat",
            borderwidth=0,
            highlightthickness=1,
            highlightbackground=self.BORDER,
            highlightcolor=self.ACCENT,
            activestyle="none",
            font=("Segoe UI", 10)
        )
        self.file_list.grid(row=0, column=0, sticky="nsew")
        file_y = ctk.CTkScrollbar(list_frame, orientation="vertical", command=self.file_list.yview)
        file_y.grid(row=0, column=1, sticky="ns", padx=(5, 0))
        file_x = ctk.CTkScrollbar(list_frame, orientation="horizontal", command=self.file_list.xview)
        file_x.grid(row=1, column=0, sticky="ew", pady=(5, 0))
        self.file_list.configure(yscrollcommand=file_y.set, xscrollcommand=file_x.set)
        self.file_list.bind("<Double-Button-1>", self._open_selected_output)

    def _build_console_card(self, parent):
        card = self._card(parent, row=2, column=0, columnspan=2, sticky="nsew", pady=(14, 0))
        self.console_card = card
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(card, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 8))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header,
            text="Run console",
            text_color=self.TEXT,
            font=ctk.CTkFont("Segoe UI", 13, "bold")
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            header,
            text="Live progress and diagnostic messages",
            text_color=self.MUTED,
            font=ctk.CTkFont("Segoe UI", 9)
        ).grid(row=0, column=1, sticky="e")

        self.log_text = ctk.CTkTextbox(
            card,
            height=150,
            corner_radius=10,
            fg_color=self.CONSOLE,
            text_color=self.CONSOLE_TEXT,
            border_width=0,
            font=ctk.CTkFont("Cascadia Mono", 10),
            wrap="word"
        )
        self.log_text.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))
        self.log_text.configure(state="disabled")

    def _build_footer(self):
        footer = ctk.CTkFrame(self, height=62, fg_color=self.CARD, corner_radius=0)
        footer.grid(row=2, column=0, sticky="ew")
        footer.grid_columnconfigure(1, weight=1)
        footer.grid_propagate(False)

        self.run_button = ctk.CTkButton(
            footer,
            text="Run prediction",
            command=self._start_run,
            width=150,
            height=40,
            corner_radius=10,
            fg_color=self.ACCENT,
            hover_color=self.ACCENT_HOVER,
            font=ctk.CTkFont("Segoe UI", 12, "bold")
        )
        self.run_button.grid(row=0, column=0, padx=(24, 16), pady=11)

        self.progress = ttk.Progressbar(
            footer,
            mode="indeterminate",
            style="Pro.Horizontal.TProgressbar",
            length=260
        )
        self.progress.grid(row=0, column=1, sticky="w")

        self.console_toggle_button = ctk.CTkButton(
            footer,
            text="Show console",
            command=self._toggle_console,
            width=112,
            height=34,
            corner_radius=9,
            fg_color="transparent",
            hover_color="#EEF1F6",
            border_width=1,
            border_color=self.BORDER,
            text_color=self.TEXT,
            font=ctk.CTkFont("Segoe UI", 10)
        )
        self.console_toggle_button.grid(row=0, column=2, padx=(14, 8))

        ctk.CTkLabel(
            footer,
            textvariable=self.status_var,
            text_color=self.MUTED,
            font=ctk.CTkFont("Segoe UI", 10)
        ).grid(row=0, column=3, sticky="e", padx=24)

    def _toggle_console(self):
        self._set_console_expanded(not self.console_visible)

    def _set_console_expanded(self, expanded: bool):
        self.console_visible = bool(expanded)
        if self.console_visible:
            self.console_card.grid()
            self.workspace.grid_rowconfigure(2, weight=2, minsize=185)
            self.console_toggle_button.configure(text="Hide console")
        else:
            self.console_card.grid_remove()
            self.workspace.grid_rowconfigure(2, weight=0, minsize=0)
            self.console_toggle_button.configure(text="Show console")

    def _toggle_parameter_focus(self):
        self.parameter_focus_mode = not self.parameter_focus_mode
        if self.parameter_focus_mode:
            self.result_card.grid_remove()
            self.parameter_card.grid_configure(
                row=1, column=0, columnspan=2, sticky="nsew", padx=0
            )
            self.parameter_focus_button.configure(text="Restore split view")
        else:
            self.parameter_card.grid_configure(
                row=1, column=0, columnspan=1, sticky="nsew", padx=(0, 7)
            )
            self.result_card.grid(
                row=1, column=1, sticky="nsew", padx=(7, 0)
            )
            self.parameter_focus_button.configure(text="Expand parameters")

    def _choose_pdb(self):
        path = filedialog.askopenfilename(
            title="Select PDB Structure File",
            filetypes=[("PDB Structure Files", "*.pdb *.ent *.pdb1"), ("All Files", "*.*")]
        )
        if path:
            self.pdb_var.set(path)
            if not self.outdir_var.get().strip() or self.outdir_var.get().endswith("epitope_prediction_output"):
                stem = Path(path).stem
                self.outdir_var.set(str(Path(path).parent / f"{stem}_GeoE2T_result"))
            self._detect_chains(silent=True)


# Reuse the tested workflow methods from the original Tk interface.
for _method_name in (
    "_parameter_variable_map",
    "_reset_default_parameters",
    "_infer_model_parameters",
    "_save_parameter_config",
    "_load_parameter_config",
    "_parse_optional_positive_int",
    "_choose_model",
    "_choose_outdir",
    "_detect_chains",
    "_collect_config",
    "_start_run",
    "_worker_run",
    "_poll_queue",
    "_handle_success",
    "_handle_error",
    "_append_log",
    "_clear_results",
    "_populate_results",
    "_populate_files",
    "_open_selected_output",
    "_open_output_dir",
):
    setattr(GeoE2TProfessionalApp, _method_name, getattr(GeoE2TApp, _method_name))


def main():
    app = GeoE2TProfessionalApp()
    app.mainloop()


if __name__ == "__main__":
    main()
