import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Callable

from torch_geometric.nn import (
    GCNConv,
    SAGEConv,
    GATConv,
    GINConv,
    TransformerConv,
)

# =========================
# 基础 GNN（GCN / SAGE / GAT / GIN / GraphTransformer）
# =========================
# =========================
# Ablations for GeoE2T (new models, keep GeoE2T unchanged)
# =========================


class BaseGNN(nn.Module):
    """
    通用 3 层 GNN，用于:
      - GCN
      - GraphSAGE
      - GAT
      - GIN
      - GraphTransformer (基于 TransformerConv)
    """
    def __init__(self, conv_layer: Callable, input_dim: int,
                 hidden_dim: int, output_dim: int):
        super().__init__()
        self.conv1 = conv_layer(input_dim, hidden_dim)
        self.conv2 = conv_layer(hidden_dim, hidden_dim)
        self.conv3 = conv_layer(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.3)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = F.relu(self.conv2(x, edge_index))
        x = self.dropout(x)
        x = self.conv3(x, edge_index)
        return x


# =========================
# 简单版本的 ProteinGraphTransformer（保持兼容）
# =========================

class ProteinGraphTransformer(nn.Module):
    """
    较为简洁的 TransformerConv 堆叠版本。
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.conv1 = TransformerConv(input_dim, hidden_dim, heads=2, concat=False)
        self.conv2 = TransformerConv(hidden_dim, hidden_dim, heads=2, concat=False)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.3)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = F.relu(self.conv2(x, edge_index))
        x = self.dropout(x)
        x = self.fc(x)
        return x


# =========================
# Geo-E2T: Edge-aware Epitope Transformer
# （替代原来的 ProteinGraphTransformerV2）
# =========================

class GeoE2T(nn.Module):
    """
    Geo-E2T (Edge-aware Epitope Transformer)

    设计要点：
      - 使用 TransformerConv (3 层) 进行结构感知的消息传递；
      - 使用 edge_attr 通过 edge MLP 编成 edge_geo 特征（几何/距离）；
      - neighborhood geometry encoder (NGE) 对每个节点聚合邻居的 edge_geo；
      - gate 模块用 surface flag（假定在原始 x 的最后一维）调节几何分量；
      - 最终输出节点级 logits（用于表位二分类）。

    参数:
      input_dim:   节点原始特征维度（dataset[0].num_node_features）
      hidden_dim:  主通道隐层宽度
      output_dim:  输出类别数（表位任务一般为 2）
      raw_edge_dim:    原始 edge_attr 维度（默认 5: dist + dir + rel_idx）
      edge_hidden_dim: 边特征编码维度，默认 hidden_dim // 2
      geo_dim:         NGE 中间维度，默认 hidden_dim // 2
      gate_hidden:     gate MLP 隐藏层宽度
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

        # 将原始节点特征映射到 hidden_dim
        self.node_proj = nn.Linear(input_dim, hidden_dim)

        # 边特征编码：raw_edge_attr -> edge_geo
        self.edge_mlp = nn.Sequential(
            nn.Linear(raw_edge_dim, edge_hidden_dim),
            nn.ReLU(),
            nn.Linear(edge_hidden_dim, edge_hidden_dim),
            nn.ReLU(),
        )

        # neighborhood geometry encoder (NGE): [x, x_geo_agg] -> geo-enhanced features
        self.geo_mlp = nn.Sequential(
            nn.Linear(hidden_dim + edge_hidden_dim, geo_dim),
            nn.ReLU(),
            nn.Linear(geo_dim, hidden_dim),
            nn.ReLU(),
        )

        # 3 层 TransformerConv，使用边特征
        self.conv1 = TransformerConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=4,
            concat=True,
            edge_dim=edge_hidden_dim,
        )   # 输出维度: 4 * hidden_dim
        self.norm1 = nn.LayerNorm(4 * hidden_dim)

        self.conv2 = TransformerConv(
            in_channels=4 * hidden_dim,
            out_channels=hidden_dim,
            heads=4,
            concat=True,
            edge_dim=edge_hidden_dim,
        )   # 输出维度: 4 * hidden_dim
        self.norm2 = nn.LayerNorm(4 * hidden_dim)

        self.conv3 = TransformerConv(
            in_channels=4 * hidden_dim,
            out_channels=hidden_dim,
            heads=2,
            concat=False,
            edge_dim=edge_hidden_dim,
        )   # 输出维度: hidden_dim
        self.norm3 = nn.LayerNorm(hidden_dim)

        # gate: 使用几何增强特征 + surface_flag 进行 gating
        # 假设 surface_flag 是原始 x 的最后一维
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 1, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, hidden_dim),
        )

        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(hidden_dim, output_dim)

    # ---- NGE: 使用纯 PyTorch 实现 mean aggregation（替代 torch_scatter.scatter_mean） ----
    def neighborhood_geometry_encoder(self, x, edge_index, edge_geo):
        """
        x:        [N, hidden_dim]
        edge_geo: [E, edge_hidden_dim]
        edge_index: [2, E] (row: target, col: source) 这里约定 row = edge_index[0]
        """
        row = edge_index[0]          # [E]
        N = x.size(0)

        # 按节点聚合邻居的 edge_geo（mean）
        agg = torch.zeros(
            N, edge_geo.size(1),
            device=x.device,
            dtype=x.dtype
        )
        agg.index_add_(0, row, edge_geo)  # sum over incoming edges

        deg = torch.bincount(row, minlength=N).float().to(x.device).unsqueeze(1)
        agg = agg / (deg + 1e-8)          # mean

        geo_input = torch.cat([x, agg], dim=-1)  # [N, hidden_dim + edge_hidden_dim]
        x_geo = self.geo_mlp(geo_input)          # [N, hidden_dim]
        return x_geo

    def forward(self, data):
        x_raw = data.x                      # [N, input_dim]
        edge_index = data.edge_index        # [2, E]
        edge_attr = data.edge_attr          # [E, raw_edge_dim]  (dist, dir_x,y,z, rel_idx)

        # 1) 节点/边特征预编码
        x = self.node_proj(x_raw)           # [N, hidden_dim]
        edge_geo = self.edge_mlp(edge_attr) # [E, edge_hidden_dim]

        # 2) 3 层 TransformerConv + LayerNorm + Dropout
        # 第 1 层
        x1 = self.conv1(x, edge_index, edge_attr=edge_geo)  # [N, 4*hidden_dim]
        x1 = F.relu(self.norm1(x1))
        x1 = self.dropout(x1)

        # 第 2 层
        x2 = self.conv2(x1, edge_index, edge_attr=edge_geo) # [N, 4*hidden_dim]
        x2 = F.relu(self.norm2(x2))
        x2 = self.dropout(x2)

        # 第 3 层
        x3 = self.conv3(x2, edge_index, edge_attr=edge_geo) # [N, hidden_dim]
        x3 = F.relu(self.norm3(x3))
        x3 = self.dropout(x3)

        # 3) Neighborhood Geometry Encoder (基于 x3 + edge_geo)
        x_geo = self.neighborhood_geometry_encoder(x3, edge_index, edge_geo)  # [N, hidden_dim]

        # 4) gate：用 surface_flag 调整几何分量
        # 假设 surface_flag 是原始特征的最后一维
        surface_flag = x_raw[:, -1:].clone()  # [N, 1]
        gate_input = torch.cat([x_geo, surface_flag], dim=-1)  # [N, hidden_dim + 1]
        gate = torch.sigmoid(self.gate_mlp(gate_input))        # [N, hidden_dim]

        # 5) 混合 attention 特征 x3 与几何增强特征 x_geo
        x_out = gate * x_geo + (1.0 - gate) * x3               # [N, hidden_dim]
        x_out = self.dropout(x_out)

        # 6) 输出 logits
        logits = self.fc(x_out)                                # [N, output_dim]
        return logits


class GeoE2T_NoEdgeAttr(GeoE2T):
    """
    Ablation: remove edge attributes while keeping edge-aware architecture unchanged.
    Implementation: set edge_geo to zeros, so TransformerConv receives no edge signal.
    """
    def forward(self, data):
        x_raw = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        # 1) Node/edge pre-encoding
        x = self.node_proj(x_raw)
        edge_geo = self.edge_mlp(edge_attr)

        # ---- Ablation: wipe edge signal ----
        edge_geo = torch.zeros_like(edge_geo)

        # 2) 3-layer TransformerConv stack (unchanged)
        x1 = self.conv1(x, edge_index, edge_attr=edge_geo)
        x1 = F.relu(self.norm1(x1))
        x1 = self.dropout(x1)

        x2 = self.conv2(x1, edge_index, edge_attr=edge_geo)
        x2 = F.relu(self.norm2(x2))
        x2 = self.dropout(x2)

        x3 = self.conv3(x2, edge_index, edge_attr=edge_geo)
        x3 = F.relu(self.norm3(x3))
        x3 = self.dropout(x3)

        # 3) NGE (still exists, but edge_geo is zero)
        x_geo = self.neighborhood_geometry_encoder(x3, edge_index, edge_geo)

        # 4) Gate (unchanged)
        surface_flag = x_raw[:, -1:].clone()
        gate_input = torch.cat([x_geo, surface_flag], dim=-1)
        gate = torch.sigmoid(self.gate_mlp(gate_input))

        x_out = gate * x_geo + (1.0 - gate) * x3
        x_out = self.dropout(x_out)

        logits = self.fc(x_out)
        return logits


class GeoE2T_NoNGE(GeoE2T):
    """
    Ablation: remove Neighborhood Geometry Encoder (NGE).
    Implementation: directly set x_geo = x3 (skip geometry aggregation).
    """
    def forward(self, data):
        x_raw = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        x = self.node_proj(x_raw)
        edge_geo = self.edge_mlp(edge_attr)

        x1 = self.conv1(x, edge_index, edge_attr=edge_geo)
        x1 = F.relu(self.norm1(x1))
        x1 = self.dropout(x1)

        x2 = self.conv2(x1, edge_index, edge_attr=edge_geo)
        x2 = F.relu(self.norm2(x2))
        x2 = self.dropout(x2)

        x3 = self.conv3(x2, edge_index, edge_attr=edge_geo)
        x3 = F.relu(self.norm3(x3))
        x3 = self.dropout(x3)

        # ---- Ablation: skip NGE ----
        x_geo = x3

        surface_flag = x_raw[:, -1:].clone()
        gate_input = torch.cat([x_geo, surface_flag], dim=-1)
        gate = torch.sigmoid(self.gate_mlp(gate_input))

        x_out = gate * x_geo + (1.0 - gate) * x3
        x_out = self.dropout(x_out)

        logits = self.fc(x_out)
        return logits


class GeoE2T_NoGate(GeoE2T):
    """
    Ablation: remove surface-aware gating.
    Implementation: fixed fusion between x3 and x_geo (no surface adaptivity).
    """
    def forward(self, data):
        x_raw = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        x = self.node_proj(x_raw)
        edge_geo = self.edge_mlp(edge_attr)

        x1 = self.conv1(x, edge_index, edge_attr=edge_geo)
        x1 = F.relu(self.norm1(x1))
        x1 = self.dropout(x1)

        x2 = self.conv2(x1, edge_index, edge_attr=edge_geo)
        x2 = F.relu(self.norm2(x2))
        x2 = self.dropout(x2)

        x3 = self.conv3(x2, edge_index, edge_attr=edge_geo)
        x3 = F.relu(self.norm3(x3))
        x3 = self.dropout(x3)

        x_geo = self.neighborhood_geometry_encoder(x3, edge_index, edge_geo)

        # ---- Ablation: no gate (fixed mixing) ----
        x_out = 0.5 * x_geo + 0.5 * x3
        x_out = self.dropout(x_out)

        logits = self.fc(x_out)
        return logits
# =========================
# 工厂函数
# =========================

def get_model(name: str, input_dim: int, hidden_dim: int, output_dim: int) -> nn.Module:
    """
    根据名称返回对应模型实例。
      - 'GCN'
      - 'GraphSAGE'
      - 'GAT'
      - 'GIN'
      - 'GraphTransformer'
      - 'ProteinGraphTransformer'
      - 'ProteinGraphTransformerV2' -> GeoE2T
    """
    if name == "GCN":
        return BaseGNN(GCNConv, input_dim, hidden_dim, output_dim)

    if name == "GraphSAGE":
        return BaseGNN(SAGEConv, input_dim, hidden_dim, output_dim)

    if name == "GAT":
        return BaseGNN(
            lambda in_dim, out_dim: GATConv(in_dim, out_dim, heads=2, concat=False),
            input_dim,
            hidden_dim,
            output_dim,
        )

    if name == "GIN":
        return BaseGNN(
            lambda in_dim, out_dim: GINConv(
                nn.Sequential(
                    nn.Linear(in_dim, out_dim),
                    nn.ReLU(),
                    nn.Linear(out_dim, out_dim),
                )
            ),
            input_dim,
            hidden_dim,
            output_dim,
        )

    if name == "GraphTransformer":
        return BaseGNN(
            lambda in_dim, out_dim: TransformerConv(in_dim, out_dim),
            input_dim,
            hidden_dim,
            output_dim,
        )

    if name == "ProteinGraphTransformer":
        return ProteinGraphTransformer(input_dim, hidden_dim, output_dim)

    if name == "ProteinGraphTransformerV2":
        # 这里直接返回 Geo-E2T
        # 注意：raw_edge_dim 默认是 5，如需修改可以在这里改成 dataset 真实 edge_attr 维度
        return GeoE2T(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            raw_edge_dim=5,
        )
    if name == "GeoE2T_noedge":
        return GeoE2T_NoEdgeAttr(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            raw_edge_dim=5,
        )

    if name == "GeoE2T_nonge":
        return GeoE2T_NoNGE(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            raw_edge_dim=5,
        )

    if name == "GeoE2T_nogate":
        return GeoE2T_NoGate(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            raw_edge_dim=5,
        )

    raise ValueError(f"Unknown model name: {name}")
