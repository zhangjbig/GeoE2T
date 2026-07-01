import torch
from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader as GeoDataLoader
from sklearn.model_selection import train_test_split
import random
from collections import Counter
from tqdm import tqdm
import numpy as np
from torch_geometric.data import Batch
# 分层划分训练集与验证集，确保正负样本均衡
def stratified_split(dataset, seed=42, train_ratio=0.8):
    random.seed(seed)
    pos_graphs = [i for i, graph in enumerate(dataset) if (graph.y == 1).sum() > 0]
    neg_graphs = [i for i, graph in enumerate(dataset) if (graph.y == 0).sum() > 0]

    random.shuffle(pos_graphs)
    random.shuffle(neg_graphs)

    train_pos = int(len(pos_graphs) * train_ratio)
    train_neg = int(len(neg_graphs) * train_ratio)

    train_idx = pos_graphs[:train_pos] + neg_graphs[:train_neg]
    val_idx = pos_graphs[train_pos:] + neg_graphs[train_neg:]

    random.shuffle(train_idx)
    random.shuffle(val_idx)

    return train_idx, val_idx


# 节点均衡采样 Batch Loader
class NodeBasedBalancedBatchLoader:
    def __init__(self, dataset, batch_size, positive_oversample_factor=10, negative_sample_factor=1):
        self.dataset = dataset
        self.batch_size = batch_size
        self.positive_oversample_factor = positive_oversample_factor
        self.negative_sample_factor = negative_sample_factor

        # 收集所有正负节点
        self.pos_nodes = []
        self.neg_nodes = []

        for graph in dataset:
            pos_indices = (graph.y == 1).nonzero(as_tuple=True)[0]
            neg_indices = (graph.y == 0).nonzero(as_tuple=True)[0]

            self.pos_nodes.extend([(graph, idx.item()) for idx in pos_indices])
            self.neg_nodes.extend([(graph, idx.item()) for idx in neg_indices])

        print(f"✅ Loader summary — Original Pos: {len(self.pos_nodes)}, Neg: {len(self.neg_nodes)}")

        # 扩充样本池
        self.pos_nodes = self.pos_nodes * self.positive_oversample_factor
        self.neg_nodes = self.neg_nodes * self.negative_sample_factor

        print(f"✅ Loader summary — After balance Pos: {len(self.pos_nodes)}, Neg: {len(self.neg_nodes)}")

        self.samples = self.pos_nodes + self.neg_nodes
        random.shuffle(self.samples)

        self.num_batches = len(self.samples) // self.batch_size
        print(f"✅ Total batches created: {self.num_batches}")

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        batch = []
        for (graph, node_idx) in self.samples:
            batch.append((graph, node_idx))
            if len(batch) == self.batch_size:
                yield self.collate(batch)
                batch = []

    @staticmethod
    def collate(batch):
        graphs, node_indices = zip(*batch)
        batch_graph = Batch.from_data_list([g for g in graphs])
        batch_graph.node_indices = torch.tensor(node_indices)
        return batch_graph
# 创建训练与验证的 DataLoader
def create_loaders(dataset, train_idx, val_idx, batch_size):
    print("\n✅ Loader summary — Train set:")
    train_set = [dataset[i] for i in train_idx]
    train_loader = NodeBasedBalancedBatchLoader(train_set, batch_size, positive_oversample_factor=5)
    print(f"✅ Total batches created: {len(train_loader)}")

    print("\n✅ Loader summary — Val set:")
    val_set = [dataset[i] for i in val_idx]
    val_loader = NodeBasedBalancedBatchLoader(val_set, batch_size, positive_oversample_factor=5)
    print(f"✅ Total batches created: {len(val_loader)}")

    return train_loader, val_loader