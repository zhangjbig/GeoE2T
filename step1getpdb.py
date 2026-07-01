import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from Bio.PDB import PDBParser, NeighborSearch
import os

# ✅ 参数配置
distance_threshold = 5.0  # 边阈值 (Å)
interface_threshold = 5.0  # 接触定义阈值 (Å)

AA_LIST = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS',
           'GLU', 'GLN', 'GLY', 'HIS', 'ILE',
           'LEU', 'LYS', 'MET', 'PHE', 'PRO',
           'SER', 'THR', 'TRP', 'TYR', 'VAL']

def residue_one_hot(resname):
    one_hot = [0] * len(AA_LIST)
    if resname in AA_LIST:
        one_hot[AA_LIST.index(resname)] = 1
    return one_hot

def parse_remark_chains(pdb_file):
    hchain, lchain, agchain = None, None, None
    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith('REMARK   5 PAIRED_HL'):
                parts = line.strip().split()
                for part in parts:
                    if part.startswith('HCHAIN='):
                        hchain = part.split('=')[1]
                    elif part.startswith('LCHAIN='):
                        lchain = part.split('=')[1]
                    elif part.startswith('AGCHAIN='):
                        agchain = part.split('=')[1]
                break
    return hchain, lchain, agchain

def compute_residue_features(residue, all_residues, center, neighbor_search):
    heavy_atom_count = sum(1 for atom in residue if atom.element != 'H')
    b_factors = [atom.bfactor for atom in residue]
    avg_bfactor = np.mean(b_factors) if b_factors else 0.0
    coords = np.array([atom.coord for atom in residue])
    rms_radius = np.sqrt(np.mean(np.sum((coords - center)**2, axis=1))) if len(coords) > 0 else 0.0
    neighbors = neighbor_search.search(center, 5.0, level='R')
    neighbor_count = len(neighbors) - 1 if residue in neighbors else len(neighbors)
    surface_flag = 1 if neighbor_count < 6 else 0
    return [heavy_atom_count, avg_bfactor, rms_radius, neighbor_count, surface_flag]

def process_pdb(pdb_file, antigen_chains, antibody_chains, output_dir):
    parser = PDBParser(QUIET=True, PERMISSIVE=True)
    try:
        structure = parser.get_structure('complex', pdb_file)
    except Exception as e:
        print(f"Failed to parse {pdb_file}: {e}")
        return

    model = structure[0]
    all_atoms = list(model.get_atoms())
    neighbor_search = NeighborSearch(all_atoms)

    antigen_residues = []
    antigen_residue_idx = {}
    node_features = []
    ca_positions = []
    idx = 0

    for chain in model:
        if chain.id in antigen_chains:
            for residue in chain.get_residues():
                if residue.id[0] != ' ':
                    continue
                atom_coords = np.array([atom.coord for atom in residue])
                center = atom_coords.mean(axis=0)
                ca_coord = next((atom.coord for atom in residue if atom.get_id() == 'CA'), center)
                one_hot = residue_one_hot(residue.resname)
                numeric_feats = compute_residue_features(residue, model.get_residues(), center, neighbor_search)
                feature_vec = one_hot + numeric_feats
                node_features.append(feature_vec)
                ca_positions.append(ca_coord)
                antigen_residues.append(residue)
                antigen_residue_idx[(chain.id, residue.id[1])] = idx
                idx += 1

    if len(antigen_residues) == 0:
        print(f"No antigen residues found in {pdb_file}. Skipping.")
        return

    node_features = torch.tensor(node_features, dtype=torch.float)

    edge_index = []
    edge_attr = []
    for i in range(len(ca_positions)):
        for j in range(i + 1, len(ca_positions)):
            vec_ij = ca_positions[j] - ca_positions[i]
            dist = np.linalg.norm(vec_ij)
            if dist <= distance_threshold:
                direction = vec_ij / (np.linalg.norm(vec_ij) + 1e-8)
                direction = direction.tolist()
                relative_index = j - i
                edge_index.append([i, j])
                edge_attr.append([dist] + direction + [relative_index])
                edge_index.append([j, i])
                edge_attr.append([dist] + (-np.array(direction)).tolist() + [-relative_index])

    if len(edge_index) == 0:
        print(f"No edges found in {pdb_file}. Skipping.")
        return

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    antibody_atoms = [atom for chain in model if chain.id in antibody_chains for atom in chain.get_atoms()]
    if len(antibody_atoms) == 0:
        print(f"No antibody atoms found in {pdb_file}. Skipping.")
        return

    ab_search = NeighborSearch(antibody_atoms)
    labels = []
    for residue in antigen_residues:
        is_interface = 0
        for atom in residue:
            if len(ab_search.search(atom.coord, interface_threshold)) > 0:
                is_interface = 1
                break
        labels.append(is_interface)

    labels = torch.tensor(labels, dtype=torch.long)

    data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr, y=labels)
    pdb_id = os.path.basename(pdb_file).split('.')[0]
    torch.save(data, os.path.join(output_dir, f"{pdb_id}.pt"))
    print(f"✅ Processed {pdb_id} | Nodes: {data.x.shape[0]}, Positives: {labels.sum().item()}")

def main():
    pdb_dir = "./all_structures/imgt"
    summary_file = "./data/raw/sabdab_summary_all.tsv"
    output_dir = "./graph_dataset"

    os.makedirs(output_dir, exist_ok=True)
    summary = pd.read_csv(summary_file, sep='\t')

    for idx, row in summary.iterrows():
        pdb_id = row["pdb"]
        pdb_file = os.path.join(pdb_dir, f"{pdb_id}.pdb")

        if not os.path.isfile(pdb_file):
            print(f"Missing PDB: {pdb_id}")
            continue

        hchain, lchain, agchain = parse_remark_chains(pdb_file)
        if agchain in [None, "NONE"] or (hchain in [None, "NONE"] and lchain in [None, "NONE"]):
            print(f"Skipping {pdb_id}: incomplete chain info.")
            continue

        antigen_chains = [c for c in agchain.split('|') if c != 'NONE']
        antibody_chains = [c for c in [hchain, lchain] if c != 'NONE']

        process_pdb(pdb_file, antigen_chains, antibody_chains, output_dir)

if __name__ == "__main__":
    main()
