import os
import torch
from tqdm import tqdm

def pack_dataset(input_folder, output_file):
    dataset = []
    for file_name in tqdm(os.listdir(input_folder), desc="Packing dataset"):
        if file_name.endswith(".pt"):
            file_path = os.path.join(input_folder, file_name)
            data = torch.load(file_path)
            dataset.append(data)

    torch.save(dataset, output_file)
    print(f"✅ Dataset saved to {output_file}. Total graphs: {len(dataset)}")

if __name__ == "__main__":
    input_folder = "./graph_dataset"
    output_file = "data/processed/dataset.pt"
    pack_dataset(input_folder, output_file)
