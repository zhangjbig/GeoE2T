# GeoE2T: Structure-Based B-Cell Epitope Prediction

GeoE2T is a structure-informed graph neural network framework for residue-level B-cell epitope prediction. Protein structures are converted into residue graphs, processed with edge-aware graph transformer layers and a neighborhood geometry encoder, and scored at the residue level.

The repository contains scripts for structure preparation, graph dataset construction, dataset visualization, model training, benchmarking, ablation analysis, reporting, and graphical inference.

\---

## 1\. Main Features

* Residue-level graph construction from PDB structures
* Node features combining amino-acid identity and residue-level structural descriptors
* Edge features describing residue distance, direction, and relative sequence index
* Edge-aware `TransformerConv`-based GeoE2T model
* Benchmarking against common GNN architectures
* Ablation experiments
* Training and evaluation result export
* Local graphical interface for prediction from a PDB file
* CPU and CUDA inference support
* CSV and publication-ready figure output

\---

## 2\. Project Structure

```text
GeoE2T/
├── config.py                 # Central project and training configuration
├── dataset\\\_utils.py          # Dataset loading and graph-processing utilities
├── models.py                 # GeoE2T and benchmark model definitions
├── utils.py                  # Shared training, evaluation, and plotting functions
├── train.py                  # Core model-training functions
│
├── step1getpdb.py            # Step 1: obtain or organize PDB structures
├── step2datepack.py          # Step 2: construct and package graph datasets
├── step3plotdata.py          # Step 3: summarize and visualize dataset properties
├── step4train.py             # Step 4: launch training and evaluation
│
├── replittest.py             # Repeated evaluation
├── report\\\_generator.py       # Generate summary reports from result files
├── run\\\_UI.py                 # Graphical residue-level epitope prediction interface
│
├── requirements.txt          # Python dependencies
├── data/processed/dataset.pt                # Serialized PyTorch Geometric dataset
├── sabdab\\\_summary\\\_all.tsv    # SAbDab-derived structure metadata
├── data/example/7f6g.pdb                 # AGTR1 structure file
│
├── model/                    # Saved model weights
├── results/geoe2t/           # GeoE2T training results
├── results/benchmark/        # Benchmark-model results
├── results/ablation/         # Ablation-study results
└── AT1R\\\_result/              # AGTR1 inference output
```

> Script behavior and file paths can be adjusted in `config.py`. Check the current script arguments before running a step if the local implementation has been modified.

\---

## 3\. Environment and Installation

### Supported platform

* Windows or Linux
* Python 3.10
* CPU or NVIDIA GPU

This repository contains data preparation, graph construction, model training, benchmarking, ablation analysis, evaluation, report generation, and graphical inference code. A small manually selected dependency list is therefore not sufficient for the complete workflow.

The project-level `requirements.txt` is the authoritative dependency specification and should be used to create the full runtime and training environment.

### Create a clean Conda environment

```bash
conda create -n geoe2t python=3.10 pip tk -y
conda activate geoe2t
python -m pip install --upgrade pip setuptools wheel
```

### Install the complete project requirements

Run the following command from the repository root:

```bash
python -m pip install -r requirements.txt
```

This installs the dependencies required by the complete project rather than only the graphical prediction interface.

### PyTorch and PyTorch Geometric

The PyTorch build must match the target hardware. If `torch` is not pinned directly in `requirements.txt`, install it before the remaining requirements.

CPU-only installation:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

For an NVIDIA GPU, use the PyTorch installation command appropriate for the local driver and supported CUDA runtime.

After PyTorch is installed, install PyTorch Geometric if it is not already included in `requirements.txt`:

```bash
python -m pip install torch-geometric
```

Then install or complete the remaining project requirements:

```bash
python -m pip install -r requirements.txt
```

## 4\. Data Preparation and Training Workflow

The standard workflow follows four steps.

### Step 1: Prepare structures

```bash
python step1getpdb.py
```

Expected output:

```text
all\\\_structures/
```

This step obtains or organizes the PDB structures required for graph construction.

### Step 2: Build the graph dataset

```bash
python step2datepack.py
```

Expected outputs may include:

```text
graph\\\_dataset/
data/processed/dataset.pt
```

Each protein or antibody-antigen structure is represented as a PyTorch Geometric graph.

Typical node features include:

```text
20-dimensional amino-acid one-hot encoding
heavy-atom count
average B-factor
residue RMS radius
neighbor count
surface flag
```

Typical edge features include:

```text
Cα distance
direction x
direction y
direction z
relative residue index
```

### Step 3: Plot dataset statistics

```bash
python step3plotdata.py
```

This step generates dataset-level summaries and figures, depending on the current configuration.

### Step 4: Train and evaluate models

```bash
python step4train.py
```

Training outputs are written to the configured result directories, such as:

```text
results/geoe2t/
results/benchmark/
results/ablation/
model/
```

Model weights are normally saved as `.pth` or `.pt` files under `model/`.

\---

## 5\. Graphical Prediction Interface

Launch the local graphical interface:

```bash
python run\\\_UI.py
```

The interface allows the user to:

* Select a local PDB or PDB1 structure file
* Select a trained `.pth` or `.pt` model
* Detect available chains
* Select one or more target chains
* Adjust model, graph, threshold, device, and plotting parameters
* Run prediction without using command-line arguments
* Review predicted positive residues
* Open exported result files and the output directory

For multiple chains, use a vertical bar:

```text
A|B
```

### Important model-loading note

The model architecture parameters in the interface must match those used during training, particularly:

```text
hidden\\\_dim
edge\\\_hidden\\\_dim
geo\\\_dim
gate\\\_hidden
output\\\_dim
raw\\\_edge\\\_dim
```

A mismatch may cause a `state\\\_dict` loading error.

\---

## 6\. Inference Inputs

### Required inputs

1. Protein structure file:

```text
\\\*.pdb
\\\*.pdb1
```

2. Trained model weights:

```text
\\\*.pth
\\\*.pt
```

3. Target chain identifier:

```text
A
```

or:

```text
A|B
```

### Common default parameters

```text
hidden\\\_dim: 96
probability threshold: 0.5
graph distance threshold: 5.0 Å
target chain: A
device: auto
```

\---

## 7\. Inference Outputs

A prediction run can generate:

```text
residue\\\_predictions.csv
top20\\\_epitopes.csv
probability\\\_curve.png
sequence\\\_heatstrip.png
epitope\\\_structure.png
epitope\\\_structure\\\_two\\\_views.png
run\\\_config.json
```

### `residue\\\_predictions.csv`

Contains residue-level predictions:

```text
NodeIndex
Chain
ResidueNumber
InsertionCode
ResidueName3
Probability
PredLabel
```

### `top20\\\_epitopes.csv`

Contains the highest-scoring residues ranked by predicted epitope probability. The number of exported residues may change when `Top N` is adjusted in the interface.

### `probability\\\_curve.png`

Shows predicted epitope probability along residue order.

### `sequence\\\_heatstrip.png`

Shows a wrapped residue-level probability strip. Residues above the selected threshold are highlighted.

### `epitope\\\_structure.png`

Maps predicted positive residues onto the three-dimensional residue coordinate trace.

### `epitope\\\_structure\\\_two\\\_views.png`

Shows the same predicted residues from two viewing angles.

### `run\\\_config.json`

Records the parameters used for the run, including model dimensions, graph parameters, plotting settings, selected device, and target chains.

\---

## 

