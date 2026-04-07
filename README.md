<h1>
    <p align="center">
        FACET: A Fragment-Aware Conformer Ensemble Transformer
    </p>
</h1>

<p align="center">
    <a href="https://iclr.cc/virtual/2026">
        <img alt="ICLR 2026" src="https://img.shields.io/badge/ICLR-2026-blue.svg">
    </a>
    <a href="https://lightning.ai/docs/pytorch/stable">
        <img alt="PyTorch Lightning" src="https://img.shields.io/badge/pytorch-lightning-blue.svg?logo=PyTorch%20Lightning">
    </a>
    <a href="https://opensource.org/license/MIT">
        <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green.svg">
    </a>
    <a href="https://arxiv.org/abs/xxxx.xxxxx">
        <img alt="arXiv" src="https://img.shields.io/badge/arXiv-Paper-red.svg">
    </a>
</p>

<p align="center">
    This repository contains the official PyTorch implementation of:<br>
    <b>FACET: A Fragment-Aware Conformer Ensemble Transformer (ICLR 2026)</b><br>
    <a href="https://arxiv.org/abs/xxxx.xxxxx">[Paper]</a> <a href="#">[Poster]</a>
</p>

<p align="center">
    <em>
    Duy M. H. Nguyen<sup>1,2,3</sup>, Trung Q. Nguyen<sup>3</sup>, Ha T. H. Le<sup>3</sup>, Mai Thanh Nhat Truong<sup>3</sup>, TrungTin Nguyen<sup>4,5</sup>, Nhat Ho<sup>6</sup>, Khoa D Doan<sup>7</sup>, Duy Duong-Tran<sup>8</sup>, Li Shen<sup>8</sup>, Daniel Sonntag<sup>3,9</sup>, James Zou<sup>10</sup>, Mathias Niepert<sup>1,2</sup>, Hyojin Kim<sup>11</sup>, Jonathan E Allen<sup>11</sup>
    </em>
</p>

<p align="center">
    <sup>1</sup>Max Planck Research School for Intelligent Systems (IMPRS-IS) &nbsp;
    <sup>2</sup>University of Stuttgart &nbsp;
    <sup>3</sup>DFKI &nbsp;
    <sup>4</sup>ARC Centre of Excellence for the Mathematical Analysis of Cellular Systems &nbsp;
    <sup>5</sup>Queensland University of Technology &nbsp;
    <sup>6</sup>University of Texas at Austin &nbsp;
    <sup>7</sup>VinUniversity &nbsp;
    <sup>8</sup>University of Pennsylvania &nbsp;
    <sup>9</sup>Oldenburg University &nbsp;
    <sup>10</sup>Stanford University &nbsp;
    <sup>11</sup>Lawrence Livermore National Labs
</p>

<p align="center">
   <img src="assets/facet_overview.png" alt="FACET Overview" width="800"/>
</p>

<p align="center">
    <b>Figure 1:</b> FACET processes 2D molecular graphs with fragment augmentation and multiple 3D conformers through a frozen fragment-aware Graph Transformer pre-trained to approximate FGW distances, enabling scalable geometry-aware molecular property prediction.
</p>

---

## Table of Contents

- [News](#news)
- [Highlights](#highlights)
- [Architecture Overview](#architecture-overview)
- [Results](#results)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Training Pipeline](#training-pipeline)
  - [Quickstart](#quickstart)
  - [Stage 1: Train 2D and 3D MPNNs](#stage-1-train-2d-and-3d-mpnns)
  - [Stage 2: Train Graph Transformer](#stage-2-train-graph-transformer)
  - [Stage 3: End-to-End Fine-tuning](#stage-3-end-to-end-fine-tuning)
- [Project Structure](#project-structure)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)
- [License](#license)

---

## News

- **[ICLR 2026]** FACET is accepted at ICLR 2026!
- **[04/2026]** First release of the official codebase.

---

## Highlights

- **Scalable geometry-aware conformer aggregation.** FACET replaces the computationally expensive Fused Gromov-Wasserstein (FGW) alignment with a trainable Graph Transformer, enabling efficient, deterministic attention-based inference with theoretical approximation bounds.

- **Fragment-level structural priors.** We introduce a unified 2D-3D representation learning approach that embeds fragment-level structural priors (rings, paths, linkers) into both 2D message passing and 3D spatial self-attention, capturing multi-scale interactions between molecular topology and geometry.

- **Over 6x faster with state-of-the-art performance.** FACET delivers over 6x faster aggregation than prior geometry-aware FGW-based baselines and achieves state-of-the-art results across six benchmarks, including molecular property prediction (MoleculeNet) and Boltzmann-weighted ensemble tasks (MARCEL), scaling to datasets with up to 75,000 molecules.

<p align="center">
   <img src="assets/training_time.png" alt="Training Time Comparison" width="750"/>
</p>

<p align="center">
    <b>Figure 3:</b> One-epoch training time comparison between ConAN-FGW and FACET on MARCEL benchmark datasets Drugs-75K and Kraken. FACET achieves 5-6x speedup.
</p>

---

## Architecture Overview

FACET employs a **three-stage training pipeline**:

| Stage | Description | Key Components |
|:---:|---|---|
| **Stage 1** | Train 2D and 3D MPNNs jointly | 2D MPNN (GAT) on atom graph + fragment graph, 3D MPNN (SchNet/ViSNet) on conformers |
| **Stage 2** | Train Graph Transformer | Graphormer learns to approximate pairwise FGW distances in embedding space |
| **Stage 3** | End-to-end fine-tuning | Frozen Graph Transformer + MLP adaptors + 2D/3D MPNNs for downstream prediction |

**Fragment-Enhanced 2D Representation.** Molecules are decomposed into chemically meaningful substructures (rings, paths, junction nodes) using [RingPath decomposition](https://arxiv.org/abs/2302.01129). A separate 2D-MPNN operates on the fragment-level graph, and fragment embeddings are fused back into atom-level representations.

<p align="center">
   <img src="assets/fragment_visualization_kraken.png" alt="Fragment Visualization" width="700"/>
</p>

<p align="center">
    <b>Figure 6:</b> RingsPaths decomposition on molecules from the Kraken dataset. Top: original 2D structures; Bottom: fragment decomposition where each color represents a distinct structural fragment (ring or path).
</p>

**FGW-Guided Graph Transformer.** The Graph Transformer is pre-trained to map conformer representations into a latent space where pairwise Euclidean distances approximate FGW distances. This enables fast, permutation-invariant conformer integration.

<p align="center">
   <img src="assets/fgw_correlation.png" alt="FGW Correlation" width="750"/>
</p>

<p align="center">
    <b>Figure 2:</b> Strong correlation between true FGW distances and Graph Transformer embedding distances across four MoleculeNet datasets (&#961; = 0.81-0.96).
</p>

---

## Results

### MoleculeNet Benchmark (MSE &#8595;)

Comparison with state-of-the-art methods on molecular property regression. FACET uses a SchNet backbone.

| Model | Lipo | ESOL | FreeSolv | BACE |
|:---|:---:|:---:|:---:|:---:|
| D-MPNN | 0.534 &pm; 0.022 | 0.923 &pm; 0.045 | 4.213 &pm; 0.068 | 0.723 &pm; 0.021 |
| Attentive FP | 0.520 &pm; 0.001 | 0.771 &pm; 0.026 | 4.197 &pm; 0.193 | - |
| ChemBERTa-2* | 0.639 &pm; 0.006 | 0.795 &pm; 0.033 | - | 1.858 &pm; 0.029 |
| UniMol | **0.374 &pm; 0.012** | 0.741 &pm; 0.014 | 2.867 &pm; 0.186 | - |
| ChemProp3D | 0.602 &pm; 0.035 | 0.681 &pm; 0.023 | 2.014 &pm; 0.182 | 0.815 &pm; 0.170 |
| ConAN-FGW | 0.422 &pm; 0.016 | 0.529 &pm; 0.022 | 1.068 &pm; 0.083 | 0.549 &pm; 0.016 |
| **FACET** | 0.424 &pm; 0.009 | **0.516 &pm; 0.044** | **0.967 &pm; 0.082** | **0.495 &pm; 0.034** |

### FACET with Different Backbones (MSE &#8595;)

| Model | Lipo | ESOL | FreeSolv | BACE |
|:---|:---:|:---:|:---:|:---:|
| ConAN (ViSNet) | 0.55 &pm; 0.45 | 1.03 &pm; 0.12 | 0.69 &pm; 0.03 | 0.61 &pm; 0.15 |
| ConAN-FGW (ViSNet) | 0.50 &pm; 0.01 | 0.55 &pm; 0.05 | 0.64 &pm; 0.02 | **0.47 &pm; 0.01** |
| FACET (ViSNet) | **0.48 &pm; 0.01** | **0.53 &pm; 0.05** | **0.61 &pm; 0.02** | **0.47 &pm; 0.01** |
| | | | | |
| ConAN (SchNet) | 0.56 &pm; 0.013 | 0.57 &pm; 0.019 | 1.50 &pm; 0.16 | 0.64 &pm; 0.051 |
| ConAN-FGW (SchNet) | **0.42 &pm; 0.02** | 0.53 &pm; 0.02 | 1.07 &pm; 0.08 | 0.55 &pm; 0.02 |
| FACET (SchNet) | **0.42 &pm; 0.01** | **0.52 &pm; 0.04** | **0.97 &pm; 0.08** | **0.50 &pm; 0.03** |

---

## Installation

### Prerequisites
- Ubuntu 18.04+
- CUDA 11+
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
- Python 3.9
- [PyTorch](https://pytorch.org/) 2.0+
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/latest/)

### Setup

```bash
git clone https://github.com/duyhominhnguyen/FACET.git
cd FACET

# Create conda environment
conda create -n facet python=3.9
conda activate facet

# Install PyTorch (adjust CUDA version as needed)
pip install torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1

# Install remaining dependencies
conda env update -n facet --file environment.yml
```

Alternatively, using the Makefile:

```bash
make create_environment
make requirements
```

### Verify Installation

```bash
make lint    # Run flake8 + isort + black checks
make format  # Auto-format with black
```

---

## Data Preparation

### MoleculeNet Datasets

We evaluate on four MoleculeNet datasets for molecular property regression:

| Dataset | Train | Valid | Test | Total | Target Property |
|:---|:---:|:---:|:---:|:---:|:---|
| Lipo | 2940 | 420 | 840 | 4200 | Lipophilicity |
| ESOL | 789 | 112 | 227 | 1128 | Solubility (log mol/L) |
| FreeSolv | 449 | 64 | 129 | 642 | Hydration free energy |
| BACE | 1059 | 151 | 303 | 1513 | Inhibitory concentration (pIC<sub>50</sub>) |

### MARCEL Datasets

For Boltzmann-weighted ensemble prediction:

| Dataset | Train | Valid | Test | Total |
|:---|:---:|:---:|:---:|:---:|
| Drugs-75K | 52569 | 7509 | 15021 | 75099 |
| Kraken | 1086 | 155 | 311 | 1552 |

### Download

Download the benchmark datasets from [this link](https://mega.nz/folder/X9VEXb7D#xv6fXIon_00tgevNMZn73A) and place them in the `data/` directory:

```
data/
├── esol/
│   ├── esol.csv
│   ├── train.csv, val.csv, test.csv
│   ├── conformers_train/, conformers_val/, conformers_test/
│   └── spd/
├── lipo/
├── freesolv/
└── bace/
```

---

## Training Pipeline

### Quickstart

Run the full FACET pipeline on ESOL with SchNet backbone:

```bash
bash conan_fgw/script/facet_transformer_single_stage/run_facet_transformer_individual.sh \
    esol 5 5 0 facet_esol 0.002
```

**Arguments:** `<dataset> <num_conformers> <num_runs> <gpu_device> <exp_name> <learning_rate>`

Supported datasets: `esol`, `freesolv`, `bace`, `lipo`

---

### Stage 1: Train 2D and 3D MPNNs

Train the 2D MPNN (GAT on atom + fragment graphs) and 3D MPNN (SchNet/ViSNet) jointly for 150 epochs. The 2D fragment features are fused into atom representations via RingPath decomposition.

```bash
export WORKDIR=$(pwd)
export PYTHONPATH="$WORKDIR:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0

python conan_fgw/src/train_val.py \
    --config_path=${WORKDIR}/conan_fgw/config/schnet/property_regression/esol/esol_5.yaml \
    --cuda_device=0 \
    --data_root=${WORKDIR} \
    --number_of_runs=5 \
    --checkpoints_dir=${WORKDIR}/models \
    --logs_dir=${WORKDIR}/outputs \
    --run_name=schnet_esol_5_conan_fgw_pre \
    --stage=conan_fgw_pre \
    --model_name=schnet \
    --learning_rate=0.002
```

> **Note:** For `freesolv`, use `n_cfm=10` (10 conformers); for all other datasets, use `n_cfm=5`.

### Stage 2: Train Graph Transformer

Extract 3D features, 2D fragments, shortest-path distances, and FGW distances from Stage 1, then train a Graphormer (12 layers, 8 heads, hidden dim 64, 372K params) to approximate pairwise FGW distances for 700 epochs.

```bash
# Step 2a: Extract features and compute FGW distances
python conan_fgw/src/save_fgw_distance.py \
    --config_path=${WORKDIR}/conan_fgw/config/schnet/property_regression/esol/esol_5.yaml \
    --data_root=${WORKDIR} \
    --model_name=schnet \
    --stage=conan_fgw_pre \
    --conan_fgw_pre_ckpt_dir=${WORKDIR}/models/schnet_esol_5_conan_fgw_pre/<run_id>

# Step 2b: Train Graph Transformer (uses external Graphormer codebase)
# See run_facet_transformer_stage2.sh for details
# Training: 700 epochs, lr=1e-4
```

### Stage 3: End-to-End Fine-tuning

Freeze the pre-trained Graph Transformer and train the full model end-to-end (2D/3D MPNNs + MLP adaptor layers) for 400 epochs with lr=5e-4.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3

python conan_fgw/src/train_val.py \
    --config_path=${WORKDIR}/conan_fgw/config/schnet/property_regression/esol/esol_5_bc.yaml \
    --cuda_device=0 \
    --data_root=${WORKDIR} \
    --number_of_runs=5 \
    --checkpoints_dir=${WORKDIR}/models \
    --logs_dir=${WORKDIR}/outputs \
    --run_name=schnet_esol_5_facet \
    --stage=conan_fgw \
    --model_name=schnet \
    --conan_fgw_pre_ckpt_dir=${WORKDIR}/models/schnet_esol_5_conan_fgw_pre/<run_id>
```

---

## Project Structure

```
FACET/
├── conan_fgw/
│   ├── config/                          # Experiment configurations
│   │   └── <model>/<task>/<dataset>/    # e.g., schnet/property_regression/esol/
│   │       ├── esol_5.yaml              # Stage 1 config
│   │       └── esol_5_bc.yaml           # Stage 3 config
│   ├── script/                          # Training scripts
│   │   └── facet_transformer_single_stage/
│   │       ├── run_facet_transformer_individual.sh   # Main entry point
│   │       ├── run_facet_transformer_stage1.sh       # Stage 1
│   │       ├── run_facet_transformer_extract_feat.sh # Feature extraction
│   │       ├── run_facet_transformer_stage2.sh       # Stage 2 (Graph Transformer)
│   │       └── run_facet_transformer_stage3.sh       # Stage 3
│   └── src/
│       ├── train_val.py                 # Main training entry point
│       ├── trainer.py                   # PyTorch Lightning trainer
│       ├── experiments.py               # Experiment classes
│       ├── config_parser.py             # Config + CLI argument parsing
│       ├── save_fgw_distance.py         # FGW distance computation
│       ├── data/
│       │   ├── datasets.py              # Dataset classes + fragment graph construction
│       │   ├── datamodules.py           # PyTorch Lightning DataModule
│       │   └── splitters.py             # Train/val/test splits
│       └── model/
│           ├── common.py                # Base models, losses, metrics
│           ├── schnet_based_models.py   # SchNet/ViSNet model variants
│           ├── graph_embeddings/        # Backbone implementations (SchNet, ViSNet, GAT)
│           └── fgw/                     # Fused Gromov-Wasserstein module
├── data/                                # Benchmark datasets
├── models/                              # Saved checkpoints
├── outputs/                             # Training logs
├── environment.yml                      # Conda dependencies
├── Makefile                             # Build/lint/format commands
└── README.md
```

---

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{nguyen2026facet,
  title={FACET: A Fragment-Aware Conformer Ensemble Transformer},
  author={Nguyen, Duy M. H. and Nguyen, Trung Q. and Le, Ha T. H. and Truong, Mai Thanh Nhat and Nguyen, TrungTin and Ho, Nhat and Doan, Khoa D and Duong-Tran, Duy and Shen, Li and Sonntag, Daniel and Zou, James and Niepert, Mathias and Kim, Hyojin and Allen, Jonathan E},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```

FACET extends our prior work ConAN-FGW (ICML 2024):

```bibtex
@inproceedings{nguyen2024structure,
  title={Structure-Aware E(3)-Invariant Molecular Conformer Aggregation Networks},
  author={Nguyen, Duy MH and Lukashina, Nina and Nguyen, Tai and Le, An T and Nguyen, TrungTin and Ho, Nhat and Peters, Jan and Sonntag, Daniel and Zaverkin, Viktor and Niepert, Mathias},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2024}
}
```

---

## Acknowledgments

This work was partially performed under the auspices of the U.S. Department of Energy by Lawrence Livermore National Laboratory under contract DE-AC52-07NA27344. This work was funded by the Defense Threat Reduction Agency (DTRA), HDTRA1242044 (HK) and HDTRA1036045 (JA). The project was also supported by Deutsche Forschungsgemeinschaft (DFG) under Germany's Excellence Strategy - EXC 2075 - 390740016, the DARPA ANSR program under award FA8750-23-2-0004, the DARPA CODORD program under award HR00112590089. The authors thank the International Max Planck Research School for Intelligent Systems (IMPRS-IS) for supporting Duy M. H. Nguyen. Duy M. H. Nguyen, Trung Q. Nguyen, Mai Thanh Nhat Truong, and Daniel Sonntag are also supported by the No-IDLE project (BMBF, 01IW23002), the MASTER project (EU, 101093079), and the Endowed Chair of Artificial Intelligence, Oldenburg University.

---

## License

This project is licensed under the [MIT License](LICENSE).

For academic use. For commercial inquiries, please contact [Ho_Minh_Duy.Nguyen@dfki.de](mailto:Ho_Minh_Duy.Nguyen@dfki.de), [Trung.Nguyen@dfki.de](mailto:Trung.Nguyen@dfki.de).
