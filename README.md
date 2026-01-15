# STHAN: Spatio-Temporal Hypergraph Attention Networks for Brain Disease Analysis

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

[![PyTorch 1.10+](https://img.shields.io/badge/pytorch-1.10+-ee4c2c.svg)](https://pytorch.org/get-started/locally/)

## Overview

![1766212102608](image/README/1766212102608.png)

**STHAN** (Spatial-Temporal Hypergraph Attention Network) is a deep learning framework designed for the classification of functional Magnetic Resonance Imaging (fMRI) data. This project specifically tackles the classification task (e.g., NC vs SMC/iLL) by leveraging both temporal transformer encoders and spatial hypergraph attention mechanisms to capture complex brain connectivity patterns.

## Key Features

- **Temporal Transformer Encoder:** Processes brain region time series using multi-head attention to extract temporal features.
- **Dynamic Hypergraph Construction:**
  - **KNN-based Hypergraph:** Captures local similarities between brain regions.
  - **Louvain Community-based Hypergraph:** Captures higher-order community structures efficiently.
- **Spatial Transformer Encoder:** Aggregates information across the constructed hypergraphs to model long-range spatial dependencies.
- **Modular Design:** Clean separation between data preprocessing, model components, and evaluation logic.

---

## Project Structure

```text
.
├── data/
│   ├── dataset.py        # DataSet class for PyTorch DataLoader
│   └── preprocessing.py   # DFCN creation and DTW feature extraction
├── models/
│   ├── layers.py         # Base Transformer & Multi-head Attention layers
│   └── network.py        # Integrated MyNetwork (STHAN) architecture
├── utils/
│   ├── helpers.py        # Utility functions (seeds, device config, distance)
│   ├── hypergraph.py     # KNN and Louvain hypergraph construction logic
│   └── metrics.py        # Performance evaluation (AUC, F1, Accuracy, etc.)
└── main.py              # Main pipeline: Hyperparameter tuning & Cross-validation
```

---

## Getting Started

### Prerequisites

Clone the repository and install the required dependencies:

```bash
# Core dependencies
pip install torch numpy scipy scikit-learn networkx python-louvain fastdtw joblib dtaidistance
```

### Data Preparation

The model expects an `ADNI-fMRI.mat` file in the root directory. This file should contain:

- Functional Connectivity/Time-series data for brain regions.
- Corresponding diagnostic labels.

### Running the Model

To execute the training and evaluation pipeline with hyperparameter search:

```bash
python3 main.py
```

`main.py` will automatically:

1. Load and preprocess the fMRI data into time windows.
2. Compute Dynamic Time Warping (DTW) features.
3. Perform K-Fold cross-validation over different batch sizes and learning rates.
4. Save the detailed metrics to a log file.

---

## Evaluation & Results

The system evaluates the model using standard classification metrics:

- **Accuracy (ACC)**
- **Area Under Curve (AUC)**
- **F1-Score**

Detailed results for each fold and configuration are appended to `log-1.NC vs SMC.txt`.

---

## Acknowledgments

This implementation is part of research on advanced neural networks for neuroimaging analysis. If you find this code useful for your research, please consider citing our work.
# STHAN
