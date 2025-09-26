# scPhoenix: Aux–Core Feature Disentanglement and Contrastive Embedding Learning for Translation of Sparse and Spatially Heterogeneous Cellular Multi-omics

## Installation

It's prefered to create a new environment for scButterfly

```
conda create -n scPhoenix python==3.9
conda activate scPhoenix
```

scPhoenix could be installed using

```
pip install -r requirements.txt
```

## Quick Start

You can directly modify the default config in `main.py` and run the program.

```
python main.py
```

## Framework structure

To enhance extensibility, we modularized the framework, allowing users to customize it according to their needs.

```
.
├── main.py                  # Main workflow and default hyperparameters
├── model.py                 # Model construction
├── train.py                 # Training workflow
├── test.py                  # Testing workflow
└── ...
```

## scPhoenix-C

We train the Aux and Core layer networks sequentially, with the intermediate micro-network implemented using the MultiVI package. Please refer to `scPhoenix_c.py` for the specific code.

## scPhoenix-S

For the translation between spatial proteomics and transcriptomics, please refer to the `scPhoenix_S_ADT/` directory. 

For the translation between spatial ATAC and transcriptomics, please refer to the `scPhoenix_S_ATAC/` directory.

```
python main.py
python test_ST.py
```
## Demo data

Demo data could be found in [Google drive](https://drive.google.com/drive/folders/1Sj0yofpzoo1nBz1JgQ-e78OP1Y2LaUTL?usp=sharing).


