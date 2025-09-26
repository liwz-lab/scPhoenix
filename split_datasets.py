import scanpy as sc
import anndata as ad
import pandas as pd
import torch
import numpy as np
import random

def split_dataset_by_cell_trainset(
        RNA_data
):
    """Divide the training set equally by cell type and output into 3 equal parts, which will serve as the pair,
    rna only, and atac only datasets for multiVI respectively."""
    cell_type_list = list(RNA_data.obs.cell_type.cat.categories)
    pair_id, rna_only_id, atac_only_id = [],[],[]

    for cell_type in cell_type_list:
        # temp = [i for i in range(len(RNA_data.obs_names)) if RNA_data.obs.cell_type[i] == cell_type]
        temp = np.where(RNA_data.obs.cell_type == cell_type)[0]
        np.random.shuffle(temp)
        rna_only_count = int(0.3 * len(temp))
        atac_only_count = int(0.3 * len(temp))
        rna_only_id.extend(temp[: rna_only_count])
        atac_only_id.extend(temp[rna_only_count: rna_only_count + atac_only_count])
        pair_id.extend(temp[rna_only_count + atac_only_count:])

    if len(pair_id)+len(rna_only_id)+len(atac_only_id) == len(RNA_data.obs_names):
        print('Success')
    return pair_id, rna_only_id, atac_only_id

def split_dataset_by_cell(
        RNA_data,
        ATAC_data
):

    cell_type_list = list(RNA_data.obs.cell_type.cat.categories)
    train_id, validation_id, test_id = [],[],[]

    for cell_type in cell_type_list:
        # temp = [i for i in range(len(RNA_data.obs_names)) if RNA_data.obs.cell_type[i] == cell_type]
        temp = np.where(RNA_data.obs.cell_type == cell_type)[0]
        np.random.shuffle(temp)
        test_count = int(0.2 * len(temp))
        validation_count = int(0.16 * len(temp))
        test_id.extend(temp[: test_count])
        validation_id.extend(temp[test_count: test_count + validation_count])
        train_id.extend(temp[test_count + validation_count:])

    if len(train_id)+len(validation_id)+len(test_id) == len(RNA_data.obs_names):
        print('Success')
    return train_id, validation_id, test_id


def setup_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)


def idx2adata_multiVI(
        adata,
        train_id,
        validation_id,
        test_id
):
    train_adata = ad.AnnData(adata.X[train_id, :])
    test_adata = ad.AnnData(adata.X[test_id, :])

    train_adata.var = adata.var
    test_adata.var = adata.var

    train_adata.obs = adata.obs.iloc[train_id, :].copy()
    test_adata.obs = adata.obs.iloc[test_id, :].copy()

    train_adata.obs.reset_index(drop=True, inplace=True)
    test_adata.obs.reset_index(drop=True, inplace=True)

    return train_adata, test_adata


