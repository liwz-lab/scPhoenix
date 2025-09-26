import scanpy as sc
from split_datasets import split_dataset_by_cell, split_dataset_by_cell_trainset
from model_utils import setup_seed
import pandas as pd
import scvi
import anndata as ad
import scipy.sparse as sp
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

if __name__ == '__main__':
    setup_seed(2024)
    rna_file = 'snare_rna.h5ad'
    atac_file = 'snare_atac.h5ad'
    RNA_data_org = sc.read_h5ad(rna_file)
    ATAC_data_org = sc.read_h5ad(atac_file)
    train_id, validation_id, test_id = split_dataset_by_cell(RNA_data_org, ATAC_data_org)
    pair_id, rna_only_id, atac_only_id = split_dataset_by_cell_trainset(RNA_data_org[train_id].copy())

    RNA_data = sc.read_h5ad('unpair_rna_embedding.h5ad')
    ATAC_data = sc.read_h5ad('unpair_atac_embedding.h5ad')

    # updata index
    r_index = [f'rna_{i}' for i in range(256)]
    a_index = [f'atac_{i}' for i in range(256)]
    RNA_data.var.index = r_index
    ATAC_data.var.index = a_index
    adata = ad.AnnData(sp.hstack((RNA_data.X, ATAC_data.X)))
    adata.X = adata.X.tocsr()
    adata.obs = RNA_data.obs

    m = len(RNA_data.var.index)
    n = len(ATAC_data.var.index)
    adata.var.index = pd.Series(
        [RNA_data.var.index[i] if i < m else ATAC_data.var.index[i - m] for i in range(m + n)],
        dtype='object')
    adata.var['modality'] = pd.Series(['Gene Expression' if i < m else 'Peaks' for i in range(m + n)],
                                      dtype='object').values

    adata.var_names_make_unique()

    adata_rna = adata[rna_only_id, adata.var.modality == "Gene Expression"].copy()
    adata_paired = adata[pair_id].copy()
    adata_atac = adata[atac_only_id, adata.var.modality == "Peaks"].copy()

    adata_mvi = scvi.data.organize_multiome_anndatas(adata_paired, adata_rna, adata_atac)

    adata_mvi = adata_mvi[:, adata_mvi.var["modality"].argsort()].copy()

    scvi.model.MULTIVI.setup_anndata(adata_mvi, batch_key='modality')

    mvi = scvi.model.MULTIVI(
        adata_mvi,
        n_genes=(adata_mvi.var['modality'] == 'Gene Expression').sum(),
        n_regions=(adata_mvi.var['modality'] == 'Peaks').sum(),
        n_hidden=256,
        n_latent=16
    )

    mvi.train()
    adata_mvi.obsm["MultiVI_latent"] = mvi.get_latent_representation()
    latent_adata = ad.AnnData(
        X=adata_mvi.obsm["MultiVI_latent"],
        obs=adata_mvi.obs
    )
    sc.pp.neighbors(adata_mvi, use_rep='MultiVI_latent')
    sc.tl.umap(adata_mvi, min_dist=0.2)

    fig = sc.pl.umap(adata_mvi, color=["cell_type", "modality"], wspace=0.65, return_fig=True)
    with PdfPages('unpair_umap.pdf') as pdf:
        pdf.savefig(figure=fig, dpi=400, bbox_inches='tight')
        plt.close()
