import os
import matplotlib.pyplot as plt
import torch
import pandas as pd
import scanpy as sc
from clustering import clustering
import matplotlib.gridspec as gridspec
import numpy as np


if __name__ == '__main__':
    np.random.seed(2024)
    file_fold = './'  # please replace 'file_fold' with the download path

    adata_omics1 = sc.read_h5ad(file_fold + 'adata_RNA.h5ad')
    anno_df = pd.read_csv(file_fold + "annotation.csv", index_col="Barcode")
    lr = 3e-4
    R2A_embedding = sc.read_h5ad(f'{lr}_R2A_embedding.h5ad')
    A2R_embedding = sc.read_h5ad(f'{lr}_A2R_embedding.h5ad')

    adata = adata_omics1.copy()
    adata.obs["cell_type"] = anno_df["manual-anno"]
    total_id = [i for i in range(adata.shape[0])]
    np.random.shuffle(total_id)
    adata.obsm['scPhoenix'] = np.zeros_like(R2A_embedding.X.toarray())
    adata.obsm['scPhoenix'][total_id] = R2A_embedding.X.toarray()

    tool = 'mclust'  # mclust, leiden, and louvain
    clustering(adata, key='scPhoenix', add_key='scPhoenix', n_clusters=5, method=tool, use_pca=True)
    # visualization
    fig, ax_list = plt.subplots(1, 3, figsize=(12, 3))
    sc.pp.neighbors(adata, use_rep='scPhoenix', n_neighbors=10)
    sc.tl.umap(adata)
    sc.pl.umap(adata, color='scPhoenix', ax=ax_list[1], title='Embedding cluster', s=20, show=False)
    sc.pl.umap(adata, color='cell_type', ax=ax_list[2], title='Cell type', s=20, show=False)
    sc.pl.embedding(adata, basis='spatial', color='scPhoenix', ax=ax_list[0], title='Spatial cluster', s=23, show=False)

    plt.tight_layout(w_pad=0.3)

    plt.savefig(f"scPhoenix_plot.png", bbox_inches="tight", dpi=500)  # support PNG/PDF/SVG formats
    # plt.show()

