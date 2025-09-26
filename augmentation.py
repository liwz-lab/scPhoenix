import random
import anndata as ad
import scanpy as sc
from model_utils import idx2adata_multiVI
import gc


def augmentation(
        my_logger,
        RNA_data,
        ATAC_data,
        train_id_r,
        train_id_a,
        validation_id_r,
        test_id_r,
        aug_type='',
        MultiVI_path=''
):

    if aug_type == 'cell_type_augmentation' and 'cell_type' in RNA_data.obs.keys():
        my_logger.info('using data augmentation with cell type labels.')
        copy_count = 3
        ATAC_data.obs.index = [str(i) for i in range(len(ATAC_data.obs.index))]
        cell_type = ATAC_data.obs.cell_type.iloc[train_id_a]
        for i in range(len(cell_type.cat.categories)):
            cell_type_name = cell_type.cat.categories[i]
            idx_temp = list(cell_type[cell_type == cell_type_name].index.astype(int))
            for j in range(copy_count - 1):
                random.shuffle(idx_temp)
                train_id_r.extend(idx_temp)
                random.shuffle(idx_temp)
                train_id_a.extend(idx_temp)
    if aug_type == 'type_cluster_augmentation' and 'cell_type' in RNA_data.obs.keys():
        my_logger.info('using data augmentation with cluster labels for each cell type.')
        from scvi_colab import install
        import pandas as pd
        install()
        import scvi
        import sys
        import scipy.sparse as sp

        copy_count = 3
        ATAC_data.obs.index = [str(i) for i in range(len(ATAC_data.obs.index))]
        cell_type = ATAC_data.obs.cell_type.iloc[train_id_a]
        for i in range(len(cell_type.cat.categories)):
            cell_type_name = cell_type.cat.categories[i]
            idx_temp = list(cell_type[cell_type == cell_type_name].index.astype(int))
            RNA_temp = RNA_data[idx_temp]
            ATAC_temp = ATAC_data[idx_temp]

            try:
                adata = ad.AnnData(sp.hstack((RNA_temp.X, ATAC_temp.X)))
                adata.X = adata.X.tocsr()
                adata.obs = RNA_temp.obs

                m = len(RNA_data.var.index)
                n = len(ATAC_data.var.index)
                adata.var.index = pd.Series(
                    [RNA_temp.var.index[i] if i < m else ATAC_temp.var.index[i - m] for i in range(m + n)],
                    dtype='object')
                adata.var['modality'] = pd.Series(['Gene Expression' if i < m else 'Peaks' for i in range(m + n)],
                                                  dtype='object').values

                adata.var_names_make_unique()

                adata_mvi = scvi.data.organize_multiome_anndatas(adata)

                adata_mvi = adata_mvi[:, adata_mvi.var["modality"].argsort()].copy()

                sc.pp.filter_genes(adata_mvi, min_cells=int(adata_mvi.shape[0] * 0.01))

                scvi.model.MULTIVI.setup_anndata(adata_mvi, batch_key='modality')

                mvi = scvi.model.MULTIVI(
                    adata_mvi,
                    n_genes=(adata_mvi.var['modality'] == 'Gene Expression').sum(),
                    n_regions=(adata_mvi.var['modality'] == 'Peaks').sum()
                )

                mvi.train()

                adata_mvi.obsm["MultiVI_latent"] = mvi.get_latent_representation()
                leiden_adata = ad.AnnData(adata_mvi.obsm["MultiVI_latent"])
                sc.pp.neighbors(leiden_adata)
                sc.tl.leiden(leiden_adata)

                refined_cluster = leiden_adata.obs.leiden
                for j in range(len(refined_cluster.cat.categories)):
                    refined_cluster_name = refined_cluster.cat.categories[j]
                    refined_cluster_idx_temp = list(
                        refined_cluster[refined_cluster == refined_cluster_name].index.astype(int))
                    for k in range(copy_count - 1):
                        random.shuffle(refined_cluster_idx_temp)
                        for each in refined_cluster_idx_temp:
                            train_id_r.append(idx_temp[each])
                        random.shuffle(refined_cluster_idx_temp)
                        for each in refined_cluster_idx_temp:
                            train_id_a.append(idx_temp[each])
            except:
                for j in range(copy_count - 1):
                    random.shuffle(idx_temp)
                    train_id_r.extend(idx_temp)
                    random.shuffle(idx_temp)
                    train_id_a.extend(idx_temp)
    if (
            aug_type == 'cell_type_augmentation' or aug_type == 'type_cluster_augmentation') and not 'cell_type' in RNA_data.obs.keys():
        my_logger.warning('not find "cell_type" in data.obs, trying to use MultiVI augmentation ...')
        aug_type = 'MultiVI_augmentation'
    if aug_type == 'MultiVI_augmentation':
        my_logger.info('using data augmentation with MultiVI cluster labels.')
        from scvi_colab import install
        import pandas as pd
        install()
        import scvi
        import sys
        import scipy.sparse as sp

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

        adata_mvi = scvi.data.organize_multiome_anndatas(adata)

        adata_mvi = adata_mvi[:, adata_mvi.var["modality"].argsort()].copy()

        sc.pp.filter_genes(adata_mvi, min_cells=int(adata_mvi.shape[0] * 0.01))

        train_id, validation_id, test_id = train_id_r, validation_id_r, test_id_r

        train_adata = idx2adata_multiVI(adata_mvi, train_id, validation_id, test_id)[0]

        if not MultiVI_path:
            my_logger.info('no trained model find, train MultiVI model first ...')

            scvi.model.MULTIVI.setup_anndata(train_adata, batch_key='modality')

            mvi = scvi.model.MULTIVI(
                train_adata,
                n_genes=(adata_mvi.var['modality'] == 'Gene Expression').sum(),
                n_regions=(adata_mvi.var['modality'] == 'Peaks').sum(),
            )

            mvi.train()
        else:
            my_logger.info('load trained MultiVI model from ' + MultiVI_path)
            mvi = scvi.model.MULTIVI.load(MultiVI_path, adata=train_adata)

        train_adata.obsm["MultiVI_latent"] = mvi.get_latent_representation()
        leiden_adata = ad.AnnData(train_adata.obsm["MultiVI_latent"])
        sc.pp.neighbors(leiden_adata)
        sc.tl.leiden(leiden_adata, resolution=3)

        del train_adata, adata_mvi
        gc.collect()

        copy_count = 3
        cell_type = leiden_adata.obs.leiden
        for i in range(len(cell_type.cat.categories)):
            cell_type_name = cell_type.cat.categories[i]
            idx_temp = list(cell_type[cell_type == cell_type_name].index.astype(int))
            for j in range(copy_count - 1):
                random.shuffle(idx_temp)
                for each in idx_temp:
                    train_id_r.append(train_id[each])
                random.shuffle(idx_temp)
                for each in idx_temp:
                    train_id_a.append(train_id[each])

    return train_id_r, train_id_a
