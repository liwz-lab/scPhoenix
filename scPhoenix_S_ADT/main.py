import scanpy as sc
from logger import create_logger
import logging
from data_processing import RNA_data_preprocessing, CLR_transform
import numpy as np
from model_utils import record_loss_log, build_dataset_SP, setup_seed, RNA_ATAC_dataset
from train import train_integr
from test import test
from model import Model
import os, shutil
import traceback
import torch
import pandas as pd
from spatial_encoding import cosine_encoding_new

def main(
        my_logger,
        train_dataset,
        validation_dataset,
        RNA_data_p,
        ATAC_data_p,
        dropout_rate_core,
        cluster_num,
        cell_output_dim,
        A_first_dropout_max,
        R_first_dropout_max,
        lr_cl_a,
        lr_cl_r,
        lr_trans,
        test_dataset,
        test_id
):

    """ default config """
    patience_integr = 50
    cl_epoch = 150
    trans_epoch = 300
    integr_warmup = 30
    A_encoder_aux_dim_list = [ATAC_data_p.shape[1], 256, 256]
    R_encoder_aux_dim_list = [3000, 1024, 1024]
    core_encoder_dim_list = [1024+8, 512, 256]
    translator_dim_list = [256,256,256]
    dropout_rate_aux = 0.1
    temperature_cell = 0.3
    temperature_cluster = 0.5
    batch_size_cl = 128

    my_logger.info('construct model')
    model = Model(
        A_encoder_aux_dim_list=A_encoder_aux_dim_list,
        R_encoder_aux_dim_list=R_encoder_aux_dim_list,
        core_encoder_dim_list=core_encoder_dim_list,
        translator_dim_list=translator_dim_list,
        dropout_rate_aux=dropout_rate_aux,
        dropout_rate_core=dropout_rate_core,
        A_first_dropout_max=A_first_dropout_max,
        R_first_dropout_max=R_first_dropout_max,
        cluster_num=cluster_num,
        cell_output_dim=cell_output_dim,
        temperature_cell=temperature_cell,
        temperature_cluster=temperature_cluster
    )

    cell_loss_trans, cell_loss_trans_val, cluster_loss_trans, cluster_loss_trans_val, \
        recon_loss_trans, recon_loss_trans_val = \
        train_integr(
            RNA_input_dim=RNA_data_p.shape[1],
            ATAC_input_dim=ATAC_data_p.shape[1],
            model=model,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            patience=patience_integr,
            batch_size_cl=batch_size_cl,
            lr_aux_a=lr_cl_a,
            lr_aux_r=lr_cl_r,
            lr_trans=lr_trans,
            aux_epoch=cl_epoch,
            trans_epoch=trans_epoch,
            warmup=integr_warmup,
            output_path=f'./model_{lr_trans}/'
        )

    my_logger.info(' Record loss log... ')

    record_loss_log(
        cell_loss_trans=cell_loss_trans,
        cell_loss_trans_val=cell_loss_trans_val,
        cluster_loss_trans=cluster_loss_trans,
        cluster_loss_trans_val=cluster_loss_trans_val,
        recon_loss_trans=recon_loss_trans,
        recon_loss_trans_val=recon_loss_trans_val,
        path='.',
        prefix_name=f'lr_{lr_trans}'
    )

    R2A_embedding, A2R_embedding, R2A_recon, A2R_recon = test(
        RNA_data=RNA_data_p,
        ATAC_data=ATAC_data_p,
        model=model,
        test_dataset=test_dataset,
        test_id=test_id,
        model_path=f'./model_{lr_trans}/'
    )

    R2A_embedding.write(f'{lr_trans}_R2A_embedding.h5ad')
    A2R_embedding.write(f'{lr_trans}_A2R_embedding.h5ad')


if __name__ == '__main__':
    torch.autograd.set_detect_anomaly(True)

    """ set seed """
    setup_seed(2024)

    my_logger = create_logger(name='Attention', ch=True, fh=False, levelname=logging.INFO, overwrite=False)
    data_file = './'
    rna_file = data_file + 'adata_RNA.h5ad'
    atac_file = data_file + 'adata_ADT.h5ad'

    anno_df = pd.read_csv(data_file + "annotation.csv", index_col="Barcode")
    RNA_data = sc.read_h5ad(rna_file)
    ATAC_data = sc.read_h5ad(atac_file)
    RNA_data.obs["cell_type"] = anno_df["manual-anno"]
    ATAC_data.obs["cell_type"] = anno_df["manual-anno"]
    my_logger.info('successfully load in data with\n\nRNA data:\n' + str(RNA_data) + '\n\nATAC data:\n' + str(ATAC_data))
    # shuffle id
    total_id = [i for i in range(RNA_data.shape[0])]
    np.random.shuffle(total_id)
    train_num = int(len(total_id)*0.9)
    train_id = total_id[:train_num]
    validation_id = total_id[train_num:]

    # data preporcessing
    RNA_data_p = RNA_data_preprocessing(
        RNA_data,
        normalize_total=True,
        log1p=True,
        use_hvg=True,
        n_top_genes=3000,
        save_data=False,
        file_path='',
        logging_path=''
    )
    ATAC_data_p = CLR_transform(ATAC_data)[0]
    spatial_coords = RNA_data.obsm['spatial']
    coords_feat = cosine_encoding_new(spatial_coords, dim=8, temperature=0.7)  # Dimensions must be multiples of 8

    my_logger.info('build dataset')
    train_dataset, validation_dataset = build_dataset_SP(
        RNA_data=RNA_data_p,
        ATAC_data=ATAC_data_p,
        coords_feat=coords_feat,
        train_id_r=train_id.copy(),
        train_id_a=train_id.copy(),
        validation_id=validation_id
    )
    total_dataset = RNA_ATAC_dataset(RNA_data_p.X.toarray(), ATAC_data_p.X.toarray(), coords_feat, total_id.copy(), total_id.copy())

    """ model config """
    dropout_rate_core = 0.1
    cluster_num = 11
    cell_output_dim = 128
    A_first_dropout_max = 0.5
    R_first_dropout_max = 0.5
    lr_trans = 3e-4
    lr_cl_a = 1e-3
    lr_cl_r = 1e-3

    main(
        RNA_data_p=RNA_data_p,
        ATAC_data_p=ATAC_data_p,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        my_logger=my_logger,
        dropout_rate_core=dropout_rate_core,
        cluster_num=cluster_num,
        cell_output_dim=cell_output_dim,
        A_first_dropout_max=A_first_dropout_max,
        R_first_dropout_max=R_first_dropout_max,
        lr_cl_a=lr_cl_a,
        lr_cl_r=lr_cl_r,
        lr_trans=lr_trans,
        test_dataset=total_dataset,
        test_id=total_id
    )











