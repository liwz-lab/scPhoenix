import scanpy as sc
from logger import create_logger
import logging
from split_datasets import split_dataset_by_cell
from data_processing import RNA_data_preprocessing, ATAC_data_preprocessing
from augmentation import augmentation
import numpy as np
from calculate_cluster import calculate_cluster_index
from model_utils import record_loss_log, build_dataset, setup_seed
from train import train_integr
from test import test
from model import Model
import os, shutil
import traceback
import torch
import pandas as pd
from data_processing import set_features_to_zero
from itertools import product

def main(
        my_logger,
        train_dataset,
        validation_dataset,
        test_dataset,
        test_id,
        RNA_data_p,
        ATAC_data_p,
        dropout_rate_core,
        cluster_num,
        cell_output_dim,
        A_first_dropout_max,
        R_first_dropout_max,
        lr_aux_a,
        lr_aux_r,
        lr_trans
):

    """ default config """
    patience_integr = 50
    aux_epoch = 150  # The total training duration can be shortened by reducing the number of training epochs.
    trans_epoch = 300  # The total training duration can be shortened by reducing the number of training epochs.
    integr_warmup = 30
    A_encoder_aux_dim_list = [ATAC_data_p.shape[1], 1024, 1024]
    R_encoder_aux_dim_list = [3000, 1024, 1024]
    core_encoder_dim_list = [1024, 512, 256]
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
            lr_aux_a=lr_aux_a,
            lr_aux_r=lr_aux_r,
            lr_trans=lr_trans,
            aux_epoch=aux_epoch,
            trans_epoch=trans_epoch,
            warmup=integr_warmup,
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
        prefix_name=f'cluster_num-{str(cluster_num)}_dropout_rate_core-{dropout_rate_core:.1f}_cell_output_dim-{cell_output_dim}_A_first_dropout_max-{A_first_dropout_max:.1f}_R_first_dropout_max-{R_first_dropout_max:.1f}_lr_aux_a-{lr_aux_a}_lr_aux_r-{lr_aux_r}_lr_trans-{lr_trans}'
    )

    R2A_embedding, A2R_embedding, R2A_recon, A2R_recon = test(
        RNA_data=RNA_data_p,
        ATAC_data=ATAC_data_p,
        model=model,
        test_dataset=test_dataset,
        test_id=test_id
    )

    my_logger.info(f'Contrastive embedding : ')
    ARI_r_emb, AMI_r_emb, NMI_r_emb, HOM_r_emb = calculate_cluster_index(R2A_embedding)
    my_logger.info(f'RNA to ATAC embedding:\tARI:{ARI_r_emb:.3f}\tAMI:{AMI_r_emb:.3f}\tNMI:{NMI_r_emb:.3f}\tHOM:{HOM_r_emb:.3f}')
    ARI_a_emb, AMI_a_emb, NMI_a_emb, HOM_a_emb = calculate_cluster_index(A2R_embedding)
    my_logger.info(f'ATAC to RNA embedding:\tARI:{ARI_a_emb:.3f}\tAMI:{AMI_a_emb:.3f}\tNMI:{NMI_a_emb:.3f}\tHOM:{HOM_a_emb:.3f}')
    ARI_r_rec, AMI_r_rec, NMI_r_rec, HOM_r_rec = calculate_cluster_index(R2A_recon)
    my_logger.info(
        f'RNA to ATAC recon:\tARI:{ARI_r_rec:.3f}\tAMI:{AMI_r_rec:.3f}\tNMI:{NMI_r_rec:.3f}\tHOM:{HOM_r_rec:.3f}')
    ARI_a_rec, AMI_a_rec, NMI_a_rec, HOM_a_rec = calculate_cluster_index(A2R_recon)
    my_logger.info(
        f'ATAC to RNA recon:\tARI:{ARI_a_rec:.3f}\tAMI:{AMI_a_rec:.3f}\tNMI:{NMI_a_rec:.3f}\tHOM:{HOM_a_rec:.3f}')


if __name__ == '__main__':
    torch.autograd.set_detect_anomaly(True)
    setup_seed(2024)

    my_logger = create_logger(name='Attention', ch=True, fh=False, levelname=logging.INFO, overwrite=False)
    rna_file = 'RNA.h5ad'
    atac_file = 'ATAC.h5ad'
    RNA_data = sc.read_h5ad(rna_file)
    ATAC_data = sc.read_h5ad(atac_file)
    my_logger.info('successfully load in data with\n\nRNA data:\n' + str(RNA_data) + '\n\nATAC data:\n' + str(ATAC_data))
    train_id, validation_id, test_id = split_dataset_by_cell(RNA_data, ATAC_data)
    train_id_r, train_id_a = augmentation(
        my_logger=my_logger,
        RNA_data=RNA_data,
        ATAC_data=ATAC_data,
        train_id_r=train_id.copy(),
        train_id_a=train_id.copy(),
        validation_id_r=validation_id.copy(),
        test_id_r=test_id.copy(),
        aug_type='',
        MultiVI_path=''
    )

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
    ATAC_data_p = ATAC_data_preprocessing(
        ATAC_data,
        binary_data=True,
        filter_features=True,
        fpeaks=0.005,
        tfidf=True,
        normalize=True,
        save_data=False,
        file_path='',
        logging_path=''
    )[0]

    """ dropout features """
    if False:
        my_logger.info('dropout features')
        set_features_to_zero(RNA_data_p, p=0.6)  # p is the dropout rate

    my_logger.info('build dataset')
    train_dataset, validation_dataset, test_dataset = build_dataset(
        RNA_data=RNA_data_p,
        ATAC_data=ATAC_data_p,
        train_id_r=train_id_r,
        train_id_a=train_id_a,
        validation_id=validation_id,
        test_id=test_id
    )

    """ model config """
    dropout_rate_core = 0.1
    cluster_num = 20  # A rough prediction of the number of cell types is required, with the default setting being 20.
    cell_output_dim = 128
    A_first_dropout_max = 0.5
    R_first_dropout_max = 0.5
    lr_trans = 1e-4
    lr_aux_a = 1e-4
    lr_aux_r = 1e-4

    main(
        RNA_data_p=RNA_data_p,
        ATAC_data_p=ATAC_data_p,
        test_id=test_id,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        test_dataset=test_dataset,
        my_logger=my_logger,
        dropout_rate_core=dropout_rate_core,
        cluster_num=cluster_num,
        cell_output_dim=cell_output_dim,
        A_first_dropout_max=A_first_dropout_max,
        R_first_dropout_max=R_first_dropout_max,
        lr_aux_a=lr_aux_a,
        lr_aux_r=lr_aux_r,
        lr_trans=lr_trans
    )









