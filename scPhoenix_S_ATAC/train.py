import torch
import torch.nn as nn
import torch.nn.functional as F
from logger import create_logger
import logging
from model_utils import EarlyStopping
from torch.utils.data import DataLoader
from tqdm import tqdm
import itertools
import os
import numpy as np
import warnings
warnings.filterwarnings("ignore")


def train_integr(
        RNA_input_dim,
        ATAC_input_dim,
        model,
        train_dataset,
        validation_dataset,
        patience: int = 50,
        batch_size_cl: int = 128,
        lr_aux_a: float = 1e-4,
        lr_aux_r: float = 1e-4,
        lr_trans: float = 1e-4,
        output_path: str = None,
        aux_epoch: int = 150,
        trans_epoch: int = 200,
        warmup: int = 30
):

    my_logger = create_logger(name='Train_integr', ch=True, fh=False, levelname=logging.INFO, overwrite=False)
    if output_path is None:
        output_path = '.'
    output_dir = output_path + f'/model_{lr_trans}/'

    if not os.path.exists(output_dir):
        os.mkdir(output_dir)

    cell_count = len(train_dataset)

    if cell_count % batch_size_cl == 1:
        train_dataloader_cl = DataLoader(train_dataset, batch_size=batch_size_cl, shuffle=True, num_workers=4, drop_last=True)
    else:
        train_dataloader_cl = DataLoader(train_dataset, batch_size=batch_size_cl, shuffle=True, num_workers=4)
    validation_dataloader_cl = DataLoader(validation_dataset, batch_size=batch_size_cl, shuffle=False, num_workers=4)

    model_parameters_aux_a = itertools.chain(
        model.ATAC_encoder_aux.parameters(),
        model.ATAC_decoder_aux.parameters()
    )
    model_parameters_aux_r = itertools.chain(
        model.RNA_encoder_aux.parameters(),
        model.RNA_decoder_aux.parameters()
    )
    model_parameters_trans = itertools.chain(
        model.encoder_core_intg.parameters(),
        model.decoder_core_intg.parameters(),
        model.cell_loss_a.parameters(),
        model.cluster_loss_a.parameters(),
        model.cell_loss_r.parameters(),
        model.cluster_loss_r.parameters(),
        model.trans_R2A.parameters(),
        model.trans_A2R.parameters()
    )
    max_norm = 1
    optimizer_aux_a = torch.optim.Adam(model_parameters_aux_a, lr=lr_aux_a)
    optimizer_aux_r = torch.optim.Adam(model_parameters_aux_r, lr=lr_aux_r)
    optimizer_trans = torch.optim.Adam(model_parameters_trans, lr=lr_trans)

    """ eraly stop for model """
    early_stopping_aux_a = EarlyStopping(patience=patience, verbose=False, save_type='atac')
    early_stopping_aux_r = EarlyStopping(patience=patience, verbose=False, save_type='rna')
    early_stopping_trans = EarlyStopping(patience=patience, verbose=False, save_type='translator')

    """ train ofr ATAC aux """
    my_logger.info('ATAC aux training ...')
    recon_a, recon_val_a = [], []
    with tqdm(total=aux_epoch, ncols=100) as pbar:
        pbar.set_description('Recon aux training')
        for epoch in range(aux_epoch):
            recon_a_, recon_val_a_ = [], []
            model.set_train_aux_a()
            for idx, batch_samples in enumerate(train_dataloader_cl):

                if torch.cuda.is_available():
                    batch_samples = batch_samples.cuda()

                _, ATAC_input = torch.split(batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1)

                _, x = model.forward_a_aux(ATAC_input)
                loss = F.binary_cross_entropy(x, ATAC_input)
                optimizer_aux_a.zero_grad()
                loss.backward()
                optimizer_aux_a.step()
                recon_a_.append(loss.item())

            model.set_eval()
            for idx, batch_samples in enumerate(validation_dataloader_cl):
                if torch.cuda.is_available():
                    batch_samples = batch_samples.cuda()
                _, ATAC_input = torch.split(batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1)

                _, x = model.forward_a_aux(ATAC_input)

                loss = F.binary_cross_entropy(x, ATAC_input)

                recon_val_a_.append(loss.item())

            recon_a.append(np.mean(recon_a_))
            recon_val_a.append(np.mean(recon_val_a_))

            if epoch >= warmup:
                early_stopping_aux_a(recon_val_a[-1], model, output_path)

            pbar.update(1)
            pbar.set_postfix(
                train='{:.4f}'.format(recon_a[-1]),
                val='{:.4f}'.format(recon_val_a[-1]))

            if early_stopping_aux_a.early_stop:
                my_logger.info('ATAC aux training early stop, validation loss does not improve in ' + str(
                    patience) + ' epoches!')
                break

    """ train ofr RNA aux """
    my_logger.info('RNA aux training ...')
    recon_r, recon_val_r = [], []
    with tqdm(total=aux_epoch, ncols=100) as pbar:
        pbar.set_description('Recon aux training')
        for epoch in range(aux_epoch):
            recon_r_, recon_val_r_ = [], []
            model.set_train_aux_r()
            for idx, batch_samples in enumerate(train_dataloader_cl):

                if torch.cuda.is_available():
                    batch_samples = batch_samples.cuda()

                RNA_input, _ = torch.split(batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1)

                _, x = model.forward_r_aux(RNA_input)
                loss = F.mse_loss(RNA_input, x)
                optimizer_aux_r.zero_grad()
                loss.backward()
                optimizer_aux_r.step()
                recon_r_.append(loss.item())

            model.set_eval()
            for idx, batch_samples in enumerate(validation_dataloader_cl):
                if torch.cuda.is_available():
                    batch_samples = batch_samples.cuda()
                RNA_input, _ = torch.split(batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1)

                _, x = model.forward_r_aux(RNA_input)

                loss = F.mse_loss(RNA_input, x)

                recon_val_r_.append(loss.item())

            recon_r.append(np.mean(recon_r_))
            recon_val_r.append(np.mean(recon_val_r_))

            if epoch >= warmup:
                early_stopping_aux_r(recon_val_r[-1], model, output_path)

            pbar.update(1)
            pbar.set_postfix(
                train='{:.4f}'.format(recon_r[-1]),
                val='{:.4f}'.format(recon_val_r[-1]))

            if early_stopping_aux_r.early_stop:
                my_logger.info('RNA aux training early stop, validation loss does not improve in ' + str(
                    patience) + ' epoches!')
                break

    """ load model """
    my_logger.info('load pretrained model from path: ' + str(output_path) + '/model/')
    model.ATAC_encoder_aux.load_state_dict(torch.load(output_dir + 'ATAC_encoder_aux.pt'))
    model.ATAC_decoder_aux.load_state_dict(torch.load(output_dir + 'ATAC_decoder_aux.pt'))
    model.RNA_encoder_aux.load_state_dict(torch.load(output_dir + 'RNA_encoder_aux.pt'))
    model.RNA_decoder_aux.load_state_dict(torch.load(output_dir + 'RNA_decoder_aux.pt'))

    """ frozen layers """
    for param in model.ATAC_encoder_aux.parameters():
        param.requires_grad = False
    for param in model.ATAC_decoder_aux.parameters():
        param.requires_grad = False
    for param in model.RNA_encoder_aux.parameters():
        param.requires_grad = False
    for param in model.RNA_decoder_aux.parameters():
        param.requires_grad = False

    """ train for translator """
    my_logger.info('Translator training ...')
    cell_loss_trans, cell_loss_trans_val, cluster_loss_trans, cluster_loss_trans_val = [], [], [], []
    loss_trans, loss_val_trans = [], []
    recon_loss_trans, recon_loss_trans_val = [], []

    with tqdm(total=trans_epoch, ncols=100) as pbar:
        pbar.set_description('Translator training')
        for epoch in range(trans_epoch):
            cell_loss_trans_, cell_loss_trans_val_, cluster_loss_trans_, cluster_loss_trans_val_ = [], [], [], []
            loss_trans_, loss_val_trans_ = [], []
            recon_loss_trans_, recon_loss_trans_val_ = [], []
            model.set_train_translate()
            for idx, (batch_samples, croods) in enumerate(train_dataloader_cl):

                if torch.cuda.is_available():
                    batch_samples = batch_samples.cuda()
                    croods = croods.cuda()

                RNA_input, ATAC_input = torch.split(batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1)
                r2a, a2r, cell_loss, cluster_loss, recon_loss, _, _ = model.forward_trans(RNA_input, ATAC_input, croods, is_train=True)

                loss = cell_loss + 0.3 * cluster_loss + min(1.0, epoch / 50) * recon_loss
                optimizer_trans.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_parameters_trans, max_norm)
                optimizer_trans.step()
                cell_loss_trans_.append(cell_loss.item())
                cluster_loss_trans_.append(cluster_loss.item())
                recon_loss_trans_.append(recon_loss.item())
                loss_trans_.append(loss.item())

            model.set_eval()
            for idx, (batch_samples, croods) in enumerate(validation_dataloader_cl):

                if torch.cuda.is_available():
                    batch_samples = batch_samples.cuda()
                    croods = croods.cuda()

                RNA_input, ATAC_input = torch.split(batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1)

                r2a, a2r, cell_loss, cluster_loss, recon_loss, _, _ = model.forward_trans(RNA_input, ATAC_input, croods, is_train=True)

                loss = cell_loss + 0.3 * cluster_loss + min(1.0, epoch / 50) * recon_loss

                cell_loss_trans_val_.append(cell_loss.item())
                cluster_loss_trans_val_.append(cluster_loss.item())
                recon_loss_trans_val_.append(recon_loss.item())
                loss_val_trans_.append(loss.item())

            cell_loss_trans.append(np.mean(cell_loss_trans_))
            cell_loss_trans_val.append(np.mean(cell_loss_trans_val_))
            cluster_loss_trans.append(np.mean(cluster_loss_trans_))
            cluster_loss_trans_val.append(np.mean(cluster_loss_trans_val_))
            recon_loss_trans.append(np.mean(recon_loss_trans_))
            recon_loss_trans_val.append(np.mean(recon_loss_trans_val_))
            loss_trans.append(np.mean(loss_trans_))
            loss_val_trans.append(np.mean(loss_val_trans_))

            if epoch >= warmup:
                early_stopping_trans(loss_val_trans[-1], model, output_dir)

            pbar.update(1)
            pbar.set_postfix(
                train='{:.4f}'.format(loss_trans[-1]),
                val='{:.4f}'.format(loss_val_trans[-1]))

            if early_stopping_trans.early_stop:
                my_logger.info('Translator training early stop, validation loss does not improve in ' + str(
                    patience) + ' epoches!')
                break

    return cell_loss_trans, cell_loss_trans_val, cluster_loss_trans, cluster_loss_trans_val, \
        recon_loss_trans, recon_loss_trans_val

