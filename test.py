
import torch
import torch.nn as nn
import torch.nn.functional as F
from logger import create_logger
from model_utils import RNA_ATAC_dataset
from torch.utils.data import Dataset, DataLoader
import logging
from tqdm import tqdm
from model import Model
from model_utils import tensor2adata
import scanpy as sc
import warnings
import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
warnings.filterwarnings("ignore")


def test(
        RNA_data,
        ATAC_data,
        model,
        test_dataset,
        test_id: list,
        model_path: str = '.'
):
    """Test for model..."""
    my_logger = create_logger(name='Tester', ch=True, fh=False, levelname=logging.INFO, overwrite=False)

    """ load model """
    my_logger.info('load trained model from path: ' + model_path + '/model')
    model.ATAC_encoder_aux.load_state_dict(torch.load(model_path + '/model/ATAC_encoder_aux.pt'))
    model.ATAC_decoder_aux.load_state_dict(torch.load(model_path + '/model/ATAC_decoder_aux.pt'))
    model.RNA_encoder_aux.load_state_dict(torch.load(model_path + '/model/RNA_encoder_aux.pt'))
    model.RNA_decoder_aux.load_state_dict(torch.load(model_path + '/model/RNA_decoder_aux.pt'))
    model.encoder_core_intg.load_state_dict(torch.load(model_path + '/model/encoder_core_intg.pt'))
    model.decoder_core_intg.load_state_dict(torch.load(model_path + '/model/decoder_core_intg.pt'))
    model.trans_R2A.load_state_dict(torch.load(model_path + '/model/trans_R2A.pt'))
    model.trans_A2R.load_state_dict(torch.load(model_path + '/model/trans_A2R.pt'))
    """ load data """
    RNA_input_dim = RNA_data.shape[1]
    ATAC_input_dim = ATAC_data.shape[1]
    test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)

    model.set_eval()
    my_logger.info('get predicting ...')
    """ record the predicted data """
    R2A_embedding, A2R_embedding = [], []
    R2A_recon, A2R_recon = [], []
    with torch.no_grad():
        with tqdm(total=len(test_dataloader), ncols=100) as pbar:
            pbar.set_description('Predicting...')
            for idx, batch_samples in enumerate(test_dataloader):

                if torch.cuda.is_available():
                    batch_samples = batch_samples.cuda().to(torch.float32)
                RNA_input, ATAC_input = torch.split(batch_samples, [RNA_input_dim, ATAC_input_dim], dim=1)

                r2a, a2r, _, _, _, r2a_recon, a2r_recon = model.forward_trans(RNA_input, ATAC_input, is_train=False)

                R2A_embedding.append(r2a.cpu())
                A2R_embedding.append(a2r.cpu())
                R2A_recon.append(r2a_recon.cpu())
                A2R_recon.append(a2r_recon.cpu())
                pbar.update(1)

    R2A_embedding = tensor2adata(R2A_embedding)
    A2R_embedding = tensor2adata(A2R_embedding)
    R2A_recon = tensor2adata(R2A_recon)
    A2R_recon = tensor2adata(A2R_recon)

    R2A_embedding.obs = RNA_data.obs.iloc[test_id, :]
    R2A_recon.obs = RNA_data.obs.iloc[test_id, :]
    A2R_embedding.obs = ATAC_data.obs.iloc[test_id, :]
    A2R_recon.obs = ATAC_data.obs.iloc[test_id, :]

    my_logger.info('calculate neighbors graph for following test ...')
    # sc.pp.pca(A2R_predict)
    sc.pp.neighbors(R2A_embedding, use_rep='X')
    sc.pp.neighbors(A2R_embedding, use_rep='X')
    sc.pp.pca(R2A_recon)
    sc.pp.pca(A2R_recon)
    sc.pp.neighbors(R2A_recon)
    sc.pp.neighbors(A2R_recon)

    combined = ad.concat([R2A_embedding, A2R_embedding])
    sc.pp.neighbors(combined, use_rep="X", metric="cosine")
    sc.tl.umap(combined)
    fig = sc.pl.umap(combined, color=["cell_type", "domain"], wspace=0.65, return_fig=True)
    # plt.show()
    with PdfPages(model_path + f'/test_umap.pdf') as pdf:
        pdf.savefig(figure=fig, dpi=400, bbox_inches='tight')
        plt.close()

    return R2A_embedding, A2R_embedding, R2A_recon, A2R_recon
