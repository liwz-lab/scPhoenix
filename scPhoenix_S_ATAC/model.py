import torch
import torch.nn as nn
from model_component import NetBlock, TwoLinearNeck, OneLinearNeck, CellHead, ClusterHead, NetBlock_mask_1, \
    NetBlock_mask_2, Core_integration_encoder, Core_integration_decoder
import random
import warnings
import torch.nn.functional as F
warnings.filterwarnings("ignore")

class Model():
    def __init__(self,
                 A_encoder_aux_dim_list: list,
                 R_encoder_aux_dim_list: list,
                 core_encoder_dim_list: list,
                 translator_dim_list: list,
                 dropout_rate_aux: float = 0.1,
                 dropout_rate_core: float = 0.1,
                 A_first_dropout_max: float = 0.5,
                 R_first_dropout_max: float = 0.5,
                 cluster_num: int = 20,
                 cell_output_dim: int = 128,
                 temperature_cell: float = 0.3,
                 temperature_cluster: float = 0.5
                 ):

        self.A_first_dropout_max = A_first_dropout_max
        self.R_first_dropout_max = R_first_dropout_max

        """ ATAC aux """
        self.ATAC_encoder_aux = NetBlock_mask_2(
            dim_list=A_encoder_aux_dim_list,
            act_list=[nn.LeakyReLU(), nn.LeakyReLU()],
            dropout_rate=dropout_rate_aux,
            noise_rate=0,
            is_encoder=True)

        self.ATAC_decoder_aux = NetBlock_mask_2(
            dim_list=A_encoder_aux_dim_list[::-1],
            act_list=[nn.LeakyReLU(), nn.Sigmoid()],
            dropout_rate=dropout_rate_aux,
            noise_rate=0,
            is_encoder=False)

        """ RNA aux """
        self.RNA_encoder_aux = NetBlock_mask_1(
            dim_list=R_encoder_aux_dim_list,
            act_list=[nn.LeakyReLU(), nn.LeakyReLU()],
            dropout_rate=dropout_rate_aux,
            noise_rate=0,
            is_encoder=True)

        self.RNA_decoder_aux = NetBlock_mask_1(
            dim_list=R_encoder_aux_dim_list[::-1],
            act_list=[nn.LeakyReLU(), nn.LeakyReLU()],
            dropout_rate=dropout_rate_aux,
            noise_rate=0,
            is_encoder=False)

        """ core """
        self.encoder_core_intg = Core_integration_encoder(
            dim_list=core_encoder_dim_list,
            act_list=[nn.LeakyReLU(), nn.LeakyReLU()],
            num_heads=8,
            dropout_rate=dropout_rate_core
        )
        self.decoder_core_intg = Core_integration_decoder(
            dim_list=core_encoder_dim_list[::-1],
            act_list=[nn.LeakyReLU(), nn.LeakyReLU()],
            num_heads=8,
            dropout_rate=dropout_rate_core
        )

        """ projector """
        self.cell_a = TwoLinearNeck(
            in_channels=core_encoder_dim_list[-1],
            hid_channels=core_encoder_dim_list[-1],
            out_channels=cell_output_dim
        )
        self.cell_r = TwoLinearNeck(
            in_channels=core_encoder_dim_list[-1],
            hid_channels=core_encoder_dim_list[-1],
            out_channels=cell_output_dim
        )
        self.cluster_a = OneLinearNeck(
            in_channels=core_encoder_dim_list[-1],
            out_channels=cluster_num
        )
        self.cluster_r = OneLinearNeck(
            in_channels=core_encoder_dim_list[-1],
            out_channels=cluster_num
        )
        self.cell_loss_a = CellHead(
            predictor=self.cell_a,
            temperature=temperature_cell
        )
        self.cluster_loss_a = ClusterHead(
            predictor=self.cluster_a,
            temperature=temperature_cluster
        )
        self.cell_loss_r = CellHead(
            predictor=self.cell_r,
            temperature=temperature_cell
        )
        self.cluster_loss_r = ClusterHead(
            predictor=self.cluster_r,
            temperature=temperature_cluster
        )

        """ translator """
        self.trans_R2A = NetBlock(
            dim_list=translator_dim_list,
            act_list=[nn.LeakyReLU(), nn.LeakyReLU()],
            dropout_rate=0,
            noise_rate=0
        )
        self.trans_A2R = NetBlock(
            dim_list=translator_dim_list,
            act_list=[nn.LeakyReLU(), nn.LeakyReLU()],
            dropout_rate=0,
            noise_rate=0
        )

        # use GPU for training if cuda is available
        if torch.cuda.is_available():
            self.ATAC_encoder_aux = self.ATAC_encoder_aux.cuda()
            self.ATAC_decoder_aux = self.ATAC_decoder_aux.cuda()
            self.RNA_encoder_aux = self.RNA_encoder_aux.cuda()
            self.RNA_decoder_aux = self.RNA_decoder_aux.cuda()
            self.decoder_core_intg = self.decoder_core_intg.cuda()
            self.encoder_core_intg = self.encoder_core_intg.cuda()
            self.cell_loss_a = self.cell_loss_a.cuda()
            self.cluster_loss_a = self.cluster_loss_a.cuda()
            self.cell_loss_r = self.cell_loss_r.cuda()
            self.cluster_loss_r = self.cluster_loss_r.cuda()
            self.trans_R2A = self.trans_R2A.cuda()
            self.trans_A2R = self.trans_A2R.cuda()

        # initial weights
        self.cell_loss_a.init_weights()
        self.cluster_loss_a.init_weights()
        self.cell_loss_r.init_weights()
        self.cluster_loss_r.init_weights()

    def set_train_aux_r(self):
        self.RNA_encoder_aux.train()
        self.RNA_decoder_aux.train()

    def set_train_aux_a(self):
        self.ATAC_encoder_aux.train()
        self.ATAC_decoder_aux.train()

    def set_train_translate(self):
        self.ATAC_encoder_aux.eval()
        self.ATAC_decoder_aux.eval()
        self.RNA_encoder_aux.eval()
        self.RNA_decoder_aux.eval()
        self.encoder_core_intg.train()
        self.decoder_core_intg.train()
        self.cell_loss_a.train()
        self.cluster_loss_a.train()
        self.cell_loss_r.train()
        self.cluster_loss_r.train()
        self.trans_R2A.train()
        self.trans_A2R.train()

    def set_eval(self):
        self.ATAC_encoder_aux.eval()
        self.ATAC_decoder_aux.eval()
        self.cell_loss_a.eval()
        self.cluster_loss_a.eval()
        self.RNA_encoder_aux.eval()
        self.RNA_decoder_aux.eval()
        self.cell_loss_r.eval()
        self.cluster_loss_r.eval()
        self.trans_R2A.eval()
        self.trans_A2R.eval()
        self.encoder_core_intg.eval()
        self.decoder_core_intg.eval()

    def save_model_dict(self, output_path, save_type=''):
        if save_type == 'atac':
            torch.save(self.ATAC_encoder_aux.state_dict(), output_path + 'ATAC_encoder_aux.pt')
            torch.save(self.ATAC_decoder_aux.state_dict(), output_path + 'ATAC_decoder_aux.pt')
        if save_type == 'rna':
            torch.save(self.RNA_encoder_aux.state_dict(), output_path + 'RNA_encoder_aux.pt')
            torch.save(self.RNA_decoder_aux.state_dict(), output_path + 'RNA_decoder_aux.pt')
        if save_type == 'translator':
            torch.save(self.encoder_core_intg.state_dict(), output_path + 'encoder_core_intg.pt')
            torch.save(self.decoder_core_intg.state_dict(), output_path + 'decoder_core_intg.pt')
            torch.save(self.cell_loss_r.state_dict(), output_path + 'cell_loss_r.pt')
            torch.save(self.cluster_loss_r.state_dict(), output_path + 'cluster_loss_r.pt')
            torch.save(self.cell_loss_a.state_dict(), output_path + 'cell_loss_a.pt')
            torch.save(self.cluster_loss_a.state_dict(), output_path + 'cluster_loss_a.pt')
            torch.save(self.trans_R2A.state_dict(), output_path + 'trans_R2A.pt')
            torch.save(self.trans_A2R.state_dict(), output_path + 'trans_A2R.pt')


    def forward_trans(self, rna, atac, croods, is_train=True):
        # init
        rna_init = rna.clone()
        atac_init = atac.clone()
        spt_m = croods.size(1)

        """ self contrastive training """
        # rna
        teacher_dropout_r = random.random() if is_train else 0
        student_dropout_r = random.random()
        student_first_dropout_r = random.uniform(0, self.R_first_dropout_max)

        if teacher_dropout_r == student_dropout_r:
            student_dropout_r = random.random()
        teacher_r = self.RNA_encoder_aux(rna)
        if is_train:
            teacher_r = F.dropout(teacher_r, p=teacher_dropout_r)
            croods_teacher_r = F.dropout(croods, p=0.4)
        else:
            croods_teacher_r = croods.clone()

        student_r = F.dropout(rna, p=student_first_dropout_r)
        student_r = self.RNA_encoder_aux(student_r)
        if is_train:
            student_r = F.dropout(student_r, p=student_dropout_r)
            croods_student_r = F.dropout(croods, p=0.4)
        else:
            croods_student_r = croods.clone()

        # atac
        teacher_dropout_a = random.random() if is_train else 0
        student_dropout_a = random.random()
        student_first_dropout_a = random.uniform(0, self.A_first_dropout_max)

        if teacher_dropout_a == student_dropout_a:
            student_dropout_a = random.random()
        teacher_a = self.ATAC_encoder_aux(atac)
        if is_train:
            teacher_a = F.dropout(teacher_a, p=teacher_dropout_a)

        student_a = F.dropout(atac, p=student_first_dropout_a)
        student_a = self.ATAC_encoder_aux(student_a)
        if is_train:
            student_a = F.dropout(student_a, p=student_dropout_a)

        teacher_r = torch.cat((teacher_r, croods_teacher_r), dim=1)  # add spatial croods
        student_r = torch.cat((student_r, croods_student_r), dim=1)  # add spatial croods
        teacher_a = torch.cat((teacher_a, croods_teacher_r), dim=1)  # add spatial croods
        student_a = torch.cat((student_a, croods_student_r), dim=1)  # add spatial croods

        teacher_r, teacher_a = self.encoder_core_intg(teacher_r, teacher_a)
        student_r, student_a = self.encoder_core_intg(student_r, student_a)

        cell_loss_self = self.cell_loss_r(teacher_r, student_r) + self.cell_loss_a(teacher_a, student_a)
        cluster_loss_self = self.cluster_loss_r(teacher_r, student_r) + self.cluster_loss_a(teacher_a, student_a)

        """ cross attention training """
        r2a = self.trans_R2A(student_r)
        a2r = self.trans_A2R(student_a)

        # recon
        rna_recon, atac_recon = self.decoder_core_intg(teacher_r, teacher_a)
        rna_recon = rna_recon[:,:-spt_m].clone()
        atac_recon = atac_recon[:,:-spt_m].clone()
        rna_recon = self.RNA_decoder_aux(rna_recon)
        atac_recon = self.ATAC_decoder_aux(atac_recon)
        a2r_recon, r2a_recon = self.decoder_core_intg(a2r, r2a)
        a2r_recon = a2r_recon[:, :-spt_m].clone()
        r2a_recon = r2a_recon[:, :-spt_m].clone()
        a2r_recon = self.RNA_decoder_aux(a2r_recon)
        r2a_recon = self.ATAC_decoder_aux(r2a_recon)

        # loss
        recon_loss = F.mse_loss(rna_recon, rna_init) + F.mse_loss(rna_recon, a2r_recon) + F.binary_cross_entropy(atac_recon, atac_init) + F.binary_cross_entropy(r2a_recon, atac_init)

        cell_loss_trans = self.cell_loss_r(a2r, teacher_r) + self.cell_loss_a(r2a, teacher_a)
        cluster_loss_trans = self.cluster_loss_r(a2r, teacher_r) + self.cell_loss_a(r2a, teacher_a)

        cell_loss = cell_loss_self + cell_loss_trans
        cluster_loss = cluster_loss_self + cluster_loss_trans

        return r2a, a2r, cell_loss, cluster_loss, recon_loss, r2a_recon, a2r_recon

    def forward_a_aux(self, x):
        z = self.ATAC_encoder_aux(x)
        x = self.ATAC_decoder_aux(z)
        return z, x

    def forward_r_aux(self, x):
        z = self.RNA_encoder_aux(x)
        x = self.RNA_decoder_aux(z)
        return z, x

