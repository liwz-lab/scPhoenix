import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class NetBlock(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            dropout_rate: float,
            noise_rate: float
    ):
        """
        MLP layers.
        """
        super(NetBlock, self).__init__()
        self.noise_dropout = nn.Dropout(noise_rate)
        self.linear_list = nn.ModuleList()
        self.bn_list = nn.ModuleList()
        self.activation_list = nn.ModuleList()
        self.dropout_list = nn.ModuleList()

        for i in range(len(dim_list)-1):

            self.linear_list.append(nn.Linear(dim_list[i], dim_list[i + 1]))
            nn.init.xavier_uniform_(self.linear_list[i].weight)
            self.bn_list.append(nn.BatchNorm1d(dim_list[i + 1]))
            self.activation_list.append(act_list[i])
            self.dropout_list.append(nn.Dropout(dropout_rate))

    def forward(self, x, contrastive_dropout=0):

        if contrastive_dropout:
            x = F.dropout(x, p=contrastive_dropout)
        x = self.noise_dropout(x)
        for i in range(len(self.linear_list)):
            x = self.linear_list[i](x)
            x = self.bn_list[i](x)
            x = self.activation_list[i](x)
            if i != len(self.linear_list) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x = self.dropout_list[i](x)

        return x

class NetBlock_mask_1(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            dropout_rate: float,
            noise_rate: float,
            is_encoder: bool=True
    ):

        super(NetBlock_mask_1, self).__init__()
        self.noise_dropout = nn.Dropout(noise_rate)
        self.linear_list = nn.ModuleList()
        self.bn_list = nn.ModuleList()
        self.activation_list = nn.ModuleList()
        self.dropout_list = nn.ModuleList()
        self.mask_attention_list = nn.ModuleList()
        if is_encoder:
            mask_attn_dim = [dim_list[0], dim_list[-1], dim_list[-1]]
        else:
            mask_attn_dim = [dim_list[0], dim_list[0], dim_list[-1]]
        self.is_encoder = is_encoder

        for i in range(len(mask_attn_dim)-1):
            self.mask_attention_list.append(nn.Linear(mask_attn_dim[i], mask_attn_dim[i+1]))
            nn.init.xavier_uniform_(self.mask_attention_list[-1].weight)
            if i != len(mask_attn_dim)-2:
                self.mask_attention_list.append(nn.BatchNorm1d(mask_attn_dim[i+1]))
                self.mask_attention_list.append(nn.LeakyReLU())
            else:
                self.mask_attention_list.append(nn.Sigmoid())

        for i in range(len(dim_list)-1):

            self.linear_list.append(nn.Linear(dim_list[i], dim_list[i + 1]))
            nn.init.xavier_uniform_(self.linear_list[i].weight)
            self.bn_list.append(nn.BatchNorm1d(dim_list[i + 1]))
            self.activation_list.append(act_list[i])
            self.dropout_list.append(nn.Dropout(dropout_rate))

    def forward(self, x):
        x = self.noise_dropout(x)
        mask = x
        for i in range(len(self.mask_attention_list)):
            mask = self.mask_attention_list[i](mask)
        for i in range(len(self.linear_list)):
            x = self.linear_list[i](x)
            x = self.bn_list[i](x)
            x = self.activation_list[i](x)
            if i != len(self.linear_list) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x = self.dropout_list[i](x)
        x = x * mask
        return x

class NetBlock_mask_2(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            dropout_rate: float,
            noise_rate: float,
            is_encoder: bool=True
    ):

        super(NetBlock_mask_2, self).__init__()
        self.noise_dropout = nn.Dropout(noise_rate)
        self.linear_list = nn.ModuleList()
        self.bn_list = nn.ModuleList()
        self.activation_list = nn.ModuleList()
        self.dropout_list = nn.ModuleList()
        self.mask_attention_list = nn.ModuleList()
        if is_encoder:
            mask_attn_dim = [dim_list[0], dim_list[-1], dim_list[-1]]
        else:
            mask_attn_dim = [dim_list[0], dim_list[0], dim_list[-1]]
        self.is_encoder = is_encoder

        for i in range(len(mask_attn_dim)-1):
            self.mask_attention_list.append(nn.Linear(mask_attn_dim[i], mask_attn_dim[i+1]))
            nn.init.xavier_uniform_(self.mask_attention_list[-1].weight)
            if i != len(mask_attn_dim)-2:
                self.mask_attention_list.append(nn.LeakyReLU())
            else:
                self.mask_attention_list.append(nn.Sigmoid())

        for i in range(len(dim_list)-1):

            self.linear_list.append(nn.Linear(dim_list[i], dim_list[i + 1]))
            nn.init.xavier_uniform_(self.linear_list[i].weight)
            self.bn_list.append(nn.BatchNorm1d(dim_list[i + 1]))
            self.activation_list.append(act_list[i])
            self.dropout_list.append(nn.Dropout(dropout_rate))

    def forward(self, x):
        x = self.noise_dropout(x)
        mask = x
        for i in range(len(self.mask_attention_list)):
            mask = self.mask_attention_list[i](mask)
        for i in range(len(self.linear_list)):
            x = self.linear_list[i](x)
            x = self.bn_list[i](x)
            x = self.activation_list[i](x)
            if i != len(self.linear_list) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x = self.dropout_list[i](x)
        x = x * mask
        return x

class OneLinearNeck(nn.Module):
    """
    Only 1 linear layer with ReLU.
    """
    def __init__(
            self,
            in_channels,
            out_channels
    ):
        super(OneLinearNeck, self).__init__()
        layers = []
        layers.append(nn.Linear(in_channels, out_channels))
        layers.append(nn.ReLU(inplace=True))

        self.mlp = nn.Sequential(*layers)

    def init_weights(self, init_linear='xavier'):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if init_linear == 'normal':
                    nn.init.normal_(m.weight, std=0.01)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif init_linear == 'xavier':
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.mlp(x)
        return x

class TwoLinearNeck(nn.Module):
    """
    Only 2 linear layer with ReLU followed by the 1st.
    """
    def __init__(
            self,
            in_channels,
            hid_channels,
            out_channels
    ):
        super(TwoLinearNeck, self).__init__()

        layers = []
        layers.append(nn.Linear(in_channels, hid_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(hid_channels, out_channels))

        self.mlp = nn.Sequential(*layers)

    def init_weights(self, init_linear='xavier'):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if init_linear == 'normal':
                    nn.init.normal_(m.weight, std=0.01)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif init_linear == 'xavier':
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.mlp(x)
        return x

class CellHead(nn.Module):
    def __init__(self, predictor, temperature):
        super(CellHead, self).__init__()
        self.predictor = predictor
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss(reduction="sum")

    def init_weights(self, init_linear='xavier'):
        self.predictor.init_weights(init_linear=init_linear)
    def mask_correlated_samples(self, batch_size):
        N = 2 * batch_size
        mask = torch.ones((N, N))
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        mask = mask.bool()
        return mask

    def forward(self, z_i, z_j):
        z_i = self.predictor(z_i)
        z_j = self.predictor(z_j)
        z_i = F.normalize(z_i)
        z_j = F.normalize(z_j)
        batch_size = z_i.size(0)
        N = 2 * batch_size
        z = torch.cat((z_i, z_j), dim=0)

        sim = torch.matmul(z, z.T) / self.temperature
        sim_i_j = torch.diag(sim, batch_size)
        sim_j_i = torch.diag(sim, -batch_size)

        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_samples = sim[self.mask_correlated_samples(batch_size)].reshape(N, -1)

        labels = torch.zeros(N).to('cuda').long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N

        return loss

class ClusterHead(nn.Module):
    def __init__(self, predictor, temperature):
        super(ClusterHead, self).__init__()
        self.predictor = predictor
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.similarity_f = nn.CosineSimilarity(dim=2)

    def init_weights(self, init_linear='xavier'):
        self.predictor.init_weights(init_linear=init_linear)
    def mask_correlated_clusters(self, class_num):
        N = 2 * class_num
        mask = torch.ones((N, N))
        mask = mask.fill_diagonal_(0)
        for i in range(class_num):
            mask[i, class_num + i] = 0
            mask[class_num + i, i] = 0
        mask = mask.bool()
        return mask

    def forward(self, c_i, c_j):
        c_i = self.predictor(c_i)
        c_j = self.predictor(c_j)
        c_i = F.softmax(c_i, dim=1)
        c_j = F.softmax(c_j, dim=1)

        class_num = c_i.size(1)
        p_i = c_i.sum(0).view(-1)
        p_i /= p_i.sum()
        ne_i = math.log(p_i.size(0)) + (p_i * torch.log(p_i)).sum()
        p_j = c_j.sum(0).view(-1)
        p_j /= p_j.sum()
        ne_j = math.log(p_j.size(0)) + (p_j * torch.log(p_j)).sum()
        ne_loss = ne_i + ne_j

        c_i = c_i.t()
        c_j = c_j.t()
        N = 2 * class_num
        c = torch.cat((c_i, c_j), dim=0)

        sim = self.similarity_f(c.unsqueeze(1), c.unsqueeze(0)) / self.temperature
        sim_i_j = torch.diag(sim, class_num)
        sim_j_i = torch.diag(sim, -class_num)

        positive_clusters = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_clusters = sim[self.mask_correlated_clusters(class_num)].reshape(N, -1)

        labels = torch.zeros(N).to('cuda').long()
        logits = torch.cat((positive_clusters, negative_clusters), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N

        return loss + ne_loss

class Core_integration_encoder(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            num_heads: int,
            dropout_rate: float
    ):

        super(Core_integration_encoder, self).__init__()
        self.self_attention_list_r = nn.ModuleList()
        self.crss_attention_list_r = nn.ModuleList()
        self.self_attention_list_a = nn.ModuleList()
        self.crss_attention_list_a = nn.ModuleList()
        self.bottleneck_list_r = nn.ModuleList()
        self.bottleneck_list_a = nn.ModuleList()
        self.norm_list1_r = nn.ModuleList()
        self.norm_list1_a = nn.ModuleList()
        self.norm_list2_r = nn.ModuleList()
        self.norm_list2_a = nn.ModuleList()
        self.dropout_list_r_self = nn.ModuleList()
        self.dropout_list_r_crss = nn.ModuleList()
        self.dropout_list_a_self = nn.ModuleList()
        self.dropout_list_a_crss = nn.ModuleList()

        for i in range(len(dim_list)-1):

            self.bottleneck_list_r.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], dim_list[i+1]),
                    act_list[i],
                )
            )
            self.bottleneck_list_a.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], dim_list[i + 1]),
                    act_list[i],
                )
            )
            self.self_attention_list_r.append(
                nn.MultiheadAttention(embed_dim=dim_list[i], num_heads=num_heads, dropout=dropout_rate, batch_first=True)
            )
            self.crss_attention_list_r.append(
                nn.MultiheadAttention(embed_dim=dim_list[i], num_heads=num_heads, dropout=dropout_rate,
                                      batch_first=True)
            )
            self.self_attention_list_a.append(
                nn.MultiheadAttention(embed_dim=dim_list[i], num_heads=num_heads, dropout=dropout_rate,
                                      batch_first=True)
            )
            self.crss_attention_list_a.append(
                nn.MultiheadAttention(embed_dim=dim_list[i], num_heads=num_heads, dropout=dropout_rate,
                                      batch_first=True)
            )
            self.norm_list1_r.append(nn.BatchNorm1d(dim_list[i]))
            self.norm_list1_a.append(nn.BatchNorm1d(dim_list[i]))
            self.norm_list2_r.append(nn.BatchNorm1d(dim_list[i]))
            self.norm_list2_a.append(nn.BatchNorm1d(dim_list[i]))
            self.dropout_list_r_self.append(nn.Dropout(dropout_rate))
            self.dropout_list_r_crss.append(nn.Dropout(dropout_rate))
            self.dropout_list_a_self.append(nn.Dropout(dropout_rate))
            self.dropout_list_a_crss.append(nn.Dropout(dropout_rate))


    def forward(self, rna, atac):
        for i in range(len(self.norm_list1_r)):

            """ self attention """
            # rna
            self_attn_output_r, _ = self.self_attention_list_r[i](rna, rna, rna)
            rna = self.norm_list1_r[i](rna + self_attn_output_r)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                rna = self.dropout_list_r_self[i](rna)

            # atac
            self_attn_output_a, _ = self.self_attention_list_a[i](atac, atac, atac)
            atac = self.norm_list1_a[i](atac + self_attn_output_a)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                atac = self.dropout_list_a_self[i](atac)

            """ cross attention """
            # rna
            rna_tmp = rna
            crss_attn_output_r, _ = self.crss_attention_list_r[i](rna, atac, atac)
            rna = self.norm_list2_r[i](rna + crss_attn_output_r)
            # atac
            crss_attn_output_a, _ = self.crss_attention_list_a[i](atac, rna_tmp, rna_tmp)
            atac = self.norm_list2_a[i](atac + crss_attn_output_a)

            rna = self.bottleneck_list_r[i](rna)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                rna = self.dropout_list_r_crss[i](rna)

            atac = self.bottleneck_list_a[i](atac)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                atac = self.dropout_list_a_crss[i](atac)

        return rna, atac

class Core_integration_decoder(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            num_heads: int,
            dropout_rate: float
    ):

        super(Core_integration_decoder, self).__init__()
        self.self_attention_list_r = nn.ModuleList()
        self.crss_attention_list_r = nn.ModuleList()
        self.self_attention_list_a = nn.ModuleList()
        self.crss_attention_list_a = nn.ModuleList()
        self.bottleneck_list_r = nn.ModuleList()
        self.bottleneck_list_a = nn.ModuleList()
        self.norm_list1_r = nn.ModuleList()
        self.norm_list1_a = nn.ModuleList()
        self.norm_list2_r = nn.ModuleList()
        self.norm_list2_a = nn.ModuleList()
        self.dropout_list_r_self = nn.ModuleList()
        self.dropout_list_r_crss = nn.ModuleList()
        self.dropout_list_a_self = nn.ModuleList()
        self.dropout_list_a_crss = nn.ModuleList()

        for i in range(len(dim_list)-1):

            self.bottleneck_list_r.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], dim_list[i+1]),
                    act_list[i],
                )
            )
            self.bottleneck_list_a.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], dim_list[i + 1]),
                    act_list[i],
                )
            )
            self.self_attention_list_r.append(
                nn.MultiheadAttention(embed_dim=dim_list[i+1], num_heads=num_heads, dropout=dropout_rate, batch_first=True)
            )
            self.crss_attention_list_r.append(
                nn.MultiheadAttention(embed_dim=dim_list[i+1], num_heads=num_heads, dropout=dropout_rate,
                                      batch_first=True)
            )
            self.self_attention_list_a.append(
                nn.MultiheadAttention(embed_dim=dim_list[i+1], num_heads=num_heads, dropout=dropout_rate,
                                      batch_first=True)
            )
            self.crss_attention_list_a.append(
                nn.MultiheadAttention(embed_dim=dim_list[i+1], num_heads=num_heads, dropout=dropout_rate,
                                      batch_first=True)
            )
            self.norm_list1_r.append(nn.BatchNorm1d(dim_list[i+1]))
            self.norm_list1_a.append(nn.BatchNorm1d(dim_list[i+1]))
            self.norm_list2_r.append(nn.BatchNorm1d(dim_list[i+1]))
            self.norm_list2_a.append(nn.BatchNorm1d(dim_list[i+1]))
            self.dropout_list_r_self.append(nn.Dropout(dropout_rate))
            self.dropout_list_r_crss.append(nn.Dropout(dropout_rate))
            self.dropout_list_a_self.append(nn.Dropout(dropout_rate))
            self.dropout_list_a_crss.append(nn.Dropout(dropout_rate))


    def forward(self, rna, atac):
        for i in range(len(self.norm_list1_r)):
            # up-sample
            rna = self.bottleneck_list_r[i](rna)
            atac = self.bottleneck_list_a[i](atac)
            """ self attention """
            # rna
            self_attn_output_r, _ = self.self_attention_list_r[i](rna, rna, rna)
            rna = self.norm_list1_r[i](rna + self_attn_output_r)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                rna = self.dropout_list_r_self[i](rna)

            # atac
            self_attn_output_a, _ = self.self_attention_list_a[i](atac, atac, atac)
            atac = self.norm_list1_a[i](atac + self_attn_output_a)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                atac = self.dropout_list_a_self[i](atac)

            """ cross attention """
            # rna
            rna_tmp = rna
            crss_attn_output_r, _ = self.crss_attention_list_r[i](rna, atac, atac)
            rna = self.norm_list2_r[i](rna + crss_attn_output_r)
            # atac
            crss_attn_output_a, _ = self.crss_attention_list_a[i](atac, rna_tmp, rna_tmp)
            atac = self.norm_list2_a[i](atac + crss_attn_output_a)

            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                rna = self.dropout_list_r_crss[i](rna)
                atac = self.dropout_list_a_crss[i](atac)

        return rna, atac