import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Core_mlp(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            dropout_rate: float,
            noise_rate: float,
    ):
        """

        """
        super(Core_mlp, self).__init__()
        self.noise_dropout = nn.Dropout(noise_rate)
        self.bottleneck_list = nn.ModuleList()
        self.dropout_list = nn.ModuleList()

        for i in range(len(dim_list)-1):
            self.bottleneck_list.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], dim_list[i+1]),
                    act_list[i],
                )
            )
            self.dropout_list.append(nn.Dropout(dropout_rate))

    def forward(self, x):
        x = self.noise_dropout(x)
        for i in range(len(self.bottleneck_list)):
            x = self.bottleneck_list[i](x)
            if i != len(self.bottleneck_list) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x = self.dropout_list[i](x)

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

class CellHead_myself(nn.Module):
    def __init__(self, predictor, temperature=0.3):
        super(CellHead_myself, self).__init__()
        self.predictor = predictor
        self.temperature = temperature

    def init_weights(self, init_linear='xavier'):
        self.predictor.init_weights(init_linear=init_linear)
    def negative_mask(self, batch_size, type='a'):
        mask = torch.ones((batch_size, batch_size))
        mask.diagonal()[...] = 0
        mask = torch.cat([mask, mask], dim=1)
        _mask = torch.zeros((batch_size, 2*batch_size))
        if type=='a':
            mask = torch.cat([mask, _mask], dim=0)
        else:
            mask = torch.cat([_mask, mask], dim=0)
        return mask.bool()

    @staticmethod
    def _atleast_epsilon(X, eps=1e-9):
        """
        Ensure that all elements are >= `eps`.
        """
        return torch.where(X < eps, X.new_tensor(eps), X)

    def forward(self, z_i, z_j):
        z_i = self.predictor(z_i)
        z_j = self.predictor(z_j)

        batch_size = z_i.size(0)
        z_i = F.normalize(z_i)
        z_j = F.normalize(z_j)
        z = torch.cat((z_i, z_j), dim=0)

        sim = torch.matmul(z, z.T) / self.temperature
        sim = sim.exp()
        sim_a_b = torch.diag(sim, batch_size)
        sim_b_a = torch.diag(sim, -batch_size)
        loss_a = 0.
        for i in range(batch_size):
            tmp_pos = sim_a_b[i]
            tmp_neg = sim[self.negative_mask(batch_size, 'a')].sum()
            tmp_pos = CellHead._atleast_epsilon(tmp_pos)
            tmp_neg = CellHead._atleast_epsilon(tmp_neg)
            _loss = -torch.log(tmp_pos/tmp_neg)
            loss_a += _loss

        loss_b = 0.
        for i in range(batch_size):
            tmp_pos = sim_b_a[i]
            tmp_neg = sim[self.negative_mask(batch_size, 'b')].sum()
            tmp_pos = CellHead._atleast_epsilon(tmp_pos)
            tmp_neg = CellHead._atleast_epsilon(tmp_neg)
            _loss = -torch.log(tmp_pos/tmp_neg)
            loss_b += _loss

        loss = (loss_a+loss_b) / (2*batch_size)

        return loss

class ClusterHead_myself(nn.Module):
    def __init__(self, predictor, temperature=0.5):
        super(ClusterHead_myself, self).__init__()
        self.predictor = predictor
        self.temperature = temperature
        self.similarity_f = nn.CosineSimilarity(dim=2)

    def init_weights(self, init_linear='xavier'):
        self.predictor.init_weights(init_linear=init_linear)

    def negative_mask(self, class_num, type='a'):
        mask = torch.ones((class_num, class_num))
        mask.diagonal()[...] = 0
        mask = torch.cat([mask, mask], dim=1)
        _mask = torch.zeros((class_num, 2*class_num))
        if type=='a':
            mask = torch.cat([mask, _mask], dim=0)
        else:
            mask = torch.cat([_mask, mask], dim=0)
        return mask.bool()

    @staticmethod
    def _atleast_epsilon(X, eps=1e-9):
        """
        Ensure that all elements are >= `eps`.
        """
        return torch.where(X < eps, X.new_tensor(eps), X)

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
        c = torch.cat((c_i, c_j), dim=0)

        sim = self.similarity_f(c.unsqueeze(1), c.unsqueeze(0)) / self.temperature
        sim = sim.exp()
        sim_a_b = torch.diag(sim, class_num)
        sim_b_a = torch.diag(sim, -class_num)
        loss_a = 0.
        for i in range(class_num):
            tmp_pos = sim_a_b[i]
            tmp_neg = sim[self.negative_mask(class_num, 'a')].sum()
            tmp_pos = ClusterHead._atleast_epsilon(tmp_pos)
            tmp_neg = ClusterHead._atleast_epsilon(tmp_neg)
            _loss = -torch.log(tmp_pos / tmp_neg)
            loss_a += _loss

        loss_b = 0.
        for i in range(class_num):
            tmp_pos = sim_b_a[i]
            tmp_neg = sim[self.negative_mask(class_num, 'b')].sum()
            tmp_pos = ClusterHead._atleast_epsilon(tmp_pos)
            tmp_neg = ClusterHead._atleast_epsilon(tmp_neg)
            _loss = -torch.log(tmp_pos / tmp_neg)
            loss_b += _loss

        loss = (loss_a + loss_b) / (2 * class_num)

        return loss + ne_loss


class InfoNCEHead(nn.Module):
    """Head for contrastive learning using InfoNCE loss.
    """

    def __init__(self, predictor, temperature=0.1):
        super(InfoNCEHead, self).__init__()
        self.predictor = predictor
        self.temperature = temperature

    def init_weights(self, init_linear='normal'):
        self.predictor.init_weights(init_linear=init_linear)

    def forward(self, input, target):
        pred = self.predictor(input)
        target = self.predictor(target)
        # L2归一化,为了计算余弦相似度
        pred_norm = F.normalize(pred, dim=1)
        target_norm = F.normalize(target, dim=1)

        # 计算相似度矩阵
        sim_matrix = torch.matmul(pred_norm, target_norm.t()) / self.temperature

        # 正样本的相似度
        positive_sim = torch.diagonal(sim_matrix)

        # 计算正样本的指数相似度
        positive_exp_sim = positive_sim.exp()

        # 计算所有负样本的指数相似度和（排除正样本）
        mask = torch.eye(sim_matrix.size(0), dtype=torch.bool, device=sim_matrix.device)
        eps = 1e-8  # 防止分母为0
        negative_exp_sim_sum = torch.sum(sim_matrix.exp() * (~mask), dim=1) + eps

        # 计算 InfoNCE 损失
        loss = -torch.mean(torch.log(positive_exp_sim / negative_exp_sim_sum))
        return loss

class TripletLossHead(nn.Module):
    """Head for contrastive learning.
    """

    def __init__(self, predictor, gamma=2, margin=100.):
        super(TripletLossHead, self).__init__()
        self.predictor = predictor
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        self.gamma = gamma

    def init_weights(self, init_linear='normal'):
        self.predictor.init_weights(init_linear=init_linear)

    def forward(self, input, target):
        pred = self.predictor(input)
        pred_norm = F.normalize(pred, dim=1)  # L2归一化，确保它们的嵌入向量是单位向量
        target_norm = F.normalize(target, dim=1)
        n = input.size(0)
        dist = -2. * torch.matmul(pred_norm, target_norm.t())
        idx = torch.arange(n)
        mask = idx.expand(n, n).eq(idx.expand(n, n).t())
        dist_ap, dist_an = [], []
        for i in range(n):
            dist_ap.append(dist[i][mask[i]].max().unsqueeze(0))
            down_k, _ = torch.topk(dist[i][mask[i]==0], 10, dim=-1, largest=False)  # 负样本对逆序前10
            down_k = down_k[1:].mean().unsqueeze(0)
            dist_an.append(down_k)
            # dist_an.append(dist[i][mask[i] == 0].median().unsqueeze(0))
        dist_ap = torch.cat(dist_ap)
        dist_an = torch.cat(dist_an)
        y = torch.ones_like(dist_an)
        loss_triplet = self.ranking_loss(dist_an, self.gamma * dist_ap, y)
        return loss_triplet


class NonLinearNeckSimCLR(nn.Module):
    def __init__(
            self,
            in_channels,
            hid_channels,
            out_channels,
            num_layers: int = 2,
            sync_bn: bool = False,
            with_bias: bool = True,
            with_last_bn: bool = False
    ):

        super(NonLinearNeckSimCLR, self).__init__()

        layers = []
        for i in range(num_layers):
            if i == 0:
                input_dim = in_channels
                output_dim = hid_channels
            elif i == num_layers - 1:
                input_dim = hid_channels
                output_dim = out_channels
            else:
                input_dim = hid_channels
                output_dim = hid_channels

            layers.append(nn.Linear(input_dim, output_dim, bias=with_bias))

            if i < num_layers - 1 or with_last_bn:
                if sync_bn:
                    layers.append(nn.SyncBatchNorm(output_dim))
                else:
                    layers.append(nn.BatchNorm1d(output_dim))

            if i < num_layers - 1:
                layers.append(nn.ReLU(inplace=True))

        self.mlp = nn.Sequential(*layers)

        self.init_weights()

    def init_weights(self, init_linear='normal'):
        """
        Initialize the weights of the neural network.

        Args:
            init_linear (str): The method to initialize linear layers ('normal' or 'xavier'). Default: 'normal'.
        """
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

class Core_attention_encoder_single(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            num_heads: int,
            dropout_rate: float,
            noise_rate: float,
    ):
        """

        """
        super(Core_attention_encoder_single, self).__init__()
        self.noise_dropout = nn.Dropout(noise_rate)
        self.attention_list = nn.ModuleList()
        self.ffn_list = nn.ModuleList()
        self.bottleneck_list = nn.ModuleList()
        self.norm_list1 = nn.ModuleList()
        self.norm_list2 = nn.ModuleList()
        self.dropout_list = nn.ModuleList()

        for i in range(len(dim_list)-1):
            self.ffn_list.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], 4*dim_list[i]),
                    act_list[i],
                    nn.Linear(4*dim_list[i], dim_list[i])
                )
            )
            self.bottleneck_list.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], dim_list[i+1]),
                    act_list[i],
                )
            )
            self.attention_list.append(
                nn.MultiheadAttention(embed_dim=dim_list[i], num_heads=num_heads, dropout=dropout_rate, batch_first=True)
            )
            self.norm_list1.append(nn.BatchNorm1d(dim_list[i]))
            self.norm_list2.append(nn.BatchNorm1d(dim_list[i]))
            self.dropout_list.append(nn.Dropout(dropout_rate))

    def forward(self, x):
        x = self.noise_dropout(x)
        for i in range(len(self.norm_list1)):
            # 自注意力机制与残差连接
            attn_output, _ = self.attention_list[i](x, x, x)
            x = self.norm_list1[i](x + attn_output)
            # 前馈网络与残差连接
            ffn_output = self.ffn_list[i](x)
            x = self.norm_list2[i](x + ffn_output)
            x = self.bottleneck_list[i](x)
            if i != len(self.norm_list1) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x = self.dropout_list[i](x)

        return x

class Core_integration_encoder_self_cross_attn_withoutFFN(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            num_heads: int,
            dropout_rate: float
    ):
        """
        self-attention and cross attention in each forward
        """
        super(Core_integration_encoder_self_cross_attn_withoutFFN, self).__init__()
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

class Core_integration_encoder_self_cross_attn(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            num_heads: int,
            dropout_rate: float
    ):
        """
        self-attention and cross attention in each forward
        """
        super(Core_integration_encoder_self_cross_attn, self).__init__()
        self.self_attention_list_r = nn.ModuleList()
        self.crss_attention_list_r = nn.ModuleList()
        self.self_attention_list_a = nn.ModuleList()
        self.crss_attention_list_a = nn.ModuleList()
        self.ffn_list_r_self = nn.ModuleList()
        self.ffn_list_r_crss = nn.ModuleList()
        self.ffn_list_a_self = nn.ModuleList()
        self.ffn_list_a_crss = nn.ModuleList()
        self.bottleneck_list_r = nn.ModuleList()
        self.bottleneck_list_a = nn.ModuleList()
        self.norm_list1_r = nn.ModuleList()
        self.norm_list1_a = nn.ModuleList()
        self.norm_list2_r = nn.ModuleList()
        self.norm_list2_a = nn.ModuleList()
        self.norm_list3_r = nn.ModuleList()
        self.norm_list3_a = nn.ModuleList()
        self.norm_list4_r = nn.ModuleList()
        self.norm_list4_a = nn.ModuleList()
        self.dropout_list_r_self = nn.ModuleList()
        self.dropout_list_r_crss = nn.ModuleList()
        self.dropout_list_a_self = nn.ModuleList()
        self.dropout_list_a_crss = nn.ModuleList()

        for i in range(len(dim_list)-1):
            self.ffn_list_r_self.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], 4*dim_list[i]),
                    act_list[i],
                    nn.Linear(4*dim_list[i], dim_list[i])
                )
            )
            self.ffn_list_r_crss.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], 4 * dim_list[i]),
                    act_list[i],
                    nn.Linear(4 * dim_list[i], dim_list[i])
                )
            )
            self.ffn_list_a_self.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], 4 * dim_list[i]),
                    act_list[i],
                    nn.Linear(4 * dim_list[i], dim_list[i])
                )
            )
            self.ffn_list_a_crss.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], 4 * dim_list[i]),
                    act_list[i],
                    nn.Linear(4 * dim_list[i], dim_list[i])
                )
            )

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
            self.norm_list3_r.append(nn.BatchNorm1d(dim_list[i]))
            self.norm_list3_a.append(nn.BatchNorm1d(dim_list[i]))
            self.norm_list4_r.append(nn.BatchNorm1d(dim_list[i]))
            self.norm_list4_a.append(nn.BatchNorm1d(dim_list[i]))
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
            # 前馈网络与残差连接
            ffn_output_r_self = self.ffn_list_r_self[i](rna)
            rna = self.norm_list2_r[i](rna + ffn_output_r_self)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                rna = self.dropout_list_r_self[i](rna)

            # atac
            self_attn_output_a, _ = self.self_attention_list_a[i](atac, atac, atac)
            atac = self.norm_list1_a[i](atac + self_attn_output_a)
            # 前馈网络与残差连接
            ffn_output_a_self = self.ffn_list_a_self[i](atac)
            atac = self.norm_list2_a[i](atac + ffn_output_a_self)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                atac = self.dropout_list_a_self[i](atac)

            """ cross attention """
            # rna
            rna_tmp = rna
            crss_attn_output_r, _ = self.crss_attention_list_r[i](rna, atac, atac)
            rna = self.norm_list3_r[i](rna + crss_attn_output_r)
            # 前馈网络与残差连接
            ffn_output_r_crss = self.ffn_list_r_crss[i](rna)
            rna = self.norm_list4_r[i](rna + ffn_output_r_crss)

            # atac
            crss_attn_output_a, _ = self.crss_attention_list_a[i](atac, rna_tmp, rna_tmp)
            atac = self.norm_list3_a[i](atac + crss_attn_output_a)
            # 前馈网络与残差连接
            ffn_output_a_crss = self.ffn_list_a_crss[i](atac)
            atac = self.norm_list4_a[i](atac + ffn_output_a_crss)

            rna = self.bottleneck_list_r[i](rna)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                rna = self.dropout_list_r_crss[i](rna)

            atac = self.bottleneck_list_a[i](atac)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                atac = self.dropout_list_a_crss[i](atac)

        return rna, atac

class Core_integration_encoder_cl(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            num_heads: int,
            dropout_rate: float
    ):
        """
        self-attention and cross attention in each forward
        """
        super(Core_integration_encoder_cl, self).__init__()
        self.attention_list_r = nn.ModuleList()
        self.attention_list_a = nn.ModuleList()
        self.ffn_list_r = nn.ModuleList()
        self.ffn_list_a = nn.ModuleList()
        self.bottleneck_list_r = nn.ModuleList()
        self.bottleneck_list_a = nn.ModuleList()
        self.norm_list1_r = nn.ModuleList()
        self.norm_list1_a = nn.ModuleList()
        self.norm_list2_r = nn.ModuleList()
        self.norm_list2_a = nn.ModuleList()
        self.dropout_list_r = nn.ModuleList()
        self.dropout_list_a = nn.ModuleList()

        for i in range(len(dim_list)-1):
            self.ffn_list_r.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], 4*dim_list[i]),
                    act_list[i],
                    nn.Linear(4*dim_list[i], dim_list[i])
                )
            )
            self.ffn_list_a.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], 4 * dim_list[i]),
                    act_list[i],
                    nn.Linear(4 * dim_list[i], dim_list[i])
                )
            )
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
            self.attention_list_r.append(
                nn.MultiheadAttention(embed_dim=dim_list[i], num_heads=num_heads, dropout=dropout_rate, batch_first=True)
            )
            self.attention_list_a.append(
                nn.MultiheadAttention(embed_dim=dim_list[i], num_heads=num_heads, dropout=dropout_rate,
                                      batch_first=True)
            )
            self.norm_list1_r.append(nn.BatchNorm1d(dim_list[i]))
            self.norm_list1_a.append(nn.BatchNorm1d(dim_list[i]))
            self.norm_list2_r.append(nn.BatchNorm1d(dim_list[i]))
            self.norm_list2_a.append(nn.BatchNorm1d(dim_list[i]))
            self.dropout_list_r.append(nn.Dropout(dropout_rate))
            self.dropout_list_a.append(nn.Dropout(dropout_rate))

    def forward(self, rna, atac, is_self=False):
        for i in range(len(self.norm_list1_r)):
            if is_self:
                """ self attention """
                # rna
                self_attn_output_r, _ = self.attention_list_r[i](rna, rna, rna)
                rna = self.norm_list1_r[i](rna + self_attn_output_r)
                # 前馈网络与残差连接
                ffn_output_r_self = self.ffn_list_r[i](rna)
                rna = self.norm_list2_r[i](rna + ffn_output_r_self)
                rna = self.bottleneck_list_r[i](rna)
                if i != len(self.norm_list1_r) - 1:
                    """ don't use dropout for output to avoid loss calculate break down """
                    rna = self.dropout_list_r[i](rna)

                # atac
                self_attn_output_a, _ = self.attention_list_a[i](atac, atac, atac)
                atac = self.norm_list1_a[i](atac + self_attn_output_a)
                # 前馈网络与残差连接
                ffn_output_a_self = self.ffn_list_a[i](atac)
                atac = self.norm_list2_a[i](atac + ffn_output_a_self)
                atac = self.bottleneck_list_a[i](atac)
                if i != len(self.norm_list1_a) - 1:
                    """ don't use dropout for output to avoid loss calculate break down """
                    atac = self.dropout_list_a[i](atac)

            else:
                """ cross attention """
                # rna
                rna_init = rna
                crss_attn_output_r, _ = self.attention_list_r[i](rna, atac, atac)
                rna = self.norm_list1_r[i](rna + crss_attn_output_r)
                # 前馈网络与残差连接
                ffn_output_r_crss = self.ffn_list_r[i](rna)
                rna = self.norm_list2_r[i](rna + ffn_output_r_crss)
                rna = self.bottleneck_list_r[i](rna)
                if i != len(self.norm_list1_r) - 1:
                    """ don't use dropout for output to avoid loss calculate break down """
                    rna = self.dropout_list_r[i](rna)

                # atac
                crss_attn_output_a, _ = self.attention_list_a[i](atac, rna_init, rna_init)
                atac = self.norm_list1_a[i](atac + crss_attn_output_a)
                # 前馈网络与残差连接
                ffn_output_a_crss = self.ffn_list_a[i](atac)
                atac = self.norm_list2_a[i](atac + ffn_output_a_crss)
                atac = self.bottleneck_list_a[i](atac)
                if i != len(self.norm_list1_a) - 1:
                    """ don't use dropout for output to avoid loss calculate break down """
                    atac = self.dropout_list_a[i](atac)

        return rna, atac

class Core_integration_encoder(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            num_heads: int,
            dropout_rate: float,
            noise_rate_r: float,
            noise_rate_a: float
    ):
        """

        """
        super(Core_integration_encoder, self).__init__()
        self.noise_dropout_r = nn.Dropout(noise_rate_r)
        self.noise_dropout_a = nn.Dropout(noise_rate_a)
        self.attention_list_r = nn.ModuleList()
        self.attention_list_a = nn.ModuleList()
        self.ffn_list_r = nn.ModuleList()
        self.ffn_list_a = nn.ModuleList()
        self.bottleneck_list_r = nn.ModuleList()
        self.bottleneck_list_a = nn.ModuleList()
        self.norm_list1_r = nn.ModuleList()
        self.norm_list1_a = nn.ModuleList()
        self.norm_list2_r = nn.ModuleList()
        self.norm_list2_a = nn.ModuleList()
        self.dropout_list_r = nn.ModuleList()
        self.dropout_list_a = nn.ModuleList()

        for i in range(len(dim_list)-1):
            self.ffn_list_r.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], 4*dim_list[i]),
                    act_list[i],
                    nn.Linear(4*dim_list[i], dim_list[i])
                )
            )
            self.ffn_list_a.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], 4 * dim_list[i]),
                    act_list[i],
                    nn.Linear(4 * dim_list[i], dim_list[i])
                )
            )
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
            self.attention_list_r.append(
                nn.MultiheadAttention(embed_dim=dim_list[i], num_heads=num_heads, dropout=dropout_rate, batch_first=True)
            )
            self.attention_list_a.append(
                nn.MultiheadAttention(embed_dim=dim_list[i], num_heads=num_heads, dropout=dropout_rate,
                                      batch_first=True)
            )
            self.norm_list1_r.append(nn.LayerNorm(dim_list[i]))
            self.norm_list1_a.append(nn.LayerNorm(dim_list[i]))
            self.norm_list2_r.append(nn.BatchNorm1d(dim_list[i]))
            self.norm_list2_a.append(nn.BatchNorm1d(dim_list[i]))
            self.dropout_list_r.append(nn.Dropout(dropout_rate))
            self.dropout_list_a.append(nn.Dropout(dropout_rate))

    def forward(self, x_rna, x_atac):
        x_rna = self.noise_dropout_r(x_rna)
        x_atac = self.noise_dropout_a(x_atac)
        for i in range(len(self.norm_list1_r)):
            # rna
            # 自注意力机制与残差连接
            attn_output_r, _ = self.attention_list_r[i](x_rna, x_atac, x_atac)
            x_rna_ = self.norm_list1_r[i](x_rna + attn_output_r)
            # 前馈网络与残差连接
            ffn_output_r = self.ffn_list_r[i](x_rna_)
            x_rna_ = self.norm_list2_r[i](x_rna_ + ffn_output_r)
            x_rna_ = self.bottleneck_list_r[i](x_rna_)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x_rna_ = self.dropout_list_r[i](x_rna_)

            # atac
            # 自注意力机制与残差连接
            attn_output_a, _ = self.attention_list_a[i](x_atac, x_rna, x_rna)
            x_atac_ = self.norm_list1_a[i](x_atac + attn_output_a)
            # 前馈网络与残差连接
            ffn_output_a = self.ffn_list_a[i](x_atac_)
            x_atac_ = self.norm_list2_a[i](x_atac_ + ffn_output_a)
            x_atac_ = self.bottleneck_list_a[i](x_atac_)
            if i != len(self.norm_list1_a) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x_atac_ = self.dropout_list_a[i](x_atac_)
            x_rna, x_atac = x_rna_.clone(), x_atac_.clone()
        return x_rna, x_atac

class Core_integration_encoder_mlp(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            dropout_rate: float,
            noise_rate_r: float,
            noise_rate_a: float
    ):
        """

        """
        super(Core_integration_encoder_mlp, self).__init__()
        self.noise_dropout_r = nn.Dropout(noise_rate_r)
        self.noise_dropout_a = nn.Dropout(noise_rate_a)
        self.ffn_list_r = nn.ModuleList()
        self.ffn_list_a = nn.ModuleList()
        self.bottleneck_list_r = nn.ModuleList()
        self.bottleneck_list_a = nn.ModuleList()
        self.norm_list1_r = nn.ModuleList()
        self.norm_list1_a = nn.ModuleList()
        self.dropout_list_r = nn.ModuleList()
        self.dropout_list_a = nn.ModuleList()

        for i in range(len(dim_list)-1):
            self.ffn_list_r.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], 4*dim_list[i]),
                    act_list[i],
                    nn.Linear(4*dim_list[i], dim_list[i])
                )
            )
            self.ffn_list_a.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], 4 * dim_list[i]),
                    act_list[i],
                    nn.Linear(4 * dim_list[i], dim_list[i])
                )
            )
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
            self.norm_list1_r.append(nn.BatchNorm1d(dim_list[i]))
            self.norm_list1_a.append(nn.BatchNorm1d(dim_list[i]))
            self.dropout_list_r.append(nn.Dropout(dropout_rate))
            self.dropout_list_a.append(nn.Dropout(dropout_rate))

    def forward(self, x_rna, x_atac):
        x_rna = self.noise_dropout_r(x_rna)
        x_atac = self.noise_dropout_a(x_atac)
        for i in range(len(self.norm_list1_r)):
            # rna
            # 前馈网络与残差连接
            ffn_output_r = self.ffn_list_r[i](x_rna)
            x_rna = self.norm_list1_r[i](x_rna + ffn_output_r)
            x_rna = self.bottleneck_list_r[i](x_rna)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x_rna = self.dropout_list_r[i](x_rna)

            # atac
            # 前馈网络与残差连接
            ffn_output_a = self.ffn_list_a[i](x_atac)
            x_atac = self.norm_list1_a[i](x_atac + ffn_output_a)
            x_atac = self.bottleneck_list_a[i](x_atac)
            if i != len(self.norm_list1_a) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x_atac = self.dropout_list_a[i](x_atac)
        return x_rna, x_atac

class Core_integration_decoder_self_cross_attn_withoutFFN(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            num_heads: int,
            dropout_rate: float
    ):
        """
        self-attention and cross attention in each forward
        """
        super(Core_integration_decoder_self_cross_attn_withoutFFN, self).__init__()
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

            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                atac = self.dropout_list_a_crss[i](atac)

        return rna, atac

class Core_integration_decoder_self_cross_attn(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            num_heads: int,
            dropout_rate: float
    ):
        """
        self-attention and cross attention in each forward
        """
        super(Core_integration_decoder_self_cross_attn, self).__init__()
        self.self_attention_list_r = nn.ModuleList()
        self.crss_attention_list_r = nn.ModuleList()
        self.self_attention_list_a = nn.ModuleList()
        self.crss_attention_list_a = nn.ModuleList()
        self.ffn_list_r_self = nn.ModuleList()
        self.ffn_list_r_crss = nn.ModuleList()
        self.ffn_list_a_self = nn.ModuleList()
        self.ffn_list_a_crss = nn.ModuleList()
        self.bottleneck_list_r = nn.ModuleList()
        self.bottleneck_list_a = nn.ModuleList()
        self.norm_list1_r = nn.ModuleList()
        self.norm_list1_a = nn.ModuleList()
        self.norm_list2_r = nn.ModuleList()
        self.norm_list2_a = nn.ModuleList()
        self.norm_list3_r = nn.ModuleList()
        self.norm_list3_a = nn.ModuleList()
        self.norm_list4_r = nn.ModuleList()
        self.norm_list4_a = nn.ModuleList()
        self.dropout_list_r_self = nn.ModuleList()
        self.dropout_list_r_crss = nn.ModuleList()
        self.dropout_list_a_self = nn.ModuleList()
        self.dropout_list_a_crss = nn.ModuleList()

        for i in range(len(dim_list)-1):
            self.ffn_list_r_self.append(
                nn.Sequential(
                    nn.Linear(dim_list[i+1], 4*dim_list[i+1]),
                    act_list[i],
                    nn.Linear(4*dim_list[i+1], dim_list[i+1])
                )
            )
            self.ffn_list_r_crss.append(
                nn.Sequential(
                    nn.Linear(dim_list[i+1], 4 * dim_list[i+1]),
                    act_list[i],
                    nn.Linear(4 * dim_list[i+1], dim_list[i+1])
                )
            )
            self.ffn_list_a_self.append(
                nn.Sequential(
                    nn.Linear(dim_list[i+1], 4 * dim_list[i+1]),
                    act_list[i],
                    nn.Linear(4 * dim_list[i+1], dim_list[i+1])
                )
            )
            self.ffn_list_a_crss.append(
                nn.Sequential(
                    nn.Linear(dim_list[i+1], 4 * dim_list[i+1]),
                    act_list[i],
                    nn.Linear(4 * dim_list[i+1], dim_list[i+1])
                )
            )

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
            self.norm_list3_r.append(nn.BatchNorm1d(dim_list[i+1]))
            self.norm_list3_a.append(nn.BatchNorm1d(dim_list[i+1]))
            self.norm_list4_r.append(nn.BatchNorm1d(dim_list[i+1]))
            self.norm_list4_a.append(nn.BatchNorm1d(dim_list[i+1]))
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
            # 前馈网络与残差连接
            ffn_output_r_self = self.ffn_list_r_self[i](rna)
            rna = self.norm_list2_r[i](rna + ffn_output_r_self)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                rna = self.dropout_list_r_self[i](rna)

            # atac
            self_attn_output_a, _ = self.self_attention_list_a[i](atac, atac, atac)
            atac = self.norm_list1_a[i](atac + self_attn_output_a)
            # 前馈网络与残差连接
            ffn_output_a_self = self.ffn_list_a_self[i](atac)
            atac = self.norm_list2_a[i](atac + ffn_output_a_self)
            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                atac = self.dropout_list_a_self[i](atac)

            """ cross attention """
            # rna
            rna_tmp = rna
            crss_attn_output_r, _ = self.crss_attention_list_r[i](rna, atac, atac)
            rna = self.norm_list3_r[i](rna + crss_attn_output_r)
            # 前馈网络与残差连接
            ffn_output_r_crss = self.ffn_list_r_crss[i](rna)
            rna = self.norm_list4_r[i](rna + ffn_output_r_crss)

            # atac
            crss_attn_output_a, _ = self.crss_attention_list_a[i](atac, rna_tmp, rna_tmp)
            atac = self.norm_list3_a[i](atac + crss_attn_output_a)
            # 前馈网络与残差连接
            ffn_output_a_crss = self.ffn_list_a_crss[i](atac)
            atac = self.norm_list4_a[i](atac + ffn_output_a_crss)

            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                rna = self.dropout_list_r_crss[i](rna)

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
            dropout_rate: float,
            noise_rate_r: float,
            noise_rate_a: float
    ):
        """

        """
        super(Core_integration_decoder, self).__init__()
        self.noise_dropout_r = nn.Dropout(noise_rate_r)
        self.noise_dropout_a = nn.Dropout(noise_rate_a)
        self.attention_list_r = nn.ModuleList()
        self.attention_list_a = nn.ModuleList()
        self.ffn_list_r = nn.ModuleList()
        self.ffn_list_a = nn.ModuleList()
        self.bottleneck_list_r = nn.ModuleList()
        self.bottleneck_list_a = nn.ModuleList()
        self.norm_list1_r = nn.ModuleList()
        self.norm_list1_a = nn.ModuleList()
        self.norm_list2_r = nn.ModuleList()
        self.norm_list2_a = nn.ModuleList()
        self.dropout_list_r = nn.ModuleList()
        self.dropout_list_a = nn.ModuleList()

        for i in range(len(dim_list)-1):
            self.ffn_list_r.append(
                nn.Sequential(
                    nn.Linear(dim_list[i+1], 4*dim_list[i+1]),
                    act_list[i],
                    nn.Linear(4*dim_list[i+1], dim_list[i+1])
                )
            )
            self.ffn_list_a.append(
                nn.Sequential(
                    nn.Linear(dim_list[i+1], 4 * dim_list[i+1]),
                    act_list[i],
                    nn.Linear(4 * dim_list[i+1], dim_list[i+1])
                )
            )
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
            self.attention_list_r.append(
                nn.MultiheadAttention(embed_dim=dim_list[i+1], num_heads=num_heads, dropout=dropout_rate, batch_first=True)
            )
            self.attention_list_a.append(
                nn.MultiheadAttention(embed_dim=dim_list[i+1], num_heads=num_heads, dropout=dropout_rate,
                                      batch_first=True)
            )
            self.norm_list1_r.append(nn.LayerNorm(dim_list[i+1]))
            self.norm_list1_a.append(nn.LayerNorm(dim_list[i+1]))
            self.norm_list2_r.append(nn.BatchNorm1d(dim_list[i+1]))
            self.norm_list2_a.append(nn.BatchNorm1d(dim_list[i+1]))
            self.dropout_list_r.append(nn.Dropout(dropout_rate))
            self.dropout_list_a.append(nn.Dropout(dropout_rate))

    def forward(self, x_rna, x_atac):
        x_rna = self.noise_dropout_r(x_rna)
        x_atac = self.noise_dropout_r(x_atac)
        for i in range(len(self.norm_list1_r)):
            # up-sample
            x_atac = self.bottleneck_list_a[i](x_atac)
            x_rna = self.bottleneck_list_r[i](x_rna)

            # rna
            # 自注意力机制与残差连接
            attn_output_r, _ = self.attention_list_r[i](x_rna, x_atac, x_atac)
            x_rna_ = self.norm_list1_r[i](x_rna + attn_output_r)
            # 前馈网络与残差连接
            ffn_output_r = self.ffn_list_r[i](x_rna_)
            x_rna_ = self.norm_list2_r[i](x_rna_ + ffn_output_r)

            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x_rna_ = self.dropout_list_r[i](x_rna_)

            # atac
            # 自注意力机制与残差连接
            attn_output_a, _ = self.attention_list_a[i](x_atac, x_rna, x_rna)
            x_atac_ = self.norm_list1_a[i](x_atac + attn_output_a)
            # 前馈网络与残差连接
            ffn_output_a = self.ffn_list_a[i](x_atac_)
            x_atac_ = self.norm_list2_a[i](x_atac_ + ffn_output_a)

            if i != len(self.norm_list1_a) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x_atac_ = self.dropout_list_a[i](x_atac_)
            # x_atac_ = F.sigmoid(x_atac_)

            x_rna, x_atac = x_rna_.clone(), x_atac_.clone()

        return x_rna, x_atac

class Core_integration_decoder_mlp(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            dropout_rate: float,
            noise_rate_r: float,
            noise_rate_a: float
    ):
        """

        """
        super(Core_integration_decoder_mlp, self).__init__()
        self.noise_dropout_r = nn.Dropout(noise_rate_r)
        self.noise_dropout_a = nn.Dropout(noise_rate_a)
        self.ffn_list_r = nn.ModuleList()
        self.ffn_list_a = nn.ModuleList()
        self.bottleneck_list_r = nn.ModuleList()
        self.bottleneck_list_a = nn.ModuleList()
        self.norm_list1_r = nn.ModuleList()
        self.norm_list1_a = nn.ModuleList()
        self.dropout_list_r = nn.ModuleList()
        self.dropout_list_a = nn.ModuleList()

        for i in range(len(dim_list)-1):
            self.ffn_list_r.append(
                nn.Sequential(
                    nn.Linear(dim_list[i+1], 4*dim_list[i+1]),
                    act_list[i],
                    nn.Linear(4*dim_list[i+1], dim_list[i+1])
                )
            )
            self.ffn_list_a.append(
                nn.Sequential(
                    nn.Linear(dim_list[i+1], 4 * dim_list[i+1]),
                    act_list[i],
                    nn.Linear(4 * dim_list[i+1], dim_list[i+1])
                )
            )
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
            self.norm_list1_r.append(nn.BatchNorm1d(dim_list[i+1]))
            self.norm_list1_a.append(nn.BatchNorm1d(dim_list[i+1]))
            self.dropout_list_r.append(nn.Dropout(dropout_rate))
            self.dropout_list_a.append(nn.Dropout(dropout_rate))

    def forward(self, x_rna, x_atac):
        x_rna = self.noise_dropout_r(x_rna)
        x_atac = self.noise_dropout_r(x_atac)
        for i in range(len(self.norm_list1_r)):
            # up-sample
            x_atac = self.bottleneck_list_a[i](x_atac)
            x_rna = self.bottleneck_list_r[i](x_rna)

            # rna
            # 前馈网络与残差连接
            ffn_output_r = self.ffn_list_r[i](x_rna)
            x_rna = self.norm_list1_r[i](x_rna + ffn_output_r)

            if i != len(self.norm_list1_r) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x_rna = self.dropout_list_r[i](x_rna)

            # atac
            # 前馈网络与残差连接
            ffn_output_a = self.ffn_list_a[i](x_atac)
            x_atac = self.norm_list1_a[i](x_atac + ffn_output_a)

            if i != len(self.norm_list1_a) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x_atac = self.dropout_list_a[i](x_atac)
            x_atac = F.sigmoid(x_atac)

        return x_rna, x_atac

class Core_attention_decoder_single(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            num_heads: int,
            dropout_rate: float,
            noise_rate: float,
            is_RNA: bool=True
    ):
        """

        """
        super(Core_attention_decoder_single, self).__init__()
        self.noise_dropout = nn.Dropout(noise_rate)
        self.attention_list = nn.ModuleList()
        self.ffn_list = nn.ModuleList()
        self.bottleneck_list = nn.ModuleList()
        self.norm_list1 = nn.ModuleList()
        self.norm_list2 = nn.ModuleList()
        self.dropout_list = nn.ModuleList()
        self.is_RNA = is_RNA

        for i in range(len(dim_list)-1):
            self.ffn_list.append(
                nn.Sequential(
                    nn.Linear(dim_list[i+1], 4*dim_list[i+1]),
                    act_list[i],
                    nn.Linear(4*dim_list[i+1], dim_list[i+1])
                )
            )
            self.bottleneck_list.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], dim_list[i+1]),
                    act_list[i],
                )
            )
            self.attention_list.append(
                nn.MultiheadAttention(embed_dim=dim_list[i+1], num_heads=num_heads, dropout=dropout_rate, batch_first=True)
            )
            self.norm_list1.append(nn.BatchNorm1d(dim_list[i+1]))
            self.norm_list2.append(nn.BatchNorm1d(dim_list[i+1]))
            self.dropout_list.append(nn.Dropout(dropout_rate))

    def forward(self, x):
        x = self.noise_dropout(x)
        for i in range(len(self.norm_list1)):
            x = self.bottleneck_list[i](x)
            # 自注意力机制与残差连接
            attn_output, _ = self.attention_list[i](x, x, x)
            x = self.norm_list1[i](x + attn_output)
            # 前馈网络与残差连接
            ffn_output = self.ffn_list[i](x)
            x = self.norm_list2[i](x + ffn_output)

            if i != len(self.norm_list1) - 1:
                """ don't use dropout for output to avoid loss calculate break down """
                x = self.dropout_list[i](x)
            elif not self.is_RNA:
                x = F.sigmoid(x)

        return x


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

class NetBlock_mask_attention_aux_1(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            dropout_rate: float,
            noise_rate: float,
            is_encoder: bool=True
    ):
        """
        MLP layers.
        """
        super(NetBlock_mask_attention_aux_1, self).__init__()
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

class NetBlock_mask_attention_aux_2(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            dropout_rate: float,
            noise_rate: float,
            is_encoder: bool=True
    ):
        """
        MLP layers.
        """
        super(NetBlock_mask_attention_aux_2, self).__init__()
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

class NetBlock_mask_attention_aux_3(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            dropout_rate: float,
            noise_rate: float,
            is_encoder: bool=True
    ):
        """
        MLP layers.
        based on NetBlock_mask_attention
        """
        super(NetBlock_mask_attention_aux_3, self).__init__()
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
            if i == len(mask_attn_dim)-2:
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
        # if self.is_encoder:
        #     x = F.softmax(x, dim=1)
        return x

class NetBlock_mask_attention(nn.Module):
    def __init__(
            self,
            dim_list: list,
            act_list: list,
            dropout_rate: float,
            noise_rate: float,
            is_encoder: bool=True
    ):
        """
        MLP layers.
        """
        super(NetBlock_mask_attention, self).__init__()
        self.noise_dropout = nn.Dropout(noise_rate)
        self.linear_list = nn.ModuleList()
        self.bn_list = nn.ModuleList()
        self.activation_list = nn.ModuleList()
        self.dropout_list = nn.ModuleList()
        self.mask_attention_list = nn.ModuleList()
        if is_encoder:
            mask_attn_dim = [dim_list[0], 4*dim_list[-1], 4*dim_list[-1], dim_list[-1]]
        else:
            mask_attn_dim = [dim_list[0], 4*dim_list[0], 4*dim_list[0], dim_list[-1]]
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
        if self.is_encoder:
            x = F.softmax(x, dim=1)
        return x


class Resampler(nn.Module):
    def __init__(
            self,
            input_dim: int,
            embed_dim: int,
    ):
        """
        VAE resample.
        """

        super(Resampler, self).__init__()

        self.encoder_l_mu = nn.Linear(input_dim, embed_dim)
        nn.init.xavier_uniform_(self.encoder_l_mu.weight)
        self.encoder_bn_mu = nn.BatchNorm1d(embed_dim)
        self.encoder_act_mu = nn.LeakyReLU()

        self.encoder_l_d = nn.Linear(input_dim, embed_dim)
        nn.init.xavier_uniform_(self.encoder_l_d.weight)
        self.encoder_bn_d = nn.BatchNorm1d(embed_dim)
        self.encoder_act_d = nn.LeakyReLU()

    def reparameterize(self, mu, sigma):
        sigma = torch.exp(sigma / 2)
        eps = torch.randn_like(sigma)
        return mu + eps * sigma

    def forward(self, x, forward_type):

        latent_layer_mu = self.encoder_act_mu(self.encoder_bn_mu(self.encoder_l_mu(x)))
        latent_layer_d = self.encoder_act_d(self.encoder_bn_d(self.encoder_l_d(x)))

        if forward_type == 'test':
            latent_layer = latent_layer_mu
        elif forward_type == 'train':
            latent_layer = self.reparameterize(latent_layer_mu, latent_layer_d)

        return latent_layer, latent_layer_mu, latent_layer_d


class Prediction(nn.Module):
    """Dual prediction module that projects features from corresponding latent space."""

    def __init__(self,
                 prediction_dim,
                 activation='leakyrelu',
                 batchnorm=True):
        """Constructor.

        Args:
          prediction_dim: Should be a list of ints, hidden sizes of
            prediction network, the last element is the size of the latent representation of autoencoder.
          activation: Including "sigmoid", "tanh", "relu", "leakyrelu". We recommend to
            simply choose relu.
          batchnorm: if provided should be a bool type. It provided whether to use the
            batchnorm in autoencoders.
        """
        super(Prediction, self).__init__()

        self._depth = len(prediction_dim) - 1
        self._activation = activation
        self._prediction_dim = prediction_dim

        encoder_layers = []
        for i in range(self._depth):
            encoder_layers.append(
                nn.Linear(self._prediction_dim[i], self._prediction_dim[i + 1]))
            if batchnorm:
                encoder_layers.append(nn.BatchNorm1d(self._prediction_dim[i + 1]))
            if self._activation == 'sigmoid':
                encoder_layers.append(nn.Sigmoid())
            elif self._activation == 'leakyrelu':
                encoder_layers.append(nn.LeakyReLU())  # nn.LeakyReLU(0.2, inplace=True)
            elif self._activation == 'tanh':
                encoder_layers.append(nn.Tanh())
            elif self._activation == 'relu':
                encoder_layers.append(nn.ReLU())
            else:
                raise ValueError('Unknown activation type %s' % self._activation)
        self._encoder = nn.Sequential(*encoder_layers)

        decoder_layers = []
        for i in range(self._depth, 0, -1):
            decoder_layers.append(
                nn.Linear(self._prediction_dim[i], self._prediction_dim[i - 1]))
            # if i > 1:
            if batchnorm:
                decoder_layers.append(nn.BatchNorm1d(self._prediction_dim[i - 1]))

            if self._activation == 'sigmoid':
                decoder_layers.append(nn.Sigmoid())
            elif self._activation == 'leakyrelu':
                decoder_layers.append(nn.LeakyReLU())  # nn.LeakyReLU(0.2, inplace=True)
            elif self._activation == 'tanh':
                decoder_layers.append(nn.Tanh())
            elif self._activation == 'relu':
                decoder_layers.append(nn.ReLU())
            else:
                raise ValueError('Unknown activation type %s' % self._activation)
        # decoder_layers.append(nn.Softmax(dim=1))
        self._decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        """Data recovery by prediction.

            Args:
              x: [num, feat_dim] float tensor.

            Returns:
              latent: [num, latent_dim] float tensor.
              output:  [num, feat_dim] float tensor, recovered data.
        """
        latent = self._encoder(x)
        output = self._decoder(latent)
        return output, latent
