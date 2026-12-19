import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from layers.RevIN import RevIN
from layers.masked_attention import Encoder, EncoderLayer, FullAttention, AttentionLayer
from einops import rearrange

class GeometricGraphLearning(nn.Module):
    def __init__(self, num_nodes, k_neighbors=10, embed_dim=16, alpha=3.0):
        super(GeometricGraphLearning, self).__init__()
        self.k = k_neighbors
        self.alpha = alpha
        self.node_vec1 = nn.Parameter(torch.randn(num_nodes, embed_dim), requires_grad=True)
        self.node_vec2 = nn.Parameter(torch.randn(num_nodes, embed_dim), requires_grad=True)
        nn.init.orthogonal_(self.node_vec1)
        nn.init.orthogonal_(self.node_vec2)

    def forward(self):
        node_vec1_norm = F.normalize(self.node_vec1, p=2, dim=-1) # 7 16
        node_vec2_norm = F.normalize(self.node_vec2, p=2, dim=-1) # 7 16
        adj = torch.mm(node_vec1_norm, node_vec2_norm.transpose(0, 1)) # 7 7
        adj = torch.tanh(self.alpha * adj)
        mask = torch.zeros_like(adj)
        topk_values, topk_indices = torch.topk(adj, self.k, dim=-1)
        mask.scatter_(-1, topk_indices, topk_values) # 7 7
        adj = F.softmax(mask, dim=-1)
        return adj.unsqueeze(0).unsqueeze(1)


class ComplexReLU(nn.Module):
    def forward(self, x):
        real = torch.relu(x.real)
        imag = torch.relu(x.imag)
        return torch.complex(real, imag)


class ComplexDropout(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super(ComplexDropout, self).__init__()
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x):
        real = self.dropout(x.real)
        imag = self.dropout(x.imag)
        return torch.complex(real, imag)


class Block(nn.Module):
    def __init__(self, seq_len, pred_len, enc_in, dropout):
        super(Block, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = enc_in
        self.length_ratio = (self.seq_len + self.pred_len) / self.seq_len
        self.dominance_freq = int(self.seq_len / 2 + 1)
        self.pre_freq = int((self.seq_len + self.pred_len) / 2 + 1)
        self.freq_upsampler = nn.Linear(self.dominance_freq, self.pre_freq).to(torch.cfloat)
        self.freq_upsampler1 = nn.Linear(self.pre_freq, self.pre_freq).to(torch.cfloat)
        self.dropout_rate = dropout
        self.complex_relu = ComplexReLU()
        self.complex_dropout = ComplexDropout(dropout_rate=self.dropout_rate)
        self.weight_net2 = nn.Sequential(
            nn.Linear(self.dominance_freq, self.pre_freq // 2),
            nn.LayerNorm(self.pre_freq // 2),
            nn.ReLU(True),
            nn.Linear(self.pre_freq // 2, self.pre_freq),
            nn.Sigmoid()
        )

    def forward(self, x):
        x_mean = torch.mean(x, dim=1, keepdim=True)
        x = x - x_mean
        x_var = torch.var(x, dim=1, keepdim=True) + 1e-5
        x = x / torch.sqrt(x_var)
        spec_x = torch.fft.rfft(x, dim=1)
        spec_x_up = self.freq_upsampler(spec_x.permute(0, 2, 1)).permute(0, 2, 1)
        spec_x_up = self.complex_relu(spec_x_up)
        spec_x_up = self.complex_dropout(spec_x_up)
        spec_x_up = self.freq_upsampler1(spec_x_up.permute(0, 2, 1)).permute(0, 2, 1)
        dynamic_weights = self.weight_net2(spec_x.real.permute(0, 2, 1)).permute(0, 2, 1)
        spec_x_up = spec_x_up * dynamic_weights
        x_up = torch.fft.irfft(spec_x_up, n=self.seq_len + self.pred_len, dim=1)
        x_up = x_up * self.length_ratio
        x_up = (x_up) * torch.sqrt(x_var) + x_mean
        return x_up


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        super(LayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(hidden_size))
        self.beta = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.gamma * x + self.beta


class TVLayer(nn.Module):
    def __init__(self, args):
        super(TVLayer, self).__init__()
        self.args = args
        self.M = args.M
        self.K = args.seq_len // 2
        self.out_dropout = nn.Dropout(args.dropout)
        self.relu = nn.ReLU()
        self.LayerNorm = nn.LayerNorm(args.seq_len, eps=1e-12)
        self.seq_len = self.args.seq_len
        self.pad_seq_len = self.seq_len + self.K - 1
        if self.M > 0:
            self.basis = nn.Parameter(torch.randn(self.M, self.K + 1, 2, dtype=torch.float32) * 0.02)
            self.c_t = nn.Parameter(torch.randn(self.pad_seq_len, self.M, dtype=torch.float32) * 0.02)
        else:
            raise ValueError("args.M must be > 0")
        self.func_H = None
        self.gft, self.igft, self.L = None, None, None
        self.register_load_state_dict_post_hook(self._clear_filter_cache)

    @staticmethod
    def _clear_filter_cache(module, incompatible_keys):
        module.func_H = None

    def adjacency_matrix(self):
        A = torch.zeros((self.pad_seq_len, self.pad_seq_len), device=self.args.device)
        A[0, -1] = 1
        A[1:, :-1].fill_diagonal_(1)
        return A

    def tranform_matrix(self):
        A = self.adjacency_matrix()
        lmd, igft_matrix = torch.linalg.eig(A)
        L = torch.stack([lmd ** i for i in range(self.K + 1)], dim=1)
        return torch.linalg.inv(igft_matrix), igft_matrix, L

    def pad_tensor(self, tensor):
        pad_item = torch.zeros_like(tensor[:, :self.K - 1, :])
        return torch.cat([tensor, pad_item], axis=1)

    def calculate_func_H(self):
        B = torch.view_as_complex(self.basis)
        H = self.c_t.to(torch.complex64) @ (B / torch.norm(B, p=2, dim=1, keepdim=True))
        L = self.L
        F = self.igft * (H @ L.T)
        func_H = F @ self.gft
        self.func_H = torch.real(func_H)

    def forward(self, input_tensor, inference=0):
        if self.gft is None:
            self.args.device = input_tensor.device
            self.gft, self.igft, self.L = self.tranform_matrix()
        _, seq_len, _ = input_tensor.shape
        padded_tensor = self.pad_tensor(input_tensor)
        if inference:
            if self.func_H is None:
                self.calculate_func_H()
            x = self.func_H @ padded_tensor
        else:
            self.func_H = None
            x_tilde = self.gft @ padded_tensor.to(torch.complex64)
            B = torch.view_as_complex(self.basis)
            B_normalized = B / torch.norm(B, p=2, dim=1, keepdim=True)
            H = self.c_t.to(torch.complex64) @ B_normalized
            L_complex = self.L
            HLT = H @ L_complex.T
            F = self.igft * HLT
            x = F @ x_tilde
            x = torch.real(x)
        x = x[:, :seq_len, :]
        hidden_states = self.out_dropout(self.relu(x))
        hidden_states = hidden_states + input_tensor
        hidden_states = self.LayerNorm(hidden_states.permute(0, 2, 1)).permute(0, 2, 1)
        return hidden_states


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.data = configs.model_id
        self.training = configs.is_training
        self.k_neighbors = configs.k_neighbors
        self.n_vars = configs.enc_in
        self.num_hidden_layers = configs.num_hidden_layers
        self.revin_layer = RevIN(configs.enc_in, affine=True, subtract_last=False)
        block = TVLayer(configs)
        self.blocks = nn.ModuleList([copy.deepcopy(block) for _ in range(self.num_hidden_layers)])
        self.num_blocks = configs.num_blocks
        self.dropout = configs.dropout
        self.blocks_head = nn.ModuleList([
            Block(self.seq_len, self.pred_len, configs.enc_in, self.dropout)
            for _ in range(self.num_blocks)
        ])
        self.embed_size = self.seq_len
        self.hidden_size = configs.hidden_size
        self.fc = nn.Sequential(
            nn.Linear(self.embed_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.pred_len)
        )
        self.fcc = nn.Sequential(
            nn.Linear(self.seq_len, configs.d_model),
        )
        self.fcc_back = nn.Sequential(
            nn.Linear(configs.d_model, self.seq_len),
        )
        self.graph_learning = GeometricGraphLearning(
            num_nodes=configs.enc_in,
            k_neighbors=getattr(configs, 'k_neighbors', self.k_neighbors),
            embed_dim=16
        )
        self.decoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            True,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=configs.output_attention,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

    def _orthogonal_regularization(self, B, weight=1.0):
        B_real = B[:, :, 0]
        B_imag = B[:, :, 1]

        def ortho_loss(matrix):
            matrix = F.normalize(matrix, p=2, dim=1)
            gram = matrix @ matrix.T
            I = torch.eye(matrix.size(0), device=matrix.device, dtype=matrix.dtype)
            return ((gram - I) ** 2).sum()

        loss_real = ortho_loss(B_real)
        loss_imag = ortho_loss(B_imag)
        return weight * (loss_real + loss_imag)

    def orthogonal_regularization(self, weight=1.0):
        total_reg_loss = 0.0
        for block in self.blocks:
            basis = block.basis
            total_reg_loss += self._orthogonal_regularization(basis, weight=weight)
        return total_reg_loss

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        z = x
        z = self.revin_layer(z, 'norm')
        x_norm = x = z
        x_feat = x.permute(0, 2, 1)
        x_nv_input = x_feat.permute(0, 2, 1)
        x_out = x_nv_input

        for i, block in enumerate(self.blocks):
            x_out = block(x_out, inference=not self.training)

        x_out = rearrange(x_out, 'b l n -> b n l')
        x_out = self.fcc(x_out)
        if self.n_vars > 1:
            channel_corre_matrix = self.graph_learning()
            output, _ = self.decoder(x=x_out, attn_mask=channel_corre_matrix)
        else:
            output = x_out
        output = self.fcc_back(output)
        output = rearrange(output, 'b n l -> b l n')
        x_nv_output = output + x_norm
        head_input = x_nv_output
        residual = head_input
        x_for_residual = head_input
        total_prediction = torch.zeros(x.shape[0], self.pred_len, x.shape[2]).to(device=x.device)
        for i, block_head in enumerate(self.blocks_head):
            prediction = block_head(residual)
            if i == 0:
                residual = x_for_residual - prediction[:, :self.seq_len]
            else:
                residual = residual - prediction[:, :self.seq_len]
            total_prediction += prediction[:, self.seq_len:self.pred_len + self.seq_len]
        x = total_prediction
        z = x
        z = self.revin_layer(z, 'denorm')
        x = z
        return x
