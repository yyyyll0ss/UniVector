import copy
import os
from typing import Optional, List
import math

import torch
import torch.nn.functional as F
from torch import nn, Tensor

from util.misc import inverse_sigmoid
from .ops.modules import MSDeformAttn

from .utils import sigmoid_focal_loss, MLP, _get_activation_fn, gen_sineembed_for_position


class DeformableTransformerEncoderLayer(nn.Module):
    def __init__(self,
                 d_model=256, d_ffn=1024,
                 dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_points=4,
                 ):
        super().__init__()

        # self attention
        self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation, d_model=d_ffn)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, src):
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src

    def forward(self, src, pos, reference_points, spatial_shapes, level_start_index, key_padding_mask=None):
        src2 = self.self_attn(self.with_pos_embed(src, pos), reference_points, src, spatial_shapes, level_start_index, key_padding_mask)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src = self.forward_ffn(src)


        return src


class DeformableTransformerDecoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024,
                 dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_points=4,
                 decoder_sa_type='ca',
                 module_seq=['sa', 'ca', 'ffn'],
                 ):
        super().__init__()
        self.module_seq = module_seq
        assert sorted(module_seq) == ['ca', 'ffn', 'sa']

        # cross attention
        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation, d_model=d_ffn, batch_dim=1)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

        self.key_aware_proj = None
        self.decoder_sa_type = decoder_sa_type
        assert decoder_sa_type in ['sa']


    def rm_self_attn_modules(self):
        self.self_attn = None
        self.dropout2 = None
        self.norm2 = None


    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)
        return tgt


    def forward(self, 
                # for tgt
                tgt: Optional[Tensor],  # nq, bs, d_model
                tgt_query_pos: Optional[Tensor] = None, # pos for query. MLP(Sine(pos))
                tgt_query_sine_embed: Optional[Tensor] = None, # pos for query. Sine(pos)
                tgt_key_padding_mask: Optional[Tensor] = None,
                tgt_reference_points: Optional[Tensor] = None, # nq, bs, 4

                # for memory
                memory: Optional[Tensor] = None, # hw, bs, d_model
                memory_key_padding_mask: Optional[Tensor] = None,
                memory_level_start_index: Optional[Tensor] = None, # num_levels
                memory_spatial_shapes: Optional[Tensor] = None, # bs, num_levels, 2
                memory_pos: Optional[Tensor] = None, # pos for memory

                # sa
                self_attn_mask: Optional[Tensor] = None, # mask used for self-attention
                cross_attn_mask: Optional[Tensor] = None, # mask used for cross-attention

            ):
        """
        Input:
            - tgt/tgt_query_pos: nq, bs, d_model
            - 
        """
        assert cross_attn_mask is None

        if self.self_attn is not None:
            q = k = self.with_pos_embed(tgt, tgt_query_pos)
            tgt2 = self.self_attn(q, k, tgt, attn_mask=self_attn_mask)[0]
            tgt = tgt + self.dropout2(tgt2)
            tgt = self.norm2(tgt)

        tgt2 = self.cross_attn(self.with_pos_embed(tgt, tgt_query_pos).transpose(0, 1),
                               tgt_reference_points.transpose(0, 1).contiguous(),
                               memory.transpose(0, 1), memory_spatial_shapes, memory_level_start_index, memory_key_padding_mask).transpose(0, 1)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # ffn
        tgt = self.forward_ffn(tgt)

        return tgt

class DeformableTransformerDecoderLayer_enhanced(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024,
                 dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_points=4,
                 decoder_sa_type='ca',
                 module_seq=['sa', 'ca', 'ffn'],
                 effect_num_dn=100,
                 num_group=50,
                 num_kpt=40,
                 use_i2p_mixer=False):
        super().__init__()
        self.module_seq = module_seq
        assert sorted(module_seq) == ['ca', 'ffn', 'sa']

        # cross attention
        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # fuse
        # self.fuse = nn.Linear(2*d_model, d_model)
        # self.dropout_f = nn.Dropout(dropout)
        # self.norm_f = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation, d_model=d_ffn, batch_dim=1)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

        # The released SceneCAD/Structured3D checkpoints use this mixer, while
        # the other released checkpoints do not contain its parameters.
        self.use_i2p_mixer = use_i2p_mixer
        if self.use_i2p_mixer:
            self.effect_num_dn = effect_num_dn
            self.num_group = num_group
            self.num_kpt = num_kpt
            self.I2P_mlp = MLP_no_bias(
                d_model * (self.num_kpt + 1),
                d_model,
                d_model * self.num_kpt,
                3,
            )
            self.fuse_linear = nn.Linear(d_model, d_model)
            self.fuse_norm = nn.LayerNorm(d_model)
            self.fuse_dropout = nn.Dropout(dropout)
            self.kpt_index = [
                x
                for x in range(self.num_group * (self.num_kpt + 1))
                if x % (self.num_kpt + 1) != 0
            ]


        self.key_aware_proj = None
        self.decoder_sa_type = decoder_sa_type
        assert decoder_sa_type in ['sa']

    def rm_self_attn_modules(self):
        self.self_attn = None
        self.dropout2 = None
        self.norm2 = None


    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    # def channel_fuse(self, tgt):
    #     # get param
    #     q_n, b, dim = tgt.shape
    #     effect_num_dn = self.effect_num_dn
    #     if q_n == self.num_group * (self.num_kpt + 1):
    #         effect_num_dn = 0
    #     # split ins and kpt
    #     output_dn = tgt[:effect_num_dn]
    #     output_ins = tgt[effect_num_dn:][0::(self.num_kpt + 1)].permute(1, 0, 2)
    #     output_kpt_flatten = tgt[effect_num_dn:].index_select(0, torch.tensor(self.kpt_index, device=tgt.device))
    #     output_kpt = output_kpt_flatten.view(self.num_group, self.num_kpt, b, dim).permute(2, 0, 1, 3)
    #     # output_ins_kpt = tgt[effect_num_dn:].view(self.num_group, self.num_kpt + 1, b, dim).permute(2, 0, 1, 3)
    #     # enhance
    #     output_ins_ = output_ins.unsqueeze(2).repeat(1, 1, self.num_kpt, 1)
    #     output_fused = self.fuse(torch.cat([output_ins_, output_kpt], dim=-1))
    #     kpt_delta = self.dropout_f(self.norm_f(output_fused))
    #     ins_delta = kpt_delta.mean(2)
    #
    #     output_ins = output_ins + ins_delta
    #     output_kpt = output_kpt + kpt_delta
    #     # merge ins and kpt
    #     output_ins = output_ins.permute(1, 0, 2)
    #     output_kpt = output_kpt.permute(1, 2, 0, 3)
    #     new_tgt_norm = torch.cat((output_ins.unsqueeze(1), output_kpt.view(-1, self.num_kpt, b, dim)), dim=1).flatten(0, 1)
    #     new_tgt = torch.cat((output_dn, new_tgt_norm), dim=0)
    #
    #     return new_tgt

    def instance_geometry_enhanced(self, tgt):
        # get param
        q_n, b, dim = tgt.shape
        effect_num_dn = self.effect_num_dn
        if q_n == self.num_group * (self.num_kpt + 1):
            effect_num_dn = 0
        # split ins and kpt
        output_dn = tgt[:effect_num_dn]
        output_ins = tgt[effect_num_dn:][0::(self.num_kpt + 1)].permute(1, 0, 2)
        output_kpt_flatten = tgt[effect_num_dn:].index_select(0, torch.tensor(self.kpt_index, device=tgt.device))
        output_kpt = output_kpt_flatten.view(self.num_group, self.num_kpt, b, dim).permute(2, 0, 1, 3)
        output_ins_kpt = tgt[effect_num_dn:].view(self.num_group, self.num_kpt + 1, b, dim).permute(2, 0, 1, 3)
        # enhance
        b, n, m, dim = output_kpt.shape
        output_ins_kpt_flatten = output_ins_kpt.flatten(-2, -1)
        I2P_delta = self.I2P_mlp(output_ins_kpt_flatten).view(b, n, m, dim)
        kpt_enhanced = self.fuse_dropout(self.fuse_norm(self.fuse_linear(I2P_delta + output_kpt)))

        # merge ins and kpt
        output_ins = output_ins.permute(1, 0, 2)
        kpt_enhanced = kpt_enhanced.permute(1, 2, 0, 3)
        new_tgt_norm = torch.cat((output_ins.unsqueeze(1), kpt_enhanced.view(-1, self.num_kpt, b, dim)), dim=1).flatten(0, 1)
        new_tgt = torch.cat((output_dn, new_tgt_norm), dim=0)

        return new_tgt

    def forward(self,
                # for tgt
                tgt: Optional[Tensor],  # nq, bs, d_model
                tgt_query_pos: Optional[Tensor] = None, # pos for query. MLP(Sine(pos))
                tgt_query_sine_embed: Optional[Tensor] = None, # pos for query. Sine(pos)
                tgt_key_padding_mask: Optional[Tensor] = None,
                tgt_reference_points: Optional[Tensor] = None, # nq, bs, 4

                # for memory
                memory: Optional[Tensor] = None, # hw, bs, d_model
                memory_key_padding_mask: Optional[Tensor] = None,
                memory_level_start_index: Optional[Tensor] = None, # num_levels
                memory_spatial_shapes: Optional[Tensor] = None, # bs, num_levels, 2
                memory_pos: Optional[Tensor] = None, # pos for memory

                # sa
                self_attn_mask: Optional[Tensor] = None, # mask used for self-attention
                cross_attn_mask: Optional[Tensor] = None, # mask used for cross-attention

            ):
        """
        Input:
            - tgt/tgt_query_pos: nq, bs, d_model
            -
        """
        assert cross_attn_mask is None

        if self.self_attn is not None:
            q = k = self.with_pos_embed(tgt, tgt_query_pos)
            tgt2 = self.self_attn(q, k, tgt, attn_mask=self_attn_mask)[0]
            tgt = tgt + self.dropout2(tgt2)
            tgt = self.norm2(tgt)

        tgt2 = self.cross_attn(self.with_pos_embed(tgt, tgt_query_pos).transpose(0, 1),
                               tgt_reference_points.transpose(0, 1).contiguous(),
                               memory.transpose(0, 1), memory_spatial_shapes, memory_level_start_index, memory_key_padding_mask).transpose(0, 1)

        if self.use_i2p_mixer:
            tgt2 = self.instance_geometry_enhanced(tgt2)

        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        tgt = self.forward_ffn(tgt)

        return tgt

class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

class MLP_no_bias(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k, bias=False) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

