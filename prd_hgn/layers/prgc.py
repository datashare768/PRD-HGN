import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadCrossAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 8,
        head_dim: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.scale = 1.0 / math.sqrt(head_dim)

        self.q_proj = nn.Linear(embed_dim, self.inner_dim)
        self.k_proj = nn.Linear(embed_dim, self.inner_dim)
        self.v_proj = nn.Linear(embed_dim, self.inner_dim)
        self.out_proj = nn.Linear(self.inner_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = query.shape
        k_len = key.shape[1]

        q = self.q_proj(query).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(F.softmax(scores, dim=-1))

        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(bsz, q_len, self.inner_dim)
        return self.out_proj(context)


class PatternReferenceCalibration(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 64,
        num_heads: int = 8,
        head_dim: int = 8,
        dropout: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.eps = eps

        self.ref_adapt_mha = MultiHeadCrossAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout=dropout,
        )
        self.gamma_logit = nn.Parameter(torch.zeros(1))

        self.calib_mha = MultiHeadCrossAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout=dropout,
        )
        self.gate_proj = nn.Linear(2 * hidden_dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        global_ref: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, num_nodes, dim, seq_len = x.shape
        num_ref = global_ref.shape[0]

        x_bar = x.mean(dim=-1)
        l0_batch = global_ref.unsqueeze(0).expand(bsz, num_ref, dim)
        ref_delta = self.ref_adapt_mha(l0_batch, x_bar, x_bar)
        local_ref = l0_batch + torch.sigmoid(self.gamma_logit) * ref_delta

        x_bt = x.permute(0, 3, 1, 2).reshape(bsz * seq_len, num_nodes, dim)
        local_ref_bt = (
            local_ref.unsqueeze(1)
            .expand(bsz, seq_len, num_ref, dim)
            .reshape(bsz * seq_len, num_ref, dim)
        )
        z_bt = self.calib_mha(x_bt, local_ref_bt, local_ref_bt)

        gate = torch.sigmoid(self.gate_proj(torch.cat([x_bt, z_bt], dim=-1)))
        x_tilde_bt = x_bt + gate * z_bt

        x_tilde = (
            x_tilde_bt.reshape(bsz, seq_len, num_nodes, dim)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        x_tilde_bar = x_tilde.mean(dim=-1)

        x_norm = F.normalize(x_tilde_bar, p=2, dim=-1, eps=self.eps)
        ref_norm = F.normalize(local_ref, p=2, dim=-1, eps=self.eps)
        cos_sim = torch.bmm(x_norm, ref_norm.transpose(1, 2))
        node_importance = torch.sigmoid(cos_sim.max(dim=-1).values)

        return x_tilde, x_tilde_bar, local_ref, node_importance
