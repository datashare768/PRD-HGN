import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossHypergraphFusion(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 64,
        gate_mlp_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.scale = 1.0 / math.sqrt(hidden_dim)

        self.mlp_f = nn.Sequential(
            nn.Linear(4 * hidden_dim, gate_mlp_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gate_mlp_dim, 1),
        )

    def forward(
        self,
        x_tilde: torch.Tensor,
        x_tilde_bar: torch.Tensor,
        x_tdh: torch.Tensor,
        x_pch: torch.Tensor,
        local_ref: torch.Tensor,
    ) -> torch.Tensor:
        attn_logits = torch.bmm(x_tilde_bar, local_ref.transpose(1, 2)) * self.scale
        attn_weights = F.softmax(attn_logits, dim=-1)
        r = torch.bmm(attn_weights, local_ref)

        gate_in = torch.cat([x_tilde_bar, x_tdh, x_pch, r], dim=-1)
        gate = torch.sigmoid(self.mlp_f(gate_in))
        fused_spatial = gate * x_tdh + (1.0 - gate) * x_pch
        return x_tilde + fused_spatial.unsqueeze(-1)
