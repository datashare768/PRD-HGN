from typing import Optional, Tuple

import torch
import torch.nn as nn

from .config import PRDHGNConfig
from .layers import (
    CrossHypergraphFusion,
    GateTCN,
    PatternClusteringHypergraphConv,
    PatternReferenceCalibration,
    TopologicalDualHypergraphConv,
)


class DualHypergraphSTBlock(nn.Module):
    def __init__(self, config: PRDHGNConfig, dilation: int = 1) -> None:
        super().__init__()
        d = config.hidden_dim

        self.gate_tcn = GateTCN(
            hidden_dim=d,
            kernel_size=config.tcn_kernel_size,
            dilation=dilation,
            dropout=config.dropout,
        )
        self.tdh_conv = TopologicalDualHypergraphConv(
            hidden_dim=d,
            out_dim=d,
            edge_attr_dim=config.edge_attr_dim,
            edge_mlp_dim=config.tdh_edge_mlp_dim,
            weight_mlp_dim=config.tdh_weight_mlp_dim,
            dropout=config.dropout,
            eps=config.eps,
        )
        self.pch_conv = PatternClusteringHypergraphConv(
            hidden_dim=d,
            proj_dim=config.branch_proj_dim,
            num_prototypes=config.num_prototypes,
            descriptor_dim=config.descriptor_dim,
            tau=config.pch_tau,
            tau_s=config.pch_tau_s,
            dropout=config.dropout,
            eps=config.eps,
        )
        self.chf = CrossHypergraphFusion(
            hidden_dim=d,
            gate_mlp_dim=config.chf_gate_mlp_dim,
            dropout=config.dropout,
        )
        self.skip_proj = nn.Conv2d(d, d, kernel_size=(1, 1))

    def forward(
        self,
        x: torch.Tensor,
        prgc: PatternReferenceCalibration,
        global_ref: torch.Tensor,
        prototypes: torch.Tensor,
        strength_param: torch.Tensor,
        scope_param: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        h_edge_idx: torch.Tensor,
        h_node_idx: torch.Tensor,
        d_e_inv: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_in = x
        h = self.gate_tcn(x)

        x_tilde, x_tilde_bar, local_ref, node_importance = prgc(h, global_ref)

        x_tdh = self.tdh_conv(
            x_tilde_bar=x_tilde_bar,
            src_idx=src_idx,
            dst_idx=dst_idx,
            h_edge_idx=h_edge_idx,
            h_node_idx=h_node_idx,
            d_e_inv=d_e_inv,
            edge_attr=edge_attr,
        )
        x_pch = self.pch_conv(
            x_tilde=x_tilde,
            x_tilde_bar=x_tilde_bar,
            node_importance=node_importance,
            prototypes=prototypes,
            strength_param=strength_param,
            scope_param=scope_param,
        )
        x_fuse = self.chf(
            x_tilde=x_tilde,
            x_tilde_bar=x_tilde_bar,
            x_tdh=x_tdh,
            x_pch=x_pch,
            local_ref=local_ref,
        )

        x_out = x_in + self.gate_tcn(x_fuse)
        skip_out = self.skip_proj(x_out.permute(0, 2, 1, 3)).permute(0, 2, 1, 3).contiguous()
        return x_out, skip_out
