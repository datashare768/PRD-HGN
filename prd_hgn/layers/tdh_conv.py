from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopologicalDualHypergraphConv(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 64,
        out_dim: Optional[int] = None,
        edge_attr_dim: int = 1,
        edge_mlp_dim: int = 16,
        weight_mlp_dim: int = 16,
        dropout: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim if out_dim is not None else hidden_dim
        self.edge_attr_dim = edge_attr_dim
        self.eps = eps

        edge_in_dim = 2 * hidden_dim + edge_attr_dim
        self.mlp_edge = nn.Sequential(
            nn.Linear(edge_in_dim, edge_mlp_dim),
            nn.ReLU(),
            nn.Linear(edge_mlp_dim, hidden_dim),
        )
        self.mlp_w = nn.Sequential(
            nn.Linear(hidden_dim, weight_mlp_dim),
            nn.ReLU(),
            nn.Linear(weight_mlp_dim, 1),
        )
        self.hgcn_proj = nn.Linear(hidden_dim, self.out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x_tilde_bar: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        h_edge_idx: torch.Tensor,
        h_node_idx: torch.Tensor,
        d_e_inv: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, num_nodes, dim = x_tilde_bar.shape
        num_edges = src_idx.shape[0]

        if num_edges == 0:
            return torch.zeros(
                (bsz, num_nodes, self.out_dim),
                device=x_tilde_bar.device,
                dtype=x_tilde_bar.dtype,
            )

        x_src = x_tilde_bar[:, src_idx, :]
        x_dst = x_tilde_bar[:, dst_idx, :]
        if self.edge_attr_dim > 0:
            if (
                edge_attr is not None
                and edge_attr.shape[0] == num_edges
                and edge_attr.shape[-1] == self.edge_attr_dim
            ):
                attr_b = edge_attr.to(device=x_tilde_bar.device, dtype=x_tilde_bar.dtype).unsqueeze(0).expand(bsz, -1, -1)
            else:
                attr_b = torch.zeros(
                    (bsz, num_edges, self.edge_attr_dim),
                    device=x_tilde_bar.device,
                    dtype=x_tilde_bar.dtype,
                )
            edge_in = torch.cat([x_src, x_dst, attr_b], dim=-1)
        else:
            edge_in = torch.cat([x_src, x_dst], dim=-1)
        x_d = self.mlp_edge(edge_in)

        w_d = F.softplus(self.mlp_w(x_tilde_bar).squeeze(-1))

        d_v = torch.zeros((bsz, num_edges), device=w_d.device, dtype=w_d.dtype)
        d_v = d_v.index_add(1, h_edge_idx, w_d[:, h_node_idx])
        d_v_inv_sqrt = d_v.clamp(min=self.eps).rsqrt()

        h = x_d.to(dtype=d_v_inv_sqrt.dtype) * d_v_inv_sqrt.unsqueeze(-1)

        node_msg = torch.zeros(
            (bsz, num_nodes, dim),
            device=h.device,
            dtype=h.dtype,
        )
        node_msg = node_msg.index_add(1, h_node_idx, h[:, h_edge_idx, :])
        d_e_inv_cast = d_e_inv.to(device=w_d.device, dtype=w_d.dtype)
        node_msg = node_msg * (w_d * d_e_inv_cast.unsqueeze(0)).unsqueeze(-1)

        edge_msg = torch.zeros(
            (bsz, num_edges, dim),
            device=node_msg.device,
            dtype=node_msg.dtype,
        )
        edge_msg = edge_msg.index_add(1, h_edge_idx, node_msg[:, h_node_idx, :])
        prop = edge_msg * d_v_inv_sqrt.unsqueeze(-1)

        x_d_out = self.dropout(F.relu(self.hgcn_proj(prop)))

        x_d_to_v = torch.zeros(
            (bsz, num_nodes, self.out_dim),
            device=x_d_out.device,
            dtype=x_d_out.dtype,
        )
        x_d_to_v = x_d_to_v.index_add(1, h_node_idx, x_d_out[:, h_edge_idx, :])
        x_d_to_v = x_d_to_v * d_e_inv.to(device=x_d_out.device, dtype=x_d_out.dtype).view(1, num_nodes, 1)

        return x_d_to_v
