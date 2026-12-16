from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import DualHypergraphSTBlock
from .config import PRDHGNConfig
from .graph_utils import DualHypergraphStructure, build_top_k_dual_hypergraph
from .layers import PatternReferenceCalibration, SpatioTemporalEmbedding


class PRDHGN(nn.Module):
    def __init__(
        self,
        config: PRDHGNConfig,
        dual_graph: Optional[Union[DualHypergraphStructure, torch.Tensor]] = None,
    ) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_dim

        self.embedding = SpatioTemporalEmbedding(
            flow_channels=config.flow_channels,
            hidden_dim=d,
            time_of_day_size=config.time_of_day_size,
            day_of_week_size=config.day_of_week_size,
            tod_normalized=config.tod_normalized,
            dow_normalized=config.dow_normalized,
        )

        self.prgc = PatternReferenceCalibration(
            hidden_dim=d,
            num_heads=config.num_heads,
            head_dim=config.prgc_head_dim,
            dropout=config.dropout,
            eps=config.eps,
        )
        self.global_ref = nn.Parameter(torch.empty(config.num_ref_embeddings, d))
        self._init_calendar_grouped_reference()

        self.prototypes = nn.Parameter(torch.empty(config.num_prototypes, config.descriptor_dim))
        nn.init.xavier_uniform_(self.prototypes)
        self.strength_param = nn.Parameter(torch.zeros(config.num_prototypes))
        self.scope_param = nn.Parameter(torch.zeros(config.num_prototypes))

        self.blocks = nn.ModuleList(
            [
                DualHypergraphSTBlock(config=config, dilation=config.tcn_dilations[b])
                for b in range(config.num_blocks)
            ]
        )

        self.decoder = nn.Sequential(
            nn.Linear(d, d),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Linear(d, config.horizon),
        )

        self.register_buffer("src_idx", torch.zeros(0, dtype=torch.long), persistent=False)
        self.register_buffer("dst_idx", torch.zeros(0, dtype=torch.long), persistent=False)
        self.register_buffer("h_edge_idx", torch.zeros(0, dtype=torch.long), persistent=False)
        self.register_buffer("h_node_idx", torch.zeros(0, dtype=torch.long), persistent=False)
        self.register_buffer("d_e_inv", torch.ones(config.num_nodes, dtype=torch.float32), persistent=False)
        self.edge_attr: Optional[torch.Tensor]
        if config.edge_attr_dim > 0:
            self.register_buffer(
                "edge_attr",
                torch.zeros((0, config.edge_attr_dim), dtype=torch.float32),
                persistent=False,
            )
        else:
            self.register_buffer("edge_attr", None, persistent=False)

        if dual_graph is not None:
            self.set_dual_hypergraph(dual_graph)

    @torch.no_grad()
    def _init_calendar_grouped_reference(self) -> None:
        group_means = self.embedding.compute_calendar_group_means(
            morning_peak_hours=self.config.morning_peak_hours,
            evening_peak_hours=self.config.evening_peak_hours,
        )
        per_group = self.config.num_ref_embeddings // 4
        tiled = group_means.repeat_interleave(per_group, dim=0)
        noise = torch.randn_like(tiled) * self.config.ref_init_noise_std
        self.global_ref.copy_(tiled + noise)

    def set_dual_hypergraph(
        self,
        dual_graph: Union[DualHypergraphStructure, torch.Tensor],
    ) -> None:
        if isinstance(dual_graph, torch.Tensor):
            struct = build_top_k_dual_hypergraph(
                dist_matrix=dual_graph,
                top_k=self.config.top_k_edges,
                eps=self.config.eps,
                include_edge_attr=(self.config.edge_attr_dim > 0),
            )
        else:
            struct = dual_graph

        if struct.num_nodes != self.config.num_nodes:
            raise ValueError(
                f"dual_graph num_nodes ({struct.num_nodes}) does not match config.num_nodes ({self.config.num_nodes})."
            )

        device = self.embedding.flow_proj.weight.device
        self.src_idx = struct.src_idx.to(device)
        self.dst_idx = struct.dst_idx.to(device)
        self.h_edge_idx = struct.h_edge_idx.to(device)
        self.h_node_idx = struct.h_node_idx.to(device)
        self.d_e_inv = struct.d_e_inv.to(device)
        if self.config.edge_attr_dim > 0 and struct.edge_attr is not None:
            self.edge_attr = struct.edge_attr.to(device)
        else:
            self.edge_attr = None

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        x: torch.Tensor,
        tod_idx: Optional[torch.Tensor] = None,
        dow_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.embedding(x, tod_idx=tod_idx, dow_idx=dow_idx)
        x_skip = torch.zeros_like(h)

        for block in self.blocks:
            h, skip_b = block(
                x=h,
                prgc=self.prgc,
                global_ref=self.global_ref,
                prototypes=self.prototypes,
                strength_param=self.strength_param,
                scope_param=self.scope_param,
                src_idx=self.src_idx,
                dst_idx=self.dst_idx,
                h_edge_idx=self.h_edge_idx,
                h_node_idx=self.h_node_idx,
                d_e_inv=self.d_e_inv,
                edge_attr=self.edge_attr,
            )
            x_skip = x_skip + skip_b

        out = F.leaky_relu(x_skip[..., -1], negative_slope=0.01)
        y_hat = self.decoder(out)
        return y_hat.transpose(1, 2).contiguous()
