from dataclasses import dataclass
from typing import Tuple


@dataclass
class PRDHGNConfig:
    num_nodes: int = 170
    in_channels: int = 3
    flow_channels: int = 1
    input_len: int = 12
    horizon: int = 12
    time_of_day_size: int = 288
    day_of_week_size: int = 7
    tod_normalized: bool = False
    dow_normalized: bool = False
    edge_attr_dim: int = 1

    hidden_dim: int = 64
    branch_proj_dim: int = 64
    prgc_head_dim: int = 8
    num_blocks: int = 4
    num_heads: int = 8
    num_ref_embeddings: int = 16
    top_k_edges: int = 8
    num_prototypes: int = 32
    descriptor_dim: int = 16

    tdh_edge_mlp_dim: int = 16
    tdh_weight_mlp_dim: int = 16
    chf_gate_mlp_dim: int = 16

    morning_peak_hours: Tuple[int, int] = (7, 10)
    evening_peak_hours: Tuple[int, int] = (16, 19)

    tcn_kernel_size: int = 2
    tcn_dilations: Tuple[int, ...] = (1, 2, 1, 2)

    pch_tau: float = 0.30
    pch_tau_s: float = 0.10

    dropout: float = 0.1
    eps: float = 1e-6
    ref_init_noise_std: float = 0.02

    def __post_init__(self) -> None:
        if self.num_ref_embeddings % 4 != 0:
            raise ValueError(
                f"num_ref_embeddings ({self.num_ref_embeddings}) must be divisible by 4."
            )
        if len(self.tcn_dilations) < self.num_blocks:
            repeats = (self.num_blocks + len(self.tcn_dilations) - 1) // len(self.tcn_dilations)
            self.tcn_dilations = (self.tcn_dilations * repeats)[: self.num_blocks]
