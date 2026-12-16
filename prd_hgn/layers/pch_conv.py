import torch
import torch.nn as nn
import torch.nn.functional as F


class PatternClusteringHypergraphConv(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 64,
        proj_dim: int = 64,
        num_prototypes: int = 32,
        descriptor_dim: int = 16,
        tau: float = 0.30,
        tau_s: float = 0.10,
        dropout: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.proj_dim = proj_dim
        self.num_prototypes = num_prototypes
        self.descriptor_dim = descriptor_dim
        self.tau = tau
        self.tau_s = tau_s
        self.eps = eps

        self.descriptor_proj = nn.Linear(3 * hidden_dim, descriptor_dim)
        self.w1 = nn.Linear(hidden_dim, proj_dim, bias=False)
        self.w2 = nn.Linear(proj_dim, proj_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _compute_dynamics_descriptor(self, x_tilde: torch.Tensor) -> torch.Tensor:
        feat_mean = x_tilde.mean(dim=-1)
        feat_std = torch.sqrt(x_tilde.var(dim=-1, unbiased=False) + self.eps)
        feat_trend = x_tilde[..., -1] - x_tilde[..., 0]
        raw_desc = torch.cat([feat_mean, feat_std, feat_trend], dim=-1)
        return self.descriptor_proj(raw_desc)

    def forward(
        self,
        x_tilde: torch.Tensor,
        x_tilde_bar: torch.Tensor,
        node_importance: torch.Tensor,
        prototypes: torch.Tensor,
        strength_param: torch.Tensor,
        scope_param: torch.Tensor,
    ) -> torch.Tensor:
        f = self._compute_dynamics_descriptor(x_tilde)

        rho = torch.sigmoid(strength_param)
        psi = F.softplus(scope_param) + self.eps

        diff = f.unsqueeze(2) - prototypes.unsqueeze(0).unsqueeze(0)
        dist = torch.sqrt((diff * diff).sum(dim=-1) + self.eps)

        h_p = (
            rho.view(1, 1, self.num_prototypes)
            * node_importance.unsqueeze(-1)
            * torch.exp(-dist / (psi.view(1, 1, -1) + self.eps))
        )

        soft_count = torch.sigmoid((h_p - self.tau) / self.tau_s).sum(dim=1)
        w_p = torch.log1p(soft_count)

        d_e_p = h_p.sum(dim=1).clamp(min=1.0)
        x_proj1 = self.w1(x_tilde_bar)
        e_p = torch.bmm(h_p.transpose(1, 2), x_proj1)
        e_p = e_p * (w_p / d_e_p).unsqueeze(-1)

        d_v_p = h_p.sum(dim=2).clamp(min=1.0)
        e_p_proj2 = self.w2(e_p)
        x_p_to_v = torch.bmm(h_p, e_p_proj2) / d_v_p.unsqueeze(-1)
        return self.dropout(x_p_to_v)
