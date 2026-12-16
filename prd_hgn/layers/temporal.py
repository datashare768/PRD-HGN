import torch
import torch.nn as nn
import torch.nn.functional as F


class GateTCN(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        kernel_size: int = 2,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.causal_pad = (kernel_size - 1) * dilation

        self.conv_filter = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.conv_gate = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, num_nodes, dim, seq_len = x.shape
        h = x.reshape(bsz * num_nodes, dim, seq_len)
        if self.causal_pad > 0:
            h = F.pad(h, (self.causal_pad, 0))

        out = torch.tanh(self.conv_filter(h)) * torch.sigmoid(self.conv_gate(h))
        out = self.dropout(out)
        return out.reshape(bsz, num_nodes, dim, seq_len)
