from typing import Dict

import torch


def mae_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(y_pred - y_true))


@torch.no_grad()
def compute_metrics(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    eps: float = 1e-8,
) -> Dict[str, float]:
    diff = y_pred - y_true
    mae = torch.mean(torch.abs(diff)).item()
    rmse = torch.sqrt(torch.mean(diff * diff)).item()

    pos_mask = y_true > 0
    if torch.any(pos_mask):
        mape = (torch.mean(torch.abs(diff[pos_mask]) / y_true[pos_mask]) * 100.0).item()
    else:
        mape = (torch.mean(torch.abs(diff) / (torch.abs(y_true) + eps)) * 100.0).item()

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}
