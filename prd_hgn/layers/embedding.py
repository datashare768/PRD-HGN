from typing import Optional, Tuple

import torch
import torch.nn as nn


class SpatioTemporalEmbedding(nn.Module):
    def __init__(
        self,
        flow_channels: int = 1,
        hidden_dim: int = 64,
        time_of_day_size: int = 288,
        day_of_week_size: int = 7,
        tod_normalized: bool = False,
        dow_normalized: bool = False,
    ) -> None:
        super().__init__()
        self.flow_channels = flow_channels
        self.hidden_dim = hidden_dim
        self.time_of_day_size = time_of_day_size
        self.day_of_week_size = day_of_week_size
        self.tod_normalized = tod_normalized
        self.dow_normalized = dow_normalized

        self.flow_proj = nn.Linear(flow_channels, hidden_dim)
        self.tod_embedding = nn.Embedding(time_of_day_size, hidden_dim)
        self.dow_embedding = nn.Embedding(day_of_week_size, hidden_dim)

    def _to_index(self, values: torch.Tensor, vocab_size: int, is_normalized: bool) -> torch.Tensor:
        if values.is_floating_point():
            if is_normalized:
                idx = torch.floor(values * vocab_size).long()
            else:
                idx = torch.round(values).long()
        else:
            idx = values.long()
        return idx.clamp(min=0, max=vocab_size - 1)

    def forward(
        self,
        x: torch.Tensor,
        tod_idx: Optional[torch.Tensor] = None,
        dow_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        flow = x[..., : self.flow_channels]
        h = self.flow_proj(flow)

        tod_col = self.flow_channels
        dow_col = self.flow_channels + 1

        if tod_idx is None and x.shape[-1] > tod_col:
            tod_idx = self._to_index(x[..., tod_col], self.time_of_day_size, self.tod_normalized)
        elif tod_idx is not None:
            tod_idx = self._to_index(tod_idx, self.time_of_day_size, False)
            if tod_idx.ndim == 2:
                tod_idx = tod_idx.unsqueeze(-1).expand(-1, -1, x.shape[2])

        if dow_idx is None and x.shape[-1] > dow_col:
            dow_idx = self._to_index(x[..., dow_col], self.day_of_week_size, self.dow_normalized)
        elif dow_idx is not None:
            dow_idx = self._to_index(dow_idx, self.day_of_week_size, False)
            if dow_idx.ndim == 2:
                dow_idx = dow_idx.unsqueeze(-1).expand(-1, -1, x.shape[2])

        if tod_idx is not None:
            h = h + self.tod_embedding(tod_idx)
        if dow_idx is not None:
            h = h + self.dow_embedding(dow_idx)

        return h.permute(0, 2, 3, 1).contiguous()

    @torch.no_grad()
    def compute_calendar_group_means(
        self,
        morning_peak_hours: Tuple[int, int] = (7, 10),
        evening_peak_hours: Tuple[int, int] = (16, 19),
    ) -> torch.Tensor:
        device = self.tod_embedding.weight.device
        slots_per_hour = max(1, self.time_of_day_size // 24)

        m_start = morning_peak_hours[0] * slots_per_hour
        m_end = min(self.time_of_day_size, morning_peak_hours[1] * slots_per_hour)
        e_start = evening_peak_hours[0] * slots_per_hour
        e_end = min(self.time_of_day_size, evening_peak_hours[1] * slots_per_hour)

        morning_slots = list(range(m_start, m_end))
        evening_slots = list(range(e_start, e_end))
        peak_set = set(morning_slots) | set(evening_slots)
        offpeak_slots = [s for s in range(self.time_of_day_size) if s not in peak_set]
        all_slots = list(range(self.time_of_day_size))

        weekday_days = torch.arange(0, min(5, self.day_of_week_size), device=device)
        weekend_days = torch.arange(
            min(5, self.day_of_week_size), self.day_of_week_size, device=device
        )

        weekday_mean = self.dow_embedding(weekday_days).mean(dim=0)
        weekend_mean = (
            self.dow_embedding(weekend_days).mean(dim=0)
            if weekend_days.numel() > 0
            else weekday_mean
        )

        def _tod_mean(slots: list) -> torch.Tensor:
            idx = torch.tensor(slots, dtype=torch.long, device=device)
            return self.tod_embedding(idx).mean(dim=0)

        groups = [
            _tod_mean(morning_slots) + weekday_mean,
            _tod_mean(evening_slots) + weekday_mean,
            _tod_mean(offpeak_slots) + weekday_mean,
            _tod_mean(all_slots) + weekend_mean,
        ]
        return torch.stack(groups, dim=0)
