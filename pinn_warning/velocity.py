"""Velocity profile helpers."""

from __future__ import annotations

import torch


def build_velocity_field(profile: str, base_value: float, dip: float, center: float, width: float):
    if profile == "gaussian" and width > 0 and dip != 0:
        sigma2 = width**2

        def field(x: torch.Tensor) -> torch.Tensor:
            return base_value - dip * torch.exp(-((x - center) ** 2) / (2 * sigma2))

        return field
    return base_value


def evaluate_velocity(field, x: torch.Tensor) -> torch.Tensor:
    if callable(field):
        return field(x)
    return (
        torch.full_like(x, float(field))
        if isinstance(field, (float, int))
        else torch.tensor(field, device=x.device, dtype=x.dtype)
    )
