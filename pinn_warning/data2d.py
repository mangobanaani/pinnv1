"""2D data sampling utilities for the wave-equation PINN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from .physics2d import Physics2DConfig, synthetic_wave_field_2d


@dataclass
class TrainingBatch2D:
    collocation: Dict[str, torch.Tensor]
    boundary: Dict[str, torch.Tensor]
    initial: Dict[str, torch.Tensor]
    sensors: Dict[str, torch.Tensor]


def _sample_uniform(num: int, domain: Tuple[float, float], device: torch.device) -> torch.Tensor:
    return (domain[1] - domain[0]) * torch.rand(num, 1, device=device) + domain[0]


def sample_collocation(
    num: int, physics: Physics2DConfig, device: torch.device
) -> Dict[str, torch.Tensor]:
    x = _sample_uniform(num, physics.domain_x, device)
    y = _sample_uniform(num, physics.domain_y, device)
    t = _sample_uniform(num, physics.domain_t, device)
    return {"x": x, "y": y, "t": t}


def sample_initial(
    num: int, physics: Physics2DConfig, device: torch.device
) -> Dict[str, torch.Tensor]:
    x = _sample_uniform(num, physics.domain_x, device)
    y = _sample_uniform(num, physics.domain_y, device)
    t = torch.zeros_like(x)
    target = synthetic_wave_field_2d(x, y, t, physics)
    return {"x": x, "y": y, "t": t, "target": target}


def sample_boundary(
    num: int, physics: Physics2DConfig, device: torch.device
) -> Dict[str, torch.Tensor]:
    sides = torch.randint(0, 4, (num,), device=device)
    x = torch.empty(num, 1, device=device)
    y = torch.empty(num, 1, device=device)
    t = _sample_uniform(num, physics.domain_t, device)
    for idx in range(num):
        side = sides[idx].item()
        if side == 0:
            x[idx] = physics.domain_x[0]
            y[idx] = _sample_uniform(1, physics.domain_y, device)
        elif side == 1:
            x[idx] = physics.domain_x[1]
            y[idx] = _sample_uniform(1, physics.domain_y, device)
        elif side == 2:
            y[idx] = physics.domain_y[0]
            x[idx] = _sample_uniform(1, physics.domain_x, device)
        else:
            y[idx] = physics.domain_y[1]
            x[idx] = _sample_uniform(1, physics.domain_x, device)
    target = torch.zeros(num, 2, device=device)
    return {"x": x, "y": y, "t": t, "target": target}


def sample_sensor(
    num: int,
    physics: Physics2DConfig,
    device: torch.device,
    location: Tuple[float, float],
    noise_std: float = 0.0,
) -> Dict[str, torch.Tensor]:
    x = torch.full((num, 1), location[0], device=device)
    y = torch.full((num, 1), location[1], device=device)
    t = _sample_uniform(num, physics.domain_t, device)
    target = synthetic_wave_field_2d(x, y, t, physics)
    if noise_std > 0:
        target = target + noise_std * torch.randn_like(target)
    return {"x": x, "y": y, "t": t, "target": target}


def build_batch(full: TrainingBatch2D, batch_size: int) -> TrainingBatch2D:
    def _subsample(block: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if batch_size >= block["x"].shape[0]:
            return block
        idx = torch.randperm(block["x"].shape[0])[:batch_size]
        return {k: v[idx] for k, v in block.items()}

    return TrainingBatch2D(
        collocation=_subsample(full.collocation),
        boundary=_subsample(full.boundary),
        initial=_subsample(full.initial),
        sensors=_subsample(full.sensors),
    )


def assemble_dataset(
    physics: Physics2DConfig,
    sensor_location: Tuple[float, float],
    training_cfg,
    device: torch.device,
) -> TrainingBatch2D:
    return TrainingBatch2D(
        collocation=sample_collocation(training_cfg.collocation_points, physics, device),
        boundary=sample_boundary(training_cfg.boundary_points, physics, device),
        initial=sample_initial(training_cfg.initial_points, physics, device),
        sensors=sample_sensor(
            training_cfg.sensor_points,
            physics,
            device,
            sensor_location,
            getattr(training_cfg, "sensor_noise_std", 0.0),
        ),
    )
