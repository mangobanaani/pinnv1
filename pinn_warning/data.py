"""Data sampling utilities for the wave-equation PINN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from .config import PhysicsConfig
from .physics import synthetic_wave_field


@dataclass
class TrainingBatch:
    collocation: Dict[str, torch.Tensor]
    boundary: Dict[str, torch.Tensor]
    initial: Dict[str, torch.Tensor]
    sensors: Dict[str, torch.Tensor]


def _sample_uniform(num: int, low: float, high: float, device: torch.device) -> torch.Tensor:
    return (high - low) * torch.rand(num, 1, device=device) + low


def sample_collocation_points(
    num: int, physics: PhysicsConfig, device: torch.device
) -> Dict[str, torch.Tensor]:
    """Sample collocation points, with oversampling in the far-field."""
    num_far_field = num // 2
    num_uniform = num - num_far_field

    x_uniform = _sample_uniform(num_uniform, *physics.domain_x, device)
    t_uniform = _sample_uniform(num_uniform, *physics.domain_t, device)

    # Oversample the far-field (60-100km) where errors are often largest
    x_far_field = _sample_uniform(num_far_field, 60.0, physics.domain_x[1], device)
    t_far_field = _sample_uniform(num_far_field, *physics.domain_t, device)

    x = torch.cat([x_uniform, x_far_field])
    t = torch.cat([t_uniform, t_far_field])
    return {"x": x, "t": t}


def sample_boundary_points(
    num: int, physics: PhysicsConfig, device: torch.device
) -> Dict[str, torch.Tensor]:
    half = num // 2
    t = _sample_uniform(num, *physics.domain_t, device)
    x_left = torch.full((half, 1), physics.domain_x[0], device=device)
    x_right = torch.full((num - half, 1), physics.domain_x[1], device=device)
    x = torch.cat([x_left, x_right], dim=0)
    target = torch.zeros(x.shape[0], 2, device=device)
    return {"x": x, "t": t, "target": target}


def sample_initial_points(
    num: int, physics: PhysicsConfig, device: torch.device
) -> Dict[str, torch.Tensor]:
    x = _sample_uniform(num, *physics.domain_x, device)
    t = torch.zeros_like(x)
    target = synthetic_wave_field(x, t, physics)
    return {"x": x, "t": t, "target": target}


def sample_sensor_data(
    num: int,
    physics: PhysicsConfig,
    device: torch.device,
    sensor_location: float,
    noise_std: float = 0.0,
) -> Dict[str, torch.Tensor]:
    t = _sample_uniform(num, *physics.domain_t, device)
    x = torch.full_like(t, sensor_location)
    target = synthetic_wave_field(x, t, physics)
    if noise_std > 0:
        target = target + noise_std * torch.randn_like(target)
    return {"x": x, "t": t, "target": target}


def build_training_batch(training: TrainingBatch, batch_size: int) -> TrainingBatch:
    """Down-sample a full dataset to the requested batch size for fast epoch updates."""

    def _subsample(block: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if batch_size >= block["x"].shape[0]:
            return block
        idx = torch.randperm(block["x"].shape[0])[:batch_size]
        return {k: v[idx] for k, v in block.items()}

    return TrainingBatch(
        collocation=_subsample(training.collocation),
        boundary=_subsample(training.boundary),
        initial=_subsample(training.initial),
        sensors=_subsample(training.sensors),
    )


def assemble_training_data(
    physics: PhysicsConfig, training_cfg, device: torch.device
) -> TrainingBatch:
    """Pre-sample all training points to avoid re-generating them per epoch."""

    # Support multiple sensor locations
    if hasattr(training_cfg, "sensor_locations") and training_cfg.sensor_locations:
        # Combine sensor data from multiple locations
        sensor_list = []
        for loc in training_cfg.sensor_locations:
            sensor_data = sample_sensor_data(
                training_cfg.sensor_points,
                physics,
                device,
                loc,
                getattr(training_cfg, "sensor_noise_std", 0.0),
            )
            sensor_list.append(sensor_data)
        # Concatenate all sensor data
        sensors = {
            "x": torch.cat([s["x"] for s in sensor_list], dim=0),
            "t": torch.cat([s["t"] for s in sensor_list], dim=0),
            "target": torch.cat([s["target"] for s in sensor_list], dim=0),
        }
    else:
        # Fallback to single sensor location
        sensors = sample_sensor_data(
            training_cfg.sensor_points,
            physics,
            device,
            (
                training_cfg.sensor_location
                if hasattr(training_cfg, "sensor_location")
                else physics.source_center
            ),
            getattr(training_cfg, "sensor_noise_std", 0.0),
        )
    return TrainingBatch(
        collocation=sample_collocation_points(training_cfg.collocation_points, physics, device),
        boundary=sample_boundary_points(training_cfg.boundary_points, physics, device),
        initial=sample_initial_points(training_cfg.initial_points, physics, device),
        sensors=sensors,
    )
