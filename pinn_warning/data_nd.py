"""N-dimensional data sampling utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from .physics_nd import PhysicsNDConfig, synthetic_wave_field_nd


@dataclass
class TrainingBatchND:
    coords: Dict[str, torch.Tensor]
    boundary: Dict[str, torch.Tensor]
    initial: Dict[str, torch.Tensor]
    sensors: Dict[str, torch.Tensor]


def _sample_coords(num: int, physics: PhysicsNDConfig, device: torch.device) -> torch.Tensor:
    chunks = []
    for low, high in physics.spatial_domains:
        chunks.append((high - low) * torch.rand(num, 1, device=device) + low)
    return torch.cat(chunks, dim=1)


def sample_collocation_nd(
    num: int, physics: PhysicsNDConfig, device: torch.device
) -> Dict[str, torch.Tensor]:
    coords = _sample_coords(num, physics, device)
    t = (physics.domain_t[1] - physics.domain_t[0]) * torch.rand(
        num, 1, device=device
    ) + physics.domain_t[0]
    return {"coords": coords, "t": t}


def sample_initial_nd(
    num: int, physics: PhysicsNDConfig, device: torch.device
) -> Dict[str, torch.Tensor]:
    coords = _sample_coords(num, physics, device)
    t = torch.zeros(num, 1, device=device)
    target = synthetic_wave_field_nd(coords, t, physics)
    return {"coords": coords, "t": t, "target": target}


def sample_boundary_nd(
    num: int, physics: PhysicsNDConfig, device: torch.device
) -> Dict[str, torch.Tensor]:
    coords = _sample_coords(num, physics, device)
    faces = torch.randint(0, physics.spatial_dims * 2, (num,), device=device)
    for idx in range(num):
        axis = faces[idx].item() // 2
        side = faces[idx].item() % 2
        low, high = physics.spatial_domains[axis]
        coords[idx, axis] = low if side == 0 else high
    t = (physics.domain_t[1] - physics.domain_t[0]) * torch.rand(
        num, 1, device=device
    ) + physics.domain_t[0]
    target = torch.zeros(num, 2, device=device)
    return {"coords": coords, "t": t, "target": target}


def sample_sensor_nd(
    num: int,
    physics: PhysicsNDConfig,
    device: torch.device,
    location: Tuple[float, ...],
    noise_std: float = 0.0,
) -> Dict[str, torch.Tensor]:
    coords = torch.tensor(location, device=device, dtype=torch.float32).unsqueeze(0).repeat(num, 1)
    t = (physics.domain_t[1] - physics.domain_t[0]) * torch.rand(
        num, 1, device=device
    ) + physics.domain_t[0]
    target = synthetic_wave_field_nd(coords, t, physics)
    if noise_std > 0:
        target = target + noise_std * torch.randn_like(target)
    return {"coords": coords, "t": t, "target": target}


def build_batch_nd(batch: TrainingBatchND, batch_size: int) -> TrainingBatchND:
    def _subsample(block: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        count = block["coords"].shape[0]
        if batch_size >= count:
            return block
        idx = torch.randperm(count)[:batch_size]
        return {key: value[idx] for key, value in block.items()}

    return TrainingBatchND(
        coords=_subsample(batch.coords),
        boundary=_subsample(batch.boundary),
        initial=_subsample(batch.initial),
        sensors=_subsample(batch.sensors),
    )


def assemble_dataset_nd(
    physics: PhysicsNDConfig, config, sensor_location: Tuple[float, ...], device: torch.device
) -> TrainingBatchND:
    return TrainingBatchND(
        coords=sample_collocation_nd(config.collocation_points, physics, device),
        boundary=sample_boundary_nd(config.boundary_points, physics, device),
        initial=sample_initial_nd(config.initial_points, physics, device),
        sensors=sample_sensor_nd(
            config.sensor_points,
            physics,
            device,
            sensor_location,
            getattr(config, "sensor_noise_std", 0.0),
        ),
    )
