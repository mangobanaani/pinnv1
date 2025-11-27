"""N-dimensional physics helpers for the wave PINN."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import torch


def _default_domains(dims: int) -> Tuple[Tuple[float, float], ...]:
    return tuple((0.0, 120.0) for _ in range(dims))


def _default_center(dims: int) -> Tuple[float, ...]:
    return tuple(60.0 for _ in range(dims))


@dataclass
class PhysicsNDConfig:
    spatial_dims: int = 3
    spatial_domains: Tuple[Tuple[float, float], ...] = field(
        default_factory=lambda: _default_domains(3)
    )
    domain_t: Tuple[float, float] = (0.0, 30.0)
    p_velocity: float = 6.0
    s_velocity: float = 3.5
    source_center: Tuple[float, ...] = field(default_factory=lambda: _default_center(3))
    source_width: float = 8.0
    damping: float = 0.02

    def __post_init__(self) -> None:
        if len(self.spatial_domains) != self.spatial_dims:
            raise ValueError("spatial_domains length must equal spatial_dims")
        if len(self.source_center) != self.spatial_dims:
            raise ValueError("source_center length must equal spatial_dims")


def make_inputs_nd(coords: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return torch.cat([coords, t], dim=1)


def synthetic_wave_field_nd(
    coords: torch.Tensor, t: torch.Tensor, physics: PhysicsNDConfig
) -> torch.Tensor:
    sigma = physics.source_width
    damping = torch.exp(-physics.damping * t)
    center = torch.tensor(physics.source_center, device=coords.device, dtype=coords.dtype)
    r = torch.sqrt(((coords - center) ** 2).sum(dim=1, keepdim=True))
    p_arg = (r - physics.p_velocity * t) / sigma
    s_arg = (r - physics.s_velocity * t) / sigma
    p_wave = torch.exp(-(p_arg**2))
    s_wave = 0.6 * torch.exp(-(s_arg**2))
    return torch.cat([(p_wave * damping), (s_wave * damping)], dim=1)


def _grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs, inputs, grad_outputs=torch.ones_like(outputs), retain_graph=True, create_graph=True
    )[0]


def wave_equation_residual_nd(
    model,
    coords: torch.Tensor,
    t: torch.Tensor,
    physics: PhysicsNDConfig,
    detach: bool = False,
) -> Dict[str, torch.Tensor]:
    inputs = make_inputs_nd(coords, t)
    inputs.requires_grad_(True)
    outputs = model(inputs)
    u_p = outputs[:, 0:1]
    u_s = outputs[:, 1:2]

    grad_p = _grad(u_p, inputs)
    grad_s = _grad(u_s, inputs)

    laplacian_p = torch.zeros_like(u_p)
    laplacian_s = torch.zeros_like(u_s)
    for axis in range(physics.spatial_dims):
        second_p = _grad(grad_p[:, axis : axis + 1], inputs)[:, axis : axis + 1]
        second_s = _grad(grad_s[:, axis : axis + 1], inputs)[:, axis : axis + 1]
        laplacian_p = laplacian_p + second_p
        laplacian_s = laplacian_s + second_s

    d2u_p_dt2 = _grad(grad_p[:, physics.spatial_dims : physics.spatial_dims + 1], inputs)[
        :, physics.spatial_dims : physics.spatial_dims + 1
    ]
    d2u_s_dt2 = _grad(grad_s[:, physics.spatial_dims : physics.spatial_dims + 1], inputs)[
        :, physics.spatial_dims : physics.spatial_dims + 1
    ]

    res_p = d2u_p_dt2 - physics.p_velocity**2 * laplacian_p
    res_s = d2u_s_dt2 - physics.s_velocity**2 * laplacian_s

    if detach:
        res_p = res_p.detach()
        res_s = res_s.detach()
        outputs = outputs.detach()

    return {"p": res_p, "s": res_s, "outputs": outputs}
