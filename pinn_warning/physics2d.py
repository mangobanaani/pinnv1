"""2D wave physics utilities for the PINN early warning system."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch


def make_inputs_2d(x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, y, t], dim=1)


@dataclass
class Physics2DConfig:
    domain_x: Tuple[float, float] = (0.0, 120.0)
    domain_y: Tuple[float, float] = (0.0, 120.0)
    domain_t: Tuple[float, float] = (0.0, 30.0)
    p_velocity: float = 6.0
    s_velocity: float = 3.5
    source_center: Tuple[float, float] = (60.0, 60.0)
    source_width: float = 8.0
    damping: float = 0.01


def synthetic_wave_field_2d(
    x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, physics: Physics2DConfig
) -> torch.Tensor:
    sx, sy = physics.source_center
    sigma = physics.source_width
    damping = torch.exp(-physics.damping * t)
    r = torch.sqrt((x - sx) ** 2 + (y - sy) ** 2)
    p_arg = (r - physics.p_velocity * t) / sigma
    s_arg = (r - physics.s_velocity * t) / sigma
    p_wave = torch.exp(-(p_arg**2))
    s_wave = 0.6 * torch.exp(-(s_arg**2))
    return torch.cat([(p_wave * damping), (s_wave * damping)], dim=1)


def _grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs, inputs, grad_outputs=torch.ones_like(outputs), retain_graph=True, create_graph=True
    )[0]


def wave_equation_residual_2d(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    physics: Physics2DConfig,
    detach: bool = False,
) -> Dict[str, torch.Tensor]:
    inputs = make_inputs_2d(x, y, t)
    inputs.requires_grad_(True)
    outputs = model(inputs)
    u_p = outputs[:, 0:1]
    u_s = outputs[:, 1:2]

    grad_p = _grad(u_p, inputs)
    grad_s = _grad(u_s, inputs)

    d2u_p_dx2 = _grad(grad_p[:, 0:1], inputs)[:, 0:1]
    d2u_p_dy2 = _grad(grad_p[:, 1:2], inputs)[:, 1:2]
    d2u_s_dx2 = _grad(grad_s[:, 0:1], inputs)[:, 0:1]
    d2u_s_dy2 = _grad(grad_s[:, 1:2], inputs)[:, 1:2]

    d2u_p_dt2 = _grad(grad_p[:, 2:3], inputs)[:, 2:3]
    d2u_s_dt2 = _grad(grad_s[:, 2:3], inputs)[:, 2:3]

    # Damped wave equation residuals:
    # R = ∂²u/∂t² - c² ∇²u + γ ∂u/∂t
    du_p_dt = grad_p[:, 2:3]
    du_s_dt = grad_s[:, 2:3]

    res_p = d2u_p_dt2 - physics.p_velocity**2 * (d2u_p_dx2 + d2u_p_dy2) + physics.damping * du_p_dt
    res_s = d2u_s_dt2 - physics.s_velocity**2 * (d2u_s_dx2 + d2u_s_dy2) + physics.damping * du_s_dt

    if detach:
        res_p = res_p.detach()
        res_s = res_s.detach()
        outputs = outputs.detach()

    return {"p": res_p, "s": res_s, "outputs": outputs}
