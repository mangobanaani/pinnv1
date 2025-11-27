"""Physics helpers for the simplified earthquake PINN demo."""

from __future__ import annotations

from typing import Dict

import torch

from .config import PhysicsConfig


def synthetic_wave_field(x: torch.Tensor, t: torch.Tensor, physics: PhysicsConfig) -> torch.Tensor:
    """Analytic displacement composed of damped P and S wave packets."""

    sigma = physics.source_width
    source = physics.source_center
    damping = torch.exp(-physics.damping * t)
    c_p = physics.p_velocity(x) if callable(physics.p_velocity) else physics.p_velocity
    c_s = physics.s_velocity(x) if callable(physics.s_velocity) else physics.s_velocity
    p_arg = (x - source - c_p * t) / sigma
    s_arg = (x - source - c_s * t) / sigma
    p_wave = torch.exp(-(p_arg**2))
    s_wave = 0.6 * torch.exp(-(s_arg**2))
    return torch.cat([(p_wave * damping), (s_wave * damping)], dim=1)


def make_inputs(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, t], dim=1)


def _grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    grad = torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        retain_graph=True,
        create_graph=True,
        allow_unused=False,
    )[0]
    return grad


def wave_equation_residual(
    model,
    x: torch.Tensor,
    t: torch.Tensor,
    physics: PhysicsConfig,
    detach: bool = False,
) -> Dict[str, torch.Tensor]:
    inputs = make_inputs(x, t)
    inputs.requires_grad_(True)
    outputs = model(inputs)
    u_p = outputs[:, 0:1]
    u_s = outputs[:, 1:2]

    du_p_dt = _grad(u_p, inputs)[:, 1:2]
    du_s_dt = _grad(u_s, inputs)[:, 1:2]
    d2u_p_dt2 = _grad(du_p_dt, inputs)[:, 1:2]
    d2u_s_dt2 = _grad(du_s_dt, inputs)[:, 1:2]

    du_p_dx = _grad(u_p, inputs)[:, 0:1]
    du_s_dx = _grad(u_s, inputs)[:, 0:1]
    d2u_p_dx2 = _grad(du_p_dx, inputs)[:, 0:1]
    d2u_s_dx2 = _grad(du_s_dx, inputs)[:, 0:1]

    c_p = physics.p_velocity(x) if callable(physics.p_velocity) else physics.p_velocity
    c_s = physics.s_velocity(x) if callable(physics.s_velocity) else physics.s_velocity
    res_p = d2u_p_dt2 - c_p**2 * d2u_p_dx2 + physics.damping * du_p_dt
    res_s = d2u_s_dt2 - c_s**2 * d2u_s_dx2 + physics.damping * du_s_dt

    if detach:
        res_p = res_p.detach()
        res_s = res_s.detach()
        outputs = outputs.detach()

    return {"p": res_p, "s": res_s, "outputs": outputs}


def make_time_grid(start: float, end: float, steps: int, device: torch.device) -> torch.Tensor:
    return torch.linspace(start, end, steps, device=device).unsqueeze(1)


def stack_coordinates(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, t], dim=1)
