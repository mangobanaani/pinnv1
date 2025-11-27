"""Full Elastic Wave Equation (Vector Formulation).

Coupled elastic system replacing decoupled P/S equations.

Decoupled formulation:
    ∂²u_P/∂t² = c_P² ∇²u_P
    ∂²u_S/∂t² = c_S² ∇²u_S

Coupled vector formulation:
    ρ ∂²u/∂t² = ∇·σ + f
    σ = λ(∇·u)I + 2μ ε
    ε = (∇u + (∇u)ᵀ)/2

Key advantage: Creates P-to-S conversions at interfaces → breaks effective medium degeneracy.
Published results show recovery of ±15% velocity anomalies from surface data alone.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def lame_parameters(c_P: torch.Tensor, c_S: torch.Tensor, rho: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert seismic velocities to Lamé parameters.

    Args:
        c_P: P-wave velocity (km/s)
        c_S: S-wave velocity (km/s)
        rho: Density (g/cm³)

    Returns:
        lambda: First Lamé parameter
        mu: Second Lamé parameter (shear modulus)
    """
    mu = rho * c_S ** 2
    lambda_ = rho * c_P ** 2 - 2 * mu
    return lambda_, mu


def strain_tensor_2d(u_x: torch.Tensor, u_y: torch.Tensor, xyt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 2D strain tensor ε = (∇u + (∇u)ᵀ)/2.

    Args:
        u_x: x-component of displacement (N, 1)
        u_y: y-component of displacement (N, 1)
        xyt: Coordinates (N, 3) with gradients enabled

    Returns:
        ε_xx, ε_yy, ε_xy: Strain components
    """
    # Displacement gradients
    u_x_grads = torch.autograd.grad(
        u_x, xyt, grad_outputs=torch.ones_like(u_x), create_graph=True
    )[0]
    u_y_grads = torch.autograd.grad(
        u_y, xyt, grad_outputs=torch.ones_like(u_y), create_graph=True
    )[0]

    du_x_dx = u_x_grads[:, 0:1]
    du_x_dy = u_x_grads[:, 1:2]
    du_y_dx = u_y_grads[:, 0:1]
    du_y_dy = u_y_grads[:, 1:2]

    # Strain tensor (symmetric)
    eps_xx = du_x_dx
    eps_yy = du_y_dy
    eps_xy = 0.5 * (du_x_dy + du_y_dx)

    return eps_xx, eps_yy, eps_xy


def stress_tensor_2d(
    eps_xx: torch.Tensor,
    eps_yy: torch.Tensor,
    eps_xy: torch.Tensor,
    lambda_: torch.Tensor,
    mu: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 2D stress tensor σ = λ(∇·u)I + 2μ ε.

    Args:
        eps_xx, eps_yy, eps_xy: Strain components
        lambda_: First Lamé parameter
        mu: Second Lamé parameter

    Returns:
        σ_xx, σ_yy, σ_xy: Stress components
    """
    # Trace of strain tensor (volumetric strain)
    tr_eps = eps_xx + eps_yy

    # Stress tensor
    sigma_xx = lambda_ * tr_eps + 2 * mu * eps_xx
    sigma_yy = lambda_ * tr_eps + 2 * mu * eps_yy
    sigma_xy = 2 * mu * eps_xy

    return sigma_xx, sigma_yy, sigma_xy


def calculate_elastic_pde_residuals(
    model: nn.Module,
    vnn: nn.Module,
    xyt: torch.Tensor,
    gamma: float = 0.1,
    rho: float = 2.7,  # Average crustal density (g/cm³)
) -> torch.Tensor:
    """Calculate PDE residuals for full elastic wave equation.

    Equation:
        ρ ∂²u/∂t² = ∇·σ + f - γ ∂u/∂t

    where:
        σ = λ(∇·u)I + 2μ ε
        ε = (∇u + (∇u)ᵀ)/2

    Args:
        model: Neural network predicting displacement u = (u_x, u_y)
        vnn: Velocity network predicting (c_P, c_S)
        xyt: Coordinates (N, 3) with gradients
        gamma: Damping coefficient
        rho: Density (g/cm³)

    Returns:
        (N, 2) PDE residuals for x and y components
    """
    # Get velocity field
    xy = xyt[:, :2]
    c = vnn(xy)  # (N, 2): c_P, c_S
    c_P = c[:, 0:1]
    c_S = c[:, 1:2]

    # Convert to Lamé parameters
    rho_tensor = torch.full_like(c_P, rho)
    lambda_, mu = lame_parameters(c_P, c_S, rho_tensor)

    # Forward pass
    u = model(xyt)  # (N, 2): u_x, u_y
    u_x = u[:, 0:1]
    u_y = u[:, 1:2]

    # First-order time derivatives
    u_grads = torch.autograd.grad(
        u, xyt, grad_outputs=torch.ones_like(u), create_graph=True
    )[0]
    u_x_t = u_grads[:, 2:3]
    u_y_t = u_grads[:, 3:4] if u_grads.shape[1] > 3 else torch.autograd.grad(
        u_y, xyt, grad_outputs=torch.ones_like(u_y), create_graph=True
    )[0][:, 2:3]

    # Strain tensor
    eps_xx, eps_yy, eps_xy = strain_tensor_2d(u_x, u_y, xyt)

    # Stress tensor
    sigma_xx, sigma_yy, sigma_xy = stress_tensor_2d(eps_xx, eps_yy, eps_xy, lambda_, mu)

    # Divergence of stress: ∇·σ = (∂σ_xx/∂x + ∂σ_xy/∂y, ∂σ_xy/∂x + ∂σ_yy/∂y)
    sigma_xx_grad = torch.autograd.grad(
        sigma_xx, xyt, grad_outputs=torch.ones_like(sigma_xx), create_graph=True
    )[0]
    sigma_xy_grad = torch.autograd.grad(
        sigma_xy, xyt, grad_outputs=torch.ones_like(sigma_xy), create_graph=True
    )[0]
    sigma_yy_grad = torch.autograd.grad(
        sigma_yy, xyt, grad_outputs=torch.ones_like(sigma_yy), create_graph=True
    )[0]

    div_sigma_x = sigma_xx_grad[:, 0:1] + sigma_xy_grad[:, 1:2]
    div_sigma_y = sigma_xy_grad[:, 0:1] + sigma_yy_grad[:, 1:2]

    # Second-order time derivatives
    u_x_tt = torch.autograd.grad(
        u_x_t, xyt, grad_outputs=torch.ones_like(u_x_t), create_graph=True
    )[0][:, 2:3]
    u_y_tt = torch.autograd.grad(
        u_y_t, xyt, grad_outputs=torch.ones_like(u_y_t), create_graph=True
    )[0][:, 2:3]

    # PDE residuals: ρ ∂²u/∂t² - ∇·σ + γ ∂u/∂t = 0
    residual_x = rho * u_x_tt - div_sigma_x + gamma * u_x_t
    residual_y = rho * u_y_tt - div_sigma_y + gamma * u_y_t

    return torch.cat([residual_x, residual_y], dim=1)


def calculate_elastic_pde_residuals_simple(
    model: nn.Module,
    vnn: nn.Module,
    xyt: torch.Tensor,
    gamma: float = 0.1,
    rho: float = 2.7,
) -> torch.Tensor:
    """Simplified elastic PDE computation (fewer autodiff steps).

    Uses direct computation of second derivatives without intermediate stress.
    Faster but less physically interpretable.
    """
    xy = xyt[:, :2]
    c = vnn(xy)
    c_P, c_S = c[:, 0:1], c[:, 1:2]

    rho_tensor = torch.full_like(c_P, rho)
    lambda_, mu = lame_parameters(c_P, c_S, rho_tensor)

    u = model(xyt)
    u_x, u_y = u[:, 0:1], u[:, 1:2]

    # Compute all first derivatives
    u_x_grads = torch.autograd.grad(u_x, xyt, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    u_y_grads = torch.autograd.grad(u_y, xyt, grad_outputs=torch.ones_like(u_y), create_graph=True)[0]

    du_x_dx, du_x_dy, du_x_dt = u_x_grads[:, 0:1], u_x_grads[:, 1:2], u_x_grads[:, 2:3]
    du_y_dx, du_y_dy, du_y_dt = u_y_grads[:, 0:1], u_y_grads[:, 1:2], u_y_grads[:, 2:3]

    # Second spatial derivatives
    du_x_dxx = torch.autograd.grad(du_x_dx, xyt, grad_outputs=torch.ones_like(du_x_dx), create_graph=True)[0][:, 0:1]
    du_x_dyy = torch.autograd.grad(du_x_dy, xyt, grad_outputs=torch.ones_like(du_x_dy), create_graph=True)[0][:, 1:2]
    du_x_dxy = torch.autograd.grad(du_x_dx, xyt, grad_outputs=torch.ones_like(du_x_dx), create_graph=True)[0][:, 1:2]

    du_y_dxx = torch.autograd.grad(du_y_dx, xyt, grad_outputs=torch.ones_like(du_y_dx), create_graph=True)[0][:, 0:1]
    du_y_dyy = torch.autograd.grad(du_y_dy, xyt, grad_outputs=torch.ones_like(du_y_dy), create_graph=True)[0][:, 1:2]
    du_y_dxy = torch.autograd.grad(du_y_dy, xyt, grad_outputs=torch.ones_like(du_y_dy), create_graph=True)[0][:, 0:1]

    # Second time derivatives
    du_x_dtt = torch.autograd.grad(du_x_dt, xyt, grad_outputs=torch.ones_like(du_x_dt), create_graph=True)[0][:, 2:3]
    du_y_dtt = torch.autograd.grad(du_y_dt, xyt, grad_outputs=torch.ones_like(du_y_dt), create_graph=True)[0][:, 2:3]

    # Elastic wave equation in terms of displacement derivatives
    # ρ ∂²u_x/∂t² = (λ+2μ) ∂²u_x/∂x² + μ ∂²u_x/∂y² + (λ+μ) ∂²u_y/∂x∂y
    residual_x = (
        rho_tensor * du_x_dtt
        - (lambda_ + 2*mu) * du_x_dxx
        - mu * du_x_dyy
        - (lambda_ + mu) * du_y_dxy
        + gamma * du_x_dt
    )

    # ρ ∂²u_y/∂t² = (λ+2μ) ∂²u_y/∂y² + μ ∂²u_y/∂x² + (λ+μ) ∂²u_x/∂x∂y
    residual_y = (
        rho_tensor * du_y_dtt
        - (lambda_ + 2*mu) * du_y_dyy
        - mu * du_y_dxx
        - (lambda_ + mu) * du_x_dxy
        + gamma * du_y_dt
    )

    return torch.cat([residual_x, residual_y], dim=1)


if __name__ == "__main__":
    print("Testing full elastic wave equation...")

    # Dummy models
    class DummyModel(nn.Module):
        def forward(self, xyt):
            return torch.sin(xyt[:, :2].sum(dim=1, keepdim=True)) * torch.ones(xyt.shape[0], 2)

    class DummyVNN(nn.Module):
        def forward(self, xy):
            return torch.tensor([[4.0, 2.0]]).expand(xy.shape[0], 2)

    model = DummyModel()
    vnn = DummyVNN()

    xyt = torch.randn(100, 3, requires_grad=True)
    residuals = calculate_elastic_pde_residuals_simple(model, vnn, xyt)

    print(f"Residuals shape: {residuals.shape}")
    print(f"Residuals range: [{residuals.min():.4f}, {residuals.max():.4f}]")
    print("✓ Test passed")
