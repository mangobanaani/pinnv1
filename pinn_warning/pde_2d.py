"""2D elastic wave equation with heterogeneous media.

Implements the coupled P-wave and S-wave equations in 2D:
    ∂²u_P/∂t² = c_P(x,y)² (∂²u_P/∂x² + ∂²u_P/∂y²) - γ ∂u_P/∂t
    ∂²u_S/∂t² = c_S(x,y)² (∂²u_S/∂x² + ∂²u_S/∂y²) - γ ∂u_S/∂t

Domain: [0, 100 km] × [0, 100 km]
Source location: (10 km, 10 km)
"""

from __future__ import annotations

import torch


def velocity_profile_2d(
    x: torch.Tensor,
    y: torch.Tensor,
    wave_type: str = "P",
    basin_bounds: tuple[float, float, float, float] = (40.0, 60.0, 40.0, 60.0),
    sharpness: float = float("inf"),
) -> torch.Tensor:
    """Compute 2D spatially-varying wave velocities with rectangular basin.

    Background Medium:
        c_P = 6.0 km/s
        c_S = 3.5 km/s

    Basin (Low Velocity Zone):
        Location: 40 km ≤ x ≤ 60 km AND 40 km ≤ y ≤ 60 km
        c_P = 4.0 km/s  (33% reduction)
        c_S = 2.0 km/s  (43% reduction)

    Args:
        x: X-coordinates (km) [N] or [N, 1]
        y: Y-coordinates (km) [N] or [N, 1]
        wave_type: "P" for P-wave or "S" for S-wave
        basin_bounds: Basin bounds (x_min, x_max, y_min, y_max) in km
        sharpness: Sharpness of the basin boundary transition.
                   If inf, uses a hard step function.
                   If finite, uses sigmoid transitions: sigmoid(sharpness * (x - boundary)).

    Returns:
        Wave velocities at each point [N] or [N, 1]
    """
    # Ensure tensors have the same shape
    x_flat = x.flatten()
    y_flat = y.flatten()

    # Initialize with background velocity
    if wave_type == "P":
        c_bg = 6.0
        c_basin = 4.0
    elif wave_type == "S":
        c_bg = 3.5
        c_basin = 2.0
    else:
        raise ValueError(f"Unknown wave type: {wave_type}. Must be 'P' or 'S'.")

    c = torch.full_like(x_flat, c_bg)

    # Define basin mask: rectangular region
    x_min, x_max, y_min, y_max = basin_bounds

    if sharpness == float("inf"):
        # Hard rectangular basin
        basin_mask = (x_flat >= x_min) & (x_flat <= x_max) & (y_flat >= y_min) & (y_flat <= y_max)
        # Apply basin velocity
        c[basin_mask] = c_basin
    else:
        # Smooth sigmoid transition
        # mask = sigmoid(k*(x - x_min)) * sigmoid(k*(x_max - x)) * ...
        sx1 = torch.sigmoid(sharpness * (x_flat - x_min))
        sx2 = torch.sigmoid(sharpness * (x_max - x_flat))
        sy1 = torch.sigmoid(sharpness * (y_flat - y_min))
        sy2 = torch.sigmoid(sharpness * (y_max - y_flat))

        basin_mask = sx1 * sx2 * sy1 * sy2

        # Interpolate velocity
        # c = c_bg + (c_basin - c_bg) * mask
        c = c_bg + (c_basin - c_bg) * basin_mask

    # Reshape to original shape
    return c.reshape_as(x)


def calculate_pde_residuals_2d(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    gamma: float = 0.1,
    basin_bounds: tuple[float, float, float, float] = (40.0, 60.0, 40.0, 60.0),
    sharpness: float = float("inf"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute PDE residuals for 2D elastic wave equations with heterogeneous media.

    Implements:
        ∂²u_P/∂t² = c_P(x,y)² (∂²u_P/∂x² + ∂²u_P/∂y²) - γ ∂u_P/∂t
        ∂²u_S/∂t² = c_S(x,y)² (∂²u_S/∂x² + ∂²u_S/∂y²) - γ ∂u_S/∂t

    Args:
        model: Neural network that takes [x, y, t] and outputs [u_P, u_S]
        x: X-coordinates (km) [N]
        y: Y-coordinates (km) [N]
        t: Time (s) [N]
        gamma: Damping coefficient (default 0.1)
        basin_bounds: Basin bounds (x_min, x_max, y_min, y_max) in km
        sharpness: Sharpness of velocity transitions (default: inf for hard step)

    Returns:
        Tuple of (residual_P, residual_S), each of shape [N, 1]

    The residuals should be close to zero for a solution that satisfies the PDEs.
    """
    # Enable gradient tracking
    x = x.clone().detach().requires_grad_(True)
    y = y.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)

    # Stack inputs: [N, 3] where each row is [x_i, y_i, t_i]
    inputs = torch.stack([x, y, t], dim=-1)

    # Forward pass through network
    outputs = model(inputs)
    u_P = outputs[:, 0:1]  # P-wave amplitude [N, 1]
    u_S = outputs[:, 1:2]  # S-wave amplitude [N, 1]

    # ========================================================================
    # Compute first-order partial derivatives
    # ========================================================================

    # P-wave first derivatives
    u_P_x = torch.autograd.grad(
        u_P, x, grad_outputs=torch.ones_like(u_P), create_graph=True, retain_graph=True
    )[0].unsqueeze(-1)

    u_P_y = torch.autograd.grad(
        u_P, y, grad_outputs=torch.ones_like(u_P), create_graph=True, retain_graph=True
    )[0].unsqueeze(-1)

    u_P_t = torch.autograd.grad(
        u_P, t, grad_outputs=torch.ones_like(u_P), create_graph=True, retain_graph=True
    )[0].unsqueeze(-1)

    # S-wave first derivatives
    u_S_x = torch.autograd.grad(
        u_S, x, grad_outputs=torch.ones_like(u_S), create_graph=True, retain_graph=True
    )[0].unsqueeze(-1)

    u_S_y = torch.autograd.grad(
        u_S, y, grad_outputs=torch.ones_like(u_S), create_graph=True, retain_graph=True
    )[0].unsqueeze(-1)

    u_S_t = torch.autograd.grad(
        u_S, t, grad_outputs=torch.ones_like(u_S), create_graph=True, retain_graph=True
    )[0].unsqueeze(-1)

    # ========================================================================
    # Compute second-order partial derivatives
    # ========================================================================

    # P-wave second derivatives
    u_P_xx = torch.autograd.grad(
        u_P_x, x, grad_outputs=torch.ones_like(u_P_x), create_graph=True, retain_graph=True
    )[0].unsqueeze(-1)

    u_P_yy = torch.autograd.grad(
        u_P_y, y, grad_outputs=torch.ones_like(u_P_y), create_graph=True, retain_graph=True
    )[0].unsqueeze(-1)

    u_P_tt = torch.autograd.grad(
        u_P_t, t, grad_outputs=torch.ones_like(u_P_t), create_graph=True, retain_graph=True
    )[0].unsqueeze(-1)

    # S-wave second derivatives
    u_S_xx = torch.autograd.grad(
        u_S_x, x, grad_outputs=torch.ones_like(u_S_x), create_graph=True, retain_graph=True
    )[0].unsqueeze(-1)

    u_S_yy = torch.autograd.grad(
        u_S_y, y, grad_outputs=torch.ones_like(u_S_y), create_graph=True, retain_graph=True
    )[0].unsqueeze(-1)

    u_S_tt = torch.autograd.grad(
        u_S_t, t, grad_outputs=torch.ones_like(u_S_t), create_graph=True, retain_graph=True
    )[0].unsqueeze(-1)

    # ========================================================================
    # Get spatially-varying velocities at each collocation point
    # ========================================================================

    c_P = velocity_profile_2d(x, y, wave_type="P", basin_bounds=basin_bounds, sharpness=sharpness)
    c_S = velocity_profile_2d(x, y, wave_type="S", basin_bounds=basin_bounds, sharpness=sharpness)

    # Reshape to match derivative shapes
    c_P = c_P.unsqueeze(-1) if c_P.dim() == 1 else c_P
    c_S = c_S.unsqueeze(-1) if c_S.dim() == 1 else c_S

    # ========================================================================
    # Compute PDE residuals
    # ========================================================================

    # 2D Laplacian: ∇² = ∂²/∂x² + ∂²/∂y²
    laplacian_u_P = u_P_xx + u_P_yy
    laplacian_u_S = u_S_xx + u_S_yy

    # Damped wave equation residuals:
    # R = ∂²u/∂t² - c(x,y)² ∇²u + γ ∂u/∂t
    residual_P = u_P_tt - (c_P**2) * laplacian_u_P + gamma * u_P_t
    residual_S = u_S_tt - (c_S**2) * laplacian_u_S + gamma * u_S_t

    return residual_P, residual_S


def initial_condition_2d(
    x: torch.Tensor,
    y: torch.Tensor,
    x_source: float = 10.0,
    y_source: float = 10.0,
    amplitude: float = 1.0,
    width: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Gaussian initial condition centered at source location.

    The initial condition is:
        u(x, y, t=0) = A * exp(-((x-x_s)² + (y-y_s)²) / (2σ²))
        ∂u/∂t(x, y, t=0) = 0

    Args:
        x: X-coordinates (km) [N]
        y: Y-coordinates (km) [N]
        x_source: Source x-coordinate (km)
        y_source: Source y-coordinate (km)
        amplitude: Peak amplitude
        width: Gaussian width σ (km)

    Returns:
        Tuple of (u_P_ic, u_S_ic), each of shape [N, 1]
    """
    # Compute distance from source
    r_squared = (x - x_source) ** 2 + (y - y_source) ** 2

    # Gaussian profile
    gaussian = amplitude * torch.exp(-r_squared / (2 * width**2))

    # Reshape to [N, 1] if needed
    if gaussian.dim() == 1:
        gaussian = gaussian.unsqueeze(-1)

    # Return same IC for both P and S waves
    u_P_ic = gaussian
    u_S_ic = gaussian

    return u_P_ic, u_S_ic


def compute_ic_loss_2d(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    x_source: float = 10.0,
    y_source: float = 10.0,
    amplitude: float = 1.0,
    width: float = 2.0,
) -> torch.Tensor:
    """Compute initial condition loss at t=0.

    Enforces:
        u(x, y, t=0) = Gaussian centered at (x_source, y_source)
        ∂u/∂t(x, y, t=0) = 0

    Args:
        model: Neural network
        x: X-coordinates (km) [N]
        y: Y-coordinates (km) [N]
        x_source: Source x-coordinate (km)
        y_source: Source y-coordinate (km)
        amplitude: IC amplitude
        width: IC width (km)

    Returns:
        Initial condition loss (scalar)
    """
    # Get target initial conditions
    u_P_target, u_S_target = initial_condition_2d(x, y, x_source, y_source, amplitude, width)

    # Evaluate model at t=0
    t_zero = torch.zeros_like(x)
    t_zero.requires_grad_(True)
    inputs = torch.stack([x, y, t_zero], dim=-1)

    outputs = model(inputs)
    u_P_pred = outputs[:, 0:1]
    u_S_pred = outputs[:, 1:2]

    # IC position loss
    ic_loss = torch.mean((u_P_pred - u_P_target) ** 2) + torch.mean((u_S_pred - u_S_target) ** 2)

    # IC velocity loss (∂u/∂t = 0 at t=0)
    u_P_t = torch.autograd.grad(
        u_P_pred,
        t_zero,
        grad_outputs=torch.ones_like(u_P_pred),
        create_graph=True,
        retain_graph=True,
    )[0]

    u_S_t = torch.autograd.grad(
        u_S_pred, t_zero, grad_outputs=torch.ones_like(u_S_pred), create_graph=True
    )[0]

    ic_velocity_loss = torch.mean(u_P_t**2) + torch.mean(u_S_t**2)

    return ic_loss + ic_velocity_loss
