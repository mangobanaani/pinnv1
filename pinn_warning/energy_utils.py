"""Utility functions for computing total elastic energy in PINN solutions."""

from __future__ import annotations

import torch


def trapezoidal_integration(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Numerically integrates y with respect to x using the trapezoidal rule.

    Args:
        y: Function values [N]
        x: Coordinates [N], must be sorted

    Returns:
        Integrated value (scalar)
    """
    dx = x[1:] - x[:-1]
    y_sum = y[1:] + y[:-1]
    return torch.sum(0.5 * y_sum * dx)


def compute_total_elastic_energy(
    u_p_s: torch.Tensor,
    t: torch.Tensor,
    x: torch.Tensor,
    cp: float,
    cs: float,
    rho: float = 2.7,
) -> torch.Tensor:
    """Compute total elastic energy E(t) for P and S wave components.

    Energy density: e = 0.5 * rho * ((du/dt)^2 + c^2 * (du/dx)^2)
    Total Energy: E(t) = integral_domain(e) dx

    Args:
        u_p_s: PINN predictions [N, 2] where [:, 0] is P-wave, [:, 1] is S-wave
        t: Time coordinates [N, 1], requires_grad=True
        x: Spatial coordinates [N, 1], requires_grad=True
        cp: P-wave velocity (km/s)
        cs: S-wave velocity (km/s)
        rho: Material density (arbitrary units for relative energy)

    Returns:
        Total energy at this time (scalar)
    """
    u_p = u_p_s[:, 0:1]
    u_s = u_p_s[:, 1:2]

    # P-wave energy components via automatic differentiation
    u_p_t = torch.autograd.grad(
        u_p, t, grad_outputs=torch.ones_like(u_p), create_graph=True, allow_unused=True
    )[0]
    u_p_x = torch.autograd.grad(
        u_p, x, grad_outputs=torch.ones_like(u_p), create_graph=True, allow_unused=True
    )[0]

    if u_p_t is None:
        u_p_t = torch.zeros_like(u_p)
    if u_p_x is None:
        u_p_x = torch.zeros_like(u_p)

    # Energy density for P-wave
    e_p = 0.5 * rho * (u_p_t**2 + cp**2 * u_p_x**2)

    # S-wave energy components
    u_s_t = torch.autograd.grad(
        u_s, t, grad_outputs=torch.ones_like(u_s), create_graph=True, allow_unused=True
    )[0]
    u_s_x = torch.autograd.grad(
        u_s, x, grad_outputs=torch.ones_like(u_s), create_graph=True, allow_unused=True
    )[0]

    if u_s_t is None:
        u_s_t = torch.zeros_like(u_s)
    if u_s_x is None:
        u_s_x = torch.zeros_like(u_s)

    # Energy density for S-wave
    e_s = 0.5 * rho * (u_s_t**2 + cs**2 * u_s_x**2)

    # Total energy density
    e_total = e_p + e_s

    # Integrate over spatial domain (must sort x for trapezoidal rule)
    x_sorted, sort_indices = torch.sort(x.squeeze())
    e_total_sorted = e_total[sort_indices].squeeze()

    total_energy = trapezoidal_integration(e_total_sorted, x_sorted)

    return total_energy


def calculate_energy_timeseries(
    model: torch.nn.Module,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    cP_func: callable,
    cS_func: callable,
    device: torch.device = None,
    rho: float = 1.0,
    station_y: float = 0.0,
    epicenter_x: float = 0.0,
    epicenter_y: float = 0.0,
    magnitude: float = 6.0,
    depth: float = 10.0,
) -> torch.Tensor:
    """Calculate total integrated energy time series for heterogeneous media.

    Computes E_total(t) = ∫ E(x,t) dx where:
    - E = K + V (total energy density)
    - K = 0.5 * [(∂_t u_P)² + (∂_t u_S)²] (kinetic energy)
    - V = 0.5 * c_P(x)² * (∂_x u_P)² + 0.5 * c_S(x)² * (∂_x u_S)² (potential energy)

    Args:
        model: Trained PINN model (will be set to eval mode)
        x_grid: Dense spatial grid [N_x] (e.g., 500 points)
        t_grid: Dense temporal grid [N_t] (e.g., 100 points)
        cP_func: Function that returns P-wave velocity at position x
        cS_func: Function that returns S-wave velocity at position x
        device: Torch device for computation
        rho: Material density (default 1.0 for normalized energy)
        station_y: Station y coordinate (for 7D real earthquake model)
        epicenter_x: Epicenter x coordinate (for 7D real earthquake model)
        epicenter_y: Epicenter y coordinate (for 7D real earthquake model)
        magnitude: Earthquake magnitude (for 7D real earthquake model)
        depth: Earthquake depth in km (for 7D real earthquake model)

    Returns:
        1D tensor [N_t] representing E_total(t) over time
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Ensure model is in eval mode for deterministic energy calculation
    model.eval()

    # Move grids to device
    x_grid = x_grid.to(device)
    t_grid = t_grid.to(device)

    # Storage for energy time series
    E_total = torch.zeros(len(t_grid), device=device)

    # Iterate over each time step
    for t_idx, t_val in enumerate(t_grid):
        # Create meshgrid for current time
        x_mesh = x_grid.clone().requires_grad_(True)
        t_mesh = torch.full_like(x_mesh, t_val, requires_grad=True)

        # Stack inputs based on model requirements
        # For 7D real earthquake model: [x, y, t, epicenter_x, epicenter_y, magnitude, depth]
        # For 2D simple model: [x, t]
        # Auto-detect based on model's first layer input dimension
        try:
            # Try to get input dimension from model
            if hasattr(model, "fourier_features") and model.fourier_features is not None:
                input_dim = model.fourier_features.input_dim
            else:
                # Try to infer from first linear layer
                first_layer = next(model.modules())
                if hasattr(first_layer, "in_features"):
                    input_dim = first_layer.in_features
                else:
                    input_dim = 2  # Default to 2D
        except (StopIteration, AttributeError):
            input_dim = 2  # Default to 2D

        if input_dim == 7:
            # Real earthquake model: [x, y, t, epicenter_x, epicenter_y, magnitude, depth]
            inputs = torch.zeros((len(x_mesh), 7), device=device, requires_grad=False)
            inputs[:, 0] = x_mesh.detach()
            inputs[:, 1] = station_y
            inputs[:, 2] = t_mesh.detach()
            inputs[:, 3] = epicenter_x
            inputs[:, 4] = epicenter_y
            inputs[:, 5] = magnitude
            inputs[:, 6] = depth

            # Now recreate with grad for x and t
            inputs = inputs.detach()
            x_mesh_new = inputs[:, 0].clone().requires_grad_(True)
            t_mesh_new = inputs[:, 2].clone().requires_grad_(True)
            inputs = torch.zeros((len(x_mesh), 7), device=device)
            inputs[:, 0] = x_mesh_new
            inputs[:, 1] = station_y
            inputs[:, 2] = t_mesh_new
            inputs[:, 3] = epicenter_x
            inputs[:, 4] = epicenter_y
            inputs[:, 5] = magnitude
            inputs[:, 6] = depth
            x_mesh = x_mesh_new
            t_mesh = t_mesh_new
        else:
            # Simple 2D model: [x, t]
            inputs = torch.stack([x_mesh, t_mesh], dim=-1)

        # Get model predictions
        outputs = model(inputs)
        u_P = outputs[:, 0:1]  # P-wave component
        u_S = outputs[:, 1:2]  # S-wave component

        # Compute spatial derivatives
        u_P_x = torch.autograd.grad(
            u_P, x_mesh, grad_outputs=torch.ones_like(u_P), create_graph=True, retain_graph=True
        )[0]

        u_S_x = torch.autograd.grad(
            u_S, x_mesh, grad_outputs=torch.ones_like(u_S), create_graph=True, retain_graph=True
        )[0]

        # Compute temporal derivatives
        u_P_t = torch.autograd.grad(
            u_P, t_mesh, grad_outputs=torch.ones_like(u_P), create_graph=True, retain_graph=True
        )[0]

        u_S_t = torch.autograd.grad(
            u_S, t_mesh, grad_outputs=torch.ones_like(u_S), create_graph=True, retain_graph=True
        )[0]

        # Get spatially-varying velocities
        c_P_squared = cP_func(x_mesh) ** 2
        c_S_squared = cS_func(x_mesh) ** 2

        # Compute energy density components
        # Kinetic energy density
        K = 0.5 * rho * (u_P_t**2 + u_S_t**2)

        # Potential energy density
        V = 0.5 * rho * (c_P_squared * u_P_x**2 + c_S_squared * u_S_x**2)

        # Total energy density
        E = K + V

        # Integrate over space using trapezoidal rule
        # Sort x_grid if needed for integration
        if x_grid[1] > x_grid[0]:  # Already sorted
            dx = x_grid[1] - x_grid[0]  # Assume uniform spacing
            E_total[t_idx] = torch.sum(E.squeeze()) * dx
        else:
            # Use trapezoidal integration for non-uniform grids
            x_sorted, sort_idx = torch.sort(x_mesh)
            E_sorted = E[sort_idx].squeeze()
            E_total[t_idx] = trapezoidal_integration(E_sorted, x_sorted)

    return E_total
