#!/usr/bin/env python
"""Fourier-space derivative calculation for Physics-Informed Neural Operators (PINO).

Implements manual derivative calculation in Fourier space to bypass PyTorch's
grid_sampler_2d_backward limitation. This is the core technique from:
Li et al., "Physics-Informed Neural Operator for Learning Partial Differential Equations"

Key Idea:
    ∂ⁿu/∂xⁿ = F⁻¹[(ik)ⁿ · F(u)]

This avoids second-order autodiff through FNO's grid interpolation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def fourier_derivatives_2d(
    u: torch.Tensor,
    xyt: torch.Tensor,
    domain_size: float = 100.0,
    time_max: float = 30.0,
) -> dict[str, torch.Tensor]:
    """Calculate spatial and temporal derivatives using Fourier transform.

    Args:
        u: Output displacement field (N, 2) for [u_P, u_S]
        xyt: Input coordinates (N, 3) for [x, y, t]
        domain_size: Spatial domain size (km)
        time_max: Maximum time (s)

    Returns:
        Dictionary containing:
            u_xx, u_yy: Second spatial derivatives (Laplacian components)
            u_tt: Second temporal derivative
            u_t: First temporal derivative (for damping)
    """
    N = u.shape[0]
    device = u.device

    # Extract coordinates
    x = xyt[:, 0]
    y = xyt[:, 1]
    t = xyt[:, 2]

    # We need to interpolate irregular point cloud data onto a regular grid
    # for FFT, then sample back to original points
    grid_size = 64

    # Create regular grid
    x_grid = torch.linspace(0, domain_size, grid_size, device=device)
    y_grid = torch.linspace(0, domain_size, grid_size, device=device)
    t_grid = torch.linspace(0, time_max, grid_size, device=device)

    # For 2D spatial + 1D temporal: We'll compute spatial and temporal separately
    # This is more efficient and avoids 3D FFT

    # =================================================================
    # SPATIAL DERIVATIVES (x, y)
    # =================================================================

    # Group data by time bins to create spatial snapshots
    u_P = u[:, 0]
    u_S = u[:, 1]

    # Interpolate to spatial grid (averaged over time)
    # Create 2D spatial grid
    X, Y = torch.meshgrid(x_grid, y_grid, indexing='ij')
    grid_points = torch.stack([X.flatten(), Y.flatten()], dim=-1)  # (grid_size², 2)

    # Inverse distance weighting to grid
    def interpolate_to_grid(values, coords, grid_pts, eps=1e-3):
        """IDW interpolation from scattered points to regular grid."""
        # coords: (N, 2), values: (N,), grid_pts: (M, 2)
        # Compute distances: (M, N)
        dist = torch.cdist(grid_pts, coords)  # (M, N)
        weights = 1.0 / (dist + eps)
        weights = weights / weights.sum(dim=1, keepdim=True)
        grid_values = torch.einsum('mn,n->m', weights, values)
        return grid_values.reshape(grid_size, grid_size)

    xy_coords = xyt[:, :2]
    u_P_grid = interpolate_to_grid(u_P, xy_coords, grid_points)  # (grid_size, grid_size)
    u_S_grid = interpolate_to_grid(u_S, xy_coords, grid_points)

    # FFT in spatial domain
    u_P_fft = torch.fft.rfft2(u_P_grid)  # (grid_size, grid_size//2+1)
    u_S_fft = torch.fft.rfft2(u_S_grid)

    # Create frequency grids (wavenumbers)
    kx = torch.fft.fftfreq(grid_size, d=domain_size/grid_size, device=device)
    ky = torch.fft.rfftfreq(grid_size, d=domain_size/grid_size, device=device)
    KX, KY = torch.meshgrid(kx, ky, indexing='ij')

    # Spectral operators for second derivatives
    # ∂²u/∂x² ↔ -(kx)² · û
    # ∂²u/∂y² ↔ -(ky)² · û
    laplacian_operator = -(2 * torch.pi * KX) ** 2 - (2 * torch.pi * KY) ** 2

    # Apply operators
    u_P_xx_fft = laplacian_operator * u_P_fft
    u_S_xx_fft = laplacian_operator * u_S_fft

    # Inverse FFT to get Laplacian
    u_P_laplacian = torch.fft.irfft2(u_P_xx_fft, s=(grid_size, grid_size))
    u_S_laplacian = torch.fft.irfft2(u_S_xx_fft, s=(grid_size, grid_size))

    # Sample back to original points using manual bilinear interpolation
    # AVOID grid_sample to bypass grid_sampler_2d_backward limitation
    def sample_from_grid_manual(grid_values, coords):
        """Manual bilinear interpolation without grid_sample."""
        # Normalize coordinates to grid indices
        x_idx = coords[:, 0] / domain_size * (grid_size - 1)
        y_idx = coords[:, 1] / domain_size * (grid_size - 1)

        # Clamp to valid range
        x_idx = x_idx.clamp(0, grid_size - 1)
        y_idx = y_idx.clamp(0, grid_size - 1)

        # Get floor and ceil indices
        x0 = torch.floor(x_idx).long()
        x1 = (x0 + 1).clamp(max=grid_size - 1)
        y0 = torch.floor(y_idx).long()
        y1 = (y0 + 1).clamp(max=grid_size - 1)

        # Compute interpolation weights
        wx = x_idx - x0.float()
        wy = y_idx - y0.float()

        # Bilinear interpolation
        q00 = grid_values[x0, y0]
        q01 = grid_values[x0, y1]
        q10 = grid_values[x1, y0]
        q11 = grid_values[x1, y1]

        val = (1 - wx) * (1 - wy) * q00 + \
              (1 - wx) * wy * q01 + \
              wx * (1 - wy) * q10 + \
              wx * wy * q11

        return val

    u_P_laplacian_pts = sample_from_grid_manual(u_P_laplacian, xy_coords)
    u_S_laplacian_pts = sample_from_grid_manual(u_S_laplacian, xy_coords)

    # =================================================================
    # TEMPORAL DERIVATIVES (t)
    # =================================================================

    # For temporal derivatives, we need to sort by time and interpolate
    # Sort points by time
    t_sort_idx = torch.argsort(t)
    t_sorted = t[t_sort_idx]
    u_P_sorted = u_P[t_sort_idx]
    u_S_sorted = u_S[t_sort_idx]

    # Interpolate to regular temporal grid
    u_P_t_grid = torch.nn.functional.interpolate(
        u_P_sorted.unsqueeze(0).unsqueeze(0),  # (1, 1, N)
        size=grid_size,
        mode='linear',
        align_corners=True
    ).squeeze()  # (grid_size,)

    u_S_t_grid = torch.nn.functional.interpolate(
        u_S_sorted.unsqueeze(0).unsqueeze(0),
        size=grid_size,
        mode='linear',
        align_corners=True
    ).squeeze()

    # FFT in time
    u_P_t_fft = torch.fft.rfft(u_P_t_grid)
    u_S_t_fft = torch.fft.rfft(u_S_t_grid)

    # Temporal frequency
    kt = torch.fft.rfftfreq(grid_size, d=time_max/grid_size, device=device)

    # Spectral operators
    # ∂u/∂t ↔ (ikt) · û
    # ∂²u/∂t² ↔ -(kt)² · û
    dt_operator = 1j * 2 * torch.pi * kt
    dtt_operator = -(2 * torch.pi * kt) ** 2

    # Apply operators
    u_P_t_fft_deriv = dt_operator * u_P_t_fft
    u_P_tt_fft_deriv = dtt_operator * u_P_t_fft
    u_S_t_fft_deriv = dt_operator * u_S_t_fft
    u_S_tt_fft_deriv = dtt_operator * u_S_t_fft

    # Inverse FFT
    u_P_t_grid = torch.fft.irfft(u_P_t_fft_deriv, n=grid_size).real
    u_P_tt_grid = torch.fft.irfft(u_P_tt_fft_deriv, n=grid_size).real
    u_S_t_grid = torch.fft.irfft(u_S_t_fft_deriv, n=grid_size).real
    u_S_tt_grid = torch.fft.irfft(u_S_tt_fft_deriv, n=grid_size).real

    # Sample back to original time points
    t_norm = (t_sorted - t_sorted.min()) / (t_sorted.max() - t_sorted.min() + 1e-8)
    t_indices = t_norm * (grid_size - 1)

    # Linear interpolation
    def interp_1d(grid_vals, indices):
        """1D linear interpolation."""
        idx_low = torch.floor(indices).long().clamp(0, grid_size - 2)
        idx_high = idx_low + 1
        weight = (indices - idx_low.float()).clamp(0, 1)
        return (1 - weight) * grid_vals[idx_low] + weight * grid_vals[idx_high]

    u_P_t_pts = interp_1d(u_P_t_grid, t_indices)
    u_P_tt_pts = interp_1d(u_P_tt_grid, t_indices)
    u_S_t_pts = interp_1d(u_S_t_grid, t_indices)
    u_S_tt_pts = interp_1d(u_S_tt_grid, t_indices)

    # Unsort to match original order
    unsort_idx = torch.argsort(t_sort_idx)
    u_P_t = u_P_t_pts[unsort_idx]
    u_P_tt = u_P_tt_pts[unsort_idx]
    u_S_t = u_S_t_pts[unsort_idx]
    u_S_tt = u_S_tt_pts[unsort_idx]

    # Stack results
    laplacian = torch.stack([u_P_laplacian_pts, u_S_laplacian_pts], dim=1)  # (N, 2)
    u_tt = torch.stack([u_P_tt, u_S_tt], dim=1)
    u_t = torch.stack([u_P_t, u_S_t], dim=1)

    return {
        'laplacian': laplacian,  # ∇²u
        'u_tt': u_tt,            # ∂²u/∂t²
        'u_t': u_t,              # ∂u/∂t
    }


def calculate_pde_residuals_fno_manual(
    fno: nn.Module,
    vnn: nn.Module,
    xyt: torch.Tensor,
    gamma: float = 0.1,
    domain_size: float = 100.0,
    time_max: float = 30.0,
) -> torch.Tensor:
    """Calculate PDE residuals using manual Fourier derivatives (PINO approach).

    This bypasses PyTorch's grid_sampler autodiff limitation.

    PDE: ∂²u/∂t² = c² ∇²u - γ ∂u/∂t

    Args:
        fno: FNO model
        vnn: Velocity network
        xyt: Input coordinates (N, 3)
        gamma: Damping coefficient
        domain_size: Spatial domain (km)
        time_max: Max time (s)

    Returns:
        PDE residuals (N, 2) for [P-wave, S-wave]
    """
    # Forward pass
    u = fno(xyt)  # (N, 2)

    # Get velocity field
    xy = xyt[:, :2]
    c = vnn(xy)  # (N, 2): [c_P, c_S]
    c_P = c[:, 0:1]
    c_S = c[:, 1:2]

    # Calculate derivatives using Fourier transform
    derivs = fourier_derivatives_2d(u, xyt, domain_size, time_max)

    laplacian = derivs['laplacian']  # (N, 2)
    u_tt = derivs['u_tt']
    u_t = derivs['u_t']

    # PDE residuals: ∂²u/∂t² - c² ∇²u + γ ∂u/∂t = 0
    residual_P = u_tt[:, 0:1] - c_P ** 2 * laplacian[:, 0:1] + gamma * u_t[:, 0:1]
    residual_S = u_tt[:, 1:2] - c_S ** 2 * laplacian[:, 1:2] + gamma * u_t[:, 1:2]

    return torch.cat([residual_P, residual_S], dim=1)
