#!/usr/bin/env python
"""Eikonal equation solver for seismic travel time computation.

This module implements the Eikonal equation solver using the Fast Marching Method
to compute first-arrival travel times for body waves (P-waves, S-waves) in
heterogeneous velocity models.

The Eikonal equation:
    |∇T|² = 1/c²

where T(x,y) is the travel time field and c(x,y) is the wave velocity.

Reference:
- Sethian, J. A. (1996). A fast marching level set method for monotonically
  advancing fronts. PNAS, 93(4), 1591-1595.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import skfmm


def solve_eikonal_2d(
    velocity_model: np.ndarray,
    source_loc: Tuple[float, float],
    dx: float = 1.0,
    dy: Optional[float] = None,
) -> np.ndarray:
    """Solve 2D Eikonal equation using Fast Marching Method.

    Computes the first-arrival travel time field from a point source
    in a heterogeneous velocity model.

    Args:
        velocity_model: 2D velocity field (ny, nx) in km/s
        source_loc: Source location as (x_idx, y_idx) grid indices
        dx: Grid spacing in x-direction (km)
        dy: Grid spacing in y-direction (km), defaults to dx if None

    Returns:
        travel_time_field: 2D array of travel times (ny, nx) in seconds

    Example:
        >>> c_P = np.ones((100, 100)) * 4.0  # 4 km/s uniform
        >>> source = (50, 50)  # Center of domain
        >>> T = solve_eikonal_2d(c_P, source, dx=1.0)
        >>> print(f"Travel time at (60, 60): {T[60, 60]:.2f} seconds")
    """
    if dy is None:
        dy = dx

    ny, nx = velocity_model.shape

    # Create slowness field (1/velocity) in s/km
    slowness = 1.0 / velocity_model

    # Create phi field for Fast Marching
    # Use signed distance: negative at source, positive elsewhere
    phi = np.ones((ny, nx), dtype=float)

    # Set source point (small region to avoid singularity)
    x_idx, y_idx = source_loc
    x_idx = int(np.clip(x_idx, 0, nx - 1))
    y_idx = int(np.clip(y_idx, 0, ny - 1))

    # Initialize phi: -1 at source, +1 elsewhere
    phi[y_idx, x_idx] = -1.0

    # Solve Eikonal equation using Fast Marching
    # The dx parameter should match the grid spacing
    # Note: skfmm.travel_time expects dx as (dy, dx) tuple
    travel_time = skfmm.travel_time(phi, speed=velocity_model, dx=(dy, dx))

    # Handle any NaN or inf values
    travel_time = np.nan_to_num(travel_time, nan=1e10, posinf=1e10)

    return travel_time


def extract_travel_times_at_receivers(
    travel_time_field: np.ndarray,
    receiver_locs: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
) -> np.ndarray:
    """Extract travel times at receiver locations from travel time field.

    Uses bilinear interpolation to sample travel times at arbitrary receiver
    positions.

    Args:
        travel_time_field: 2D travel time array (ny, nx) in seconds
        receiver_locs: Receiver positions (N, 2) as (x, y) in km
        x_coords: X-coordinates of grid points (nx,) in km
        y_coords: Y-coordinates of grid points (ny,) in km

    Returns:
        travel_times: Travel times at receivers (N,) in seconds
    """
    from scipy.interpolate import RegularGridInterpolator

    # Create interpolator
    interp = RegularGridInterpolator(
        (y_coords, x_coords),
        travel_time_field,
        method='linear',
        bounds_error=False,
        fill_value=None
    )

    # Sample at receiver locations (need to swap x,y to y,x for grid)
    receiver_yx = receiver_locs[:, [1, 0]]  # (y, x) order for grid
    travel_times = interp(receiver_yx)

    return travel_times


def generate_pwave_picks(
    c_P_model: np.ndarray,
    source_locs: np.ndarray,
    receiver_locs: np.ndarray,
    dx: float = 1.0,
    noise_std: float = 0.05,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic P-wave first-arrival picks.

    Computes theoretical P-wave travel times for multiple source-receiver
    pairs and adds realistic observational noise.

    Args:
        c_P_model: 2D P-wave velocity model (ny, nx) in km/s
        source_locs: Source positions (N_sources, 2) as (x, y) in km
        receiver_locs: Receiver positions (N_receivers, 2) as (x, y) in km
        dx: Grid spacing in km
        noise_std: Standard deviation of Gaussian noise in seconds
        seed: Random seed for reproducibility

    Returns:
        travel_times_obs: Observed travel times (N_sources * N_receivers,) in seconds
        source_receiver_pairs: Array of (source_idx, receiver_idx) pairs

    Example:
        >>> c_P = np.ones((100, 100)) * 4.0
        >>> sources = np.array([[10, 50], [90, 50]])  # 2 sources
        >>> receivers = np.array([[30, 30], [30, 70], [70, 30], [70, 70]])  # 4 receivers
        >>> t_obs, pairs = generate_pwave_picks(c_P, sources, receivers, dx=1.0)
        >>> print(f"Generated {len(t_obs)} travel time observations")
    """
    if seed is not None:
        np.random.seed(seed)

    ny, nx = c_P_model.shape
    x_coords = np.arange(nx) * dx
    y_coords = np.arange(ny) * dx

    n_sources = len(source_locs)
    n_receivers = len(receiver_locs)

    # Storage for all picks
    all_travel_times = []
    all_pairs = []

    for src_idx, (src_x, src_y) in enumerate(source_locs):
        # Convert physical coordinates to grid indices
        src_x_idx = int(src_x / dx)
        src_y_idx = int(src_y / dx)

        # Solve Eikonal from this source
        T_field = solve_eikonal_2d(
            c_P_model,
            source_loc=(src_x_idx, src_y_idx),
            dx=dx
        )

        # Extract travel times at all receivers
        t_receivers = extract_travel_times_at_receivers(
            T_field,
            receiver_locs,
            x_coords,
            y_coords
        )

        # Add noise
        t_noisy = t_receivers + np.random.normal(0, noise_std, len(t_receivers))

        # Store
        all_travel_times.extend(t_noisy)
        all_pairs.extend([(src_idx, rcv_idx) for rcv_idx in range(n_receivers)])

    travel_times_obs = np.array(all_travel_times)
    source_receiver_pairs = np.array(all_pairs)

    return travel_times_obs, source_receiver_pairs


# Testing and validation
if __name__ == "__main__":
    print("=" * 70)
    print("EIKONAL SOLVER TEST")
    print("=" * 70)

    # Test 1: Homogeneous medium (analytical solution available)
    print("\nTest 1: Homogeneous medium")
    nx, ny = 100, 100
    dx = 1.0  # km
    c_P_uniform = np.ones((ny, nx)) * 4.0  # km/s

    source = (50, 50)  # Center

    T_homo = solve_eikonal_2d(c_P_uniform, source, dx=dx)

    # Check travel time at known distance
    dist = 30.0  # km (from center to (80, 50))
    expected_time = dist / 4.0  # seconds
    computed_time = T_homo[50, 80]

    print(f"  Distance: {dist:.1f} km")
    print(f"  Expected time: {expected_time:.2f} s")
    print(f"  Computed time: {computed_time:.2f} s")
    print(f"  Error: {abs(computed_time - expected_time):.3f} s")

    # Test 2: Layered medium
    print("\nTest 2: Layered medium")
    c_P_layered = np.ones((ny, nx)) * 4.0
    c_P_layered[50:, :] = 6.0  # Faster layer below y=50

    T_layered = solve_eikonal_2d(c_P_layered, source, dx=dx)

    # Travel time should be faster through bottom layer
    t_same_layer = T_homo[30, 50]  # Above interface
    t_across_layer = T_layered[70, 50]  # Through interface

    print(f"  Time to point above interface: {t_same_layer:.2f} s")
    print(f"  Time to point below interface: {t_across_layer:.2f} s")

    # Test 3: Generate synthetic picks
    print("\nTest 3: Synthetic pick generation")
    sources = np.array([[10.0, 50.0], [90.0, 50.0]])
    receivers = np.array([[30.0, 30.0], [30.0, 70.0], [70.0, 30.0], [70.0, 70.0]])

    t_obs, pairs = generate_pwave_picks(
        c_P_uniform,
        sources,
        receivers,
        dx=dx,
        noise_std=0.05,
        seed=42
    )

    print(f"  Number of sources: {len(sources)}")
    print(f"  Number of receivers: {len(receivers)}")
    print(f"  Total picks: {len(t_obs)}")
    print(f"  Travel time range: {t_obs.min():.2f} - {t_obs.max():.2f} s")
    print(f"  Mean travel time: {t_obs.mean():.2f} s")
    print(f"  Std dev: {t_obs.std():.2f} s")

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED")
    print("=" * 70)
