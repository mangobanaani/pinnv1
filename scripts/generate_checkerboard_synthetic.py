#!/usr/bin/env python
"""Generate synthetic checkerboard test data using 2D elastic FDM.

This script creates a checkerboard velocity model and forward simulates
elastic wave propagation to generate ground truth data for resolution testing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm


def create_checkerboard_model(
    nx: int,
    ny: int,
    block_size_km: float,
    dx_km: float,
    c_p_bg: float = 4.0,
    c_s_bg: float = 2.0,
    contrast: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Create 2D checkerboard velocity model.

    Args:
        nx: Number of grid points in x
        ny: Number of grid points in y
        block_size_km: Size of checkerboard blocks in km
        dx_km: Grid spacing in km
        c_p_bg: Background P-wave velocity in km/s
        c_s_bg: Background S-wave velocity in km/s
        contrast: Velocity contrast (±contrast from background)

    Returns:
        c_P: P-wave velocity model (ny, nx)
        c_S: S-wave velocity model (ny, nx)
    """
    # Initialize with background
    c_P = np.ones((ny, nx)) * c_p_bg
    c_S = np.ones((ny, nx)) * c_s_bg

    # Determine number of blocks
    n_blocks = int(np.ceil((nx * dx_km) / block_size_km))

    # Create checkerboard pattern
    for i in range(n_blocks):
        for j in range(n_blocks):
            # Block indices
            ix_start = int(i * block_size_km / dx_km)
            ix_end = int((i + 1) * block_size_km / dx_km)
            iy_start = int(j * block_size_km / dx_km)
            iy_end = int((j + 1) * block_size_km / dx_km)

            # Clip to domain
            ix_start = min(ix_start, nx)
            ix_end = min(ix_end, nx)
            iy_start = min(iy_start, ny)
            iy_end = min(iy_end, ny)

            # Checkerboard pattern: alternating high/low
            if (i + j) % 2 == 0:
                c_P[iy_start:iy_end, ix_start:ix_end] *= 1 + contrast
                c_S[iy_start:iy_end, ix_start:ix_end] *= 1 + contrast
            else:
                c_P[iy_start:iy_end, ix_start:ix_end] *= 1 - contrast
                c_S[iy_start:iy_end, ix_start:ix_end] *= 1 - contrast

    return c_P, c_S


def run_elastic_fdm_2d(
    c_P: np.ndarray,
    c_S: np.ndarray,
    rho: np.ndarray,
    dx: float,
    dt: float,
    nt: int,
    source_x: int,
    source_y: int,
    source_wavelet: np.ndarray,
    gamma: float = 0.01,
    source_amplitude: float = 1e4,
) -> tuple[np.ndarray, np.ndarray]:
    """2D elastic FDM solver for P and S waves (decoupled approximation).

    This is a simplified solver that treats P and S waves as decoupled
    scalar waves for computational efficiency. Sufficient for checkerboard tests.

    Args:
        c_P: P-wave velocity model (ny, nx) in km/s
        c_S: S-wave velocity model (ny, nx) in km/s
        rho: Density model (ny, nx) in g/cm^3
        dx: Grid spacing in km
        dt: Time step in s
        nt: Number of time steps
        source_x, source_y: Source location indices
        source_wavelet: Source time function (nt,)
        gamma: Damping coefficient (default 0.0 for undamped synthetic data)
        source_amplitude: Source amplitude scaling factor

    Returns:
        u_P: P-wave displacement field (nt, ny, nx)
        u_S: S-wave displacement field (nt, ny, nx)
    """
    ny, nx = c_P.shape

    # Convert km to m for stability (avoids very small numbers)
    dx_m = dx * 1000.0
    c_P_ms = c_P * 1000.0  # km/s → m/s
    c_S_ms = c_S * 1000.0

    # Stability check (CFL condition)
    v_max = max(c_P_ms.max(), c_S_ms.max())
    dt_max = dx_m / (v_max * np.sqrt(2))
    if dt > dt_max:
        print(f"Warning: dt={dt:.6f} exceeds CFL limit {dt_max:.6f}")
        print("Simulation may be unstable!")

    print(f"FDM parameters: nx={nx}, ny={ny}, dx={dx:.3f} km, dt={dt:.6f} s")
    print(f"Time steps: {nt}, total time: {nt*dt:.2f} s")
    print(f"Velocity range: P=[{c_P.min():.2f}, {c_P.max():.2f}] km/s")
    print(f"                S=[{c_S.min():.2f}, {c_S.max():.2f}] km/s")

    # Initialize wavefield storage (only save snapshots, not all time steps)
    snapshot_interval = max(1, nt // 20)  # Save ~20 snapshots
    n_snapshots = nt // snapshot_interval + 1
    u_P_snapshots = np.zeros((n_snapshots, ny, nx))
    u_S_snapshots = np.zeros((n_snapshots, ny, nx))

    # Initialize wavefields (current, previous, next)
    u_P_curr = np.zeros((ny, nx))
    u_P_prev = np.zeros((ny, nx))
    u_P_next = np.zeros((ny, nx))

    u_S_curr = np.zeros((ny, nx))
    u_S_prev = np.zeros((ny, nx))
    u_S_next = np.zeros((ny, nx))

    # Precompute FDM coefficients
    coef_P = (c_P_ms * dt / dx_m) ** 2
    coef_S = (c_S_ms * dt / dx_m) ** 2
    damp_coef = 1.0 / (1.0 + gamma * dt / 2.0)
    damp_term = (1.0 - gamma * dt / 2.0) / (1.0 + gamma * dt / 2.0)

    # Time stepping
    snapshot_idx = 0
    for it in tqdm(range(nt), desc="FDM time steps"):
        # --- P-wave update ---
        # Laplacian using 5-point stencil
        laplacian_P = (
            np.roll(u_P_curr, 1, axis=1)  # x+1
            + np.roll(u_P_curr, -1, axis=1)  # x-1
            + np.roll(u_P_curr, 1, axis=0)  # y+1
            + np.roll(u_P_curr, -1, axis=0)  # y-1
            - 4 * u_P_curr
        )

        # Time update with damping
        u_P_next = damp_coef * (2 * u_P_curr - damp_term * u_P_prev + coef_P * laplacian_P)

        # Add source (Ricker wavelet with amplitude scaling)
        u_P_next[source_y, source_x] += source_amplitude * source_wavelet[it] * dt**2

        # --- S-wave update ---
        laplacian_S = (
            np.roll(u_S_curr, 1, axis=1)
            + np.roll(u_S_curr, -1, axis=1)
            + np.roll(u_S_curr, 1, axis=0)
            + np.roll(u_S_curr, -1, axis=0)
            - 4 * u_S_curr
        )

        u_S_next = damp_coef * (2 * u_S_curr - damp_term * u_S_prev + coef_S * laplacian_S)

        # S-wave source (0.5x amplitude of P-wave)
        u_S_next[source_y, source_x] += 0.5 * source_amplitude * source_wavelet[it] * dt**2

        # Absorbing boundaries (simple sponge layer)
        boundary_width = 10
        for i in range(boundary_width):
            damp_factor = np.exp(-(((boundary_width - i) / boundary_width) ** 2) * 3.0)
            u_P_next[i, :] *= damp_factor
            u_P_next[-i - 1, :] *= damp_factor
            u_P_next[:, i] *= damp_factor
            u_P_next[:, -i - 1] *= damp_factor

            u_S_next[i, :] *= damp_factor
            u_S_next[-i - 1, :] *= damp_factor
            u_S_next[:, i] *= damp_factor
            u_S_next[:, -i - 1] *= damp_factor

        # Rotate time levels
        u_P_prev[:] = u_P_curr
        u_P_curr[:] = u_P_next

        u_S_prev[:] = u_S_curr
        u_S_curr[:] = u_S_next

        # Save snapshot
        if it % snapshot_interval == 0:
            u_P_snapshots[snapshot_idx] = u_P_curr.copy()
            u_S_snapshots[snapshot_idx] = u_S_curr.copy()
            snapshot_idx += 1

    return u_P_snapshots, u_S_snapshots


def ricker_wavelet(f0: float, t: np.ndarray) -> np.ndarray:
    """Generate Ricker wavelet (Mexican hat).

    Args:
        f0: Dominant frequency in Hz
        t: Time array in seconds

    Returns:
        Ricker wavelet
    """
    t0 = 1.0 / f0
    tau = np.pi * f0 * (t - t0)
    return (1 - 2 * tau**2) * np.exp(-(tau**2))


def main():
    parser = argparse.ArgumentParser(description="Generate checkerboard synthetic data")
    parser.add_argument("--block-size", type=float, default=25.0, help="Block size in km")
    parser.add_argument("--contrast", type=float, default=0.2, help="Velocity contrast (±fraction)")
    parser.add_argument("--domain-size", type=float, default=100.0, help="Domain size in km")
    parser.add_argument("--grid-spacing", type=float, default=1.0, help="Grid spacing in km")
    parser.add_argument("--time-max", type=float, default=30.0, help="Max simulation time in s")
    parser.add_argument("--dt", type=float, default=0.005, help="Time step in s")
    parser.add_argument("--f0", type=float, default=0.5, help="Source frequency in Hz")
    parser.add_argument(
        "--output", type=str, default="data/synthetic/checkerboard.pt", help="Output file"
    )
    parser.add_argument(
        "--visualize", action="store_true", help="Plot velocity model and wavefields"
    )
    args = parser.parse_args()

    # Grid setup
    dx = args.grid_spacing
    nx = int(args.domain_size / dx)
    ny = int(args.domain_size / dx)
    nt = int(args.time_max / args.dt)

    print("=" * 60)
    print("CHECKERBOARD SYNTHETIC DATA GENERATION")
    print("=" * 60)
    print(f"Block size: {args.block_size} km")
    print(f"Velocity contrast: ±{args.contrast * 100:.1f}%")
    print(f"Domain: {args.domain_size} km × {args.domain_size} km")
    print(f"Grid: {nx} × {ny} points, dx = {dx} km")

    # Create checkerboard model
    c_P, c_S = create_checkerboard_model(nx, ny, args.block_size, dx, contrast=args.contrast)
    rho = np.ones((ny, nx)) * 2.7  # Constant density (g/cm^3)

    # Source location (center of domain)
    source_x = nx // 2
    source_y = ny // 2

    # Source wavelet
    t = np.arange(nt) * args.dt
    source = ricker_wavelet(args.f0, t)

    # Run FDM simulation (no damping for stability, moderate source amplitude)
    print("\nRunning FDM simulation...")
    u_P, u_S = run_elastic_fdm_2d(
        c_P, c_S, rho, dx, args.dt, nt, source_x, source_y, source, gamma=0.0, source_amplitude=1e3
    )

    print("Simulation complete!")
    print(f"P-wave amplitude range: [{u_P.min():.6f}, {u_P.max():.6f}]")
    print(f"S-wave amplitude range: [{u_S.min():.6f}, {u_S.max():.6f}]")

    # Extract interior observations (avoid absorbing boundaries)
    # Sample from multiple depths to provide better spatial coverage
    n_snapshots = u_P.shape[0]
    time_indices = np.arange(n_snapshots)
    times = time_indices * (nt // n_snapshots) * args.dt

    receiver_y_indices = [15, 30, 45, 60, 75]  # Multiple depths (away from boundaries)

    # Create observation data in same format as real data
    observations = []
    for t_idx, t_val in enumerate(times):
        for y_idx in receiver_y_indices:
            for x_idx in range(15, nx - 15, 3):  # Sample every 3 grid points
                x_coord = x_idx * dx
                y_coord = y_idx * dx  # Interior receivers at multiple depths
                u_p_val = u_P[t_idx, y_idx, x_idx]  # Interior observations
                u_s_val = u_S[t_idx, y_idx, x_idx]
                observations.append([x_coord, y_coord, t_val, u_p_val, u_s_val])

    observations = np.array(observations)

    # Convert to PyTorch format
    inputs = torch.tensor(observations[:, :3], dtype=torch.float32)  # x, y, t
    outputs = torch.tensor(observations[:, 3:], dtype=torch.float32)  # u_P, u_S

    # Save ground truth velocity model
    x_grid = np.arange(nx) * dx
    y_grid = np.arange(ny) * dx
    X, Y = np.meshgrid(x_grid, y_grid)

    # Prepare data dictionary
    data = {
        "inputs": inputs,
        "outputs": outputs,
        "ground_truth_c_P": torch.tensor(c_P, dtype=torch.float32),
        "ground_truth_c_S": torch.tensor(c_S, dtype=torch.float32),
        "x_grid": torch.tensor(X, dtype=torch.float32),
        "y_grid": torch.tensor(Y, dtype=torch.float32),
        "metadata": {
            "block_size_km": args.block_size,
            "contrast": args.contrast,
            "domain_size_km": args.domain_size,
            "grid_spacing_km": dx,
            "n_observations": len(observations),
            "time_range": [times.min(), times.max()],
        },
    }

    # Save to file
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output_path)
    print(f"\n✓ Saved checkerboard data to: {output_path}")
    print(f"  Total observations: {len(observations)}")
    print(f"  Time snapshots: {len(times)}")

    # Visualization
    if args.visualize:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # Velocity models
        im1 = axes[0, 0].imshow(
            c_P,
            extent=[0, args.domain_size, 0, args.domain_size],
            origin="lower",
            cmap="seismic",
            vmin=c_P.min(),
            vmax=c_P.max(),
        )
        axes[0, 0].set_title("Ground Truth c_P (km/s)")
        axes[0, 0].set_xlabel("X (km)")
        axes[0, 0].set_ylabel("Y (km)")
        plt.colorbar(im1, ax=axes[0, 0])

        im2 = axes[1, 0].imshow(
            c_S,
            extent=[0, args.domain_size, 0, args.domain_size],
            origin="lower",
            cmap="seismic",
            vmin=c_S.min(),
            vmax=c_S.max(),
        )
        axes[1, 0].set_title("Ground Truth c_S (km/s)")
        axes[1, 0].set_xlabel("X (km)")
        axes[1, 0].set_ylabel("Y (km)")
        plt.colorbar(im2, ax=axes[1, 0])

        # Wavefield snapshots (early, mid, late)
        snapshot_times = [2, n_snapshots // 2, n_snapshots - 2]
        for idx, snap_idx in enumerate(snapshot_times):
            t_snap = times[snap_idx]

            axes[0, idx + 1].imshow(
                u_P[snap_idx],
                extent=[0, args.domain_size, 0, args.domain_size],
                origin="lower",
                cmap="RdBu_r",
                vmin=-u_P.max(),
                vmax=u_P.max(),
            )
            axes[0, idx + 1].set_title(f"P-wave at t={t_snap:.1f}s")
            axes[0, idx + 1].set_xlabel("X (km)")

            axes[1, idx + 1].imshow(
                u_S[snap_idx],
                extent=[0, args.domain_size, 0, args.domain_size],
                origin="lower",
                cmap="RdBu_r",
                vmin=-u_S.max(),
                vmax=u_S.max(),
            )
            axes[1, idx + 1].set_title(f"S-wave at t={t_snap:.1f}s")
            axes[1, idx + 1].set_xlabel("X (km)")

        plt.tight_layout()
        fig_path = output_path.parent / f"checkerboard_viz_{args.block_size}km.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved visualization to: {fig_path}")
        plt.close()

    print("\n" + "=" * 60)
    print("Checkerboard generation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
