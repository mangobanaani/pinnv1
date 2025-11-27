#!/usr/bin/env python
"""Full Waveform Inversion (FWI) baseline for comparison with PINN.

This script implements a traditional FWI approach using:
- 2D elastic finite-difference forward modeling
- L-BFGS-B optimization with finite-difference gradients
- Same checkerboard test setup as PINN experiments

The goal is to establish a baseline for comparison, not a state-of-the-art FWI.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize


def create_checkerboard_model(
    nx: int,
    ny: int,
    block_size_km: float,
    dx_km: float,
    c_bg: float = 4.0,
    contrast: float = 0.2,
) -> np.ndarray:
    """Create 2D checkerboard velocity model."""
    c = np.ones((ny, nx)) * c_bg
    n_blocks = int(np.ceil((nx * dx_km) / block_size_km))

    for i in range(n_blocks):
        for j in range(n_blocks):
            ix_start = min(int(i * block_size_km / dx_km), nx)
            ix_end = min(int((i + 1) * block_size_km / dx_km), nx)
            iy_start = min(int(j * block_size_km / dx_km), ny)
            iy_end = min(int((j + 1) * block_size_km / dx_km), ny)

            if (i + j) % 2 == 0:
                c[iy_start:iy_end, ix_start:ix_end] *= 1 + contrast
            else:
                c[iy_start:iy_end, ix_start:ix_end] *= 1 - contrast

    return c


def ricker_wavelet(f0: float, t: np.ndarray) -> np.ndarray:
    """Generate Ricker wavelet."""
    t0 = 1.0 / f0
    tau = np.pi * f0 * (t - t0)
    return (1 - 2 * tau**2) * np.exp(-(tau**2))


def forward_modeling(
    c: np.ndarray,
    dx: float,
    dt: float,
    nt: int,
    source_x: int,
    source_y: int,
    source_wavelet: np.ndarray,
    receiver_coords: list[tuple[int, int]],
    gamma: float = 0.05,
) -> np.ndarray:
    """2D acoustic finite-difference forward modeling.

    Returns seismograms at receiver locations.
    """
    ny, nx = c.shape
    dx_m = dx * 1000.0
    c_ms = c * 1000.0  # km/s -> m/s

    # Initialize wavefields
    u_curr = np.zeros((ny, nx))
    u_prev = np.zeros((ny, nx))
    u_next = np.zeros((ny, nx))

    # Precompute coefficients
    coef = (c_ms * dt / dx_m) ** 2
    damp_coef = 1.0 / (1.0 + gamma * dt / 2.0)
    damp_term = (1.0 - gamma * dt / 2.0) / (1.0 + gamma * dt / 2.0)

    # Storage for seismograms
    n_receivers = len(receiver_coords)
    seismograms = np.zeros((nt, n_receivers))

    # Time stepping
    for it in range(nt):
        # Laplacian (5-point stencil)
        laplacian = (
            np.roll(u_curr, 1, axis=1)
            + np.roll(u_curr, -1, axis=1)
            + np.roll(u_curr, 1, axis=0)
            + np.roll(u_curr, -1, axis=0)
            - 4 * u_curr
        )

        # Time update with damping
        u_next = damp_coef * (2 * u_curr - damp_term * u_prev + coef * laplacian)

        # Add source
        u_next[source_y, source_x] += 1000.0 * source_wavelet[it] * dt**2

        # Simple absorbing boundaries
        boundary_width = 10
        for i in range(boundary_width):
            damp_factor = np.exp(-(((boundary_width - i) / boundary_width) ** 2) * 3.0)
            u_next[i, :] *= damp_factor
            u_next[-i - 1, :] *= damp_factor
            u_next[:, i] *= damp_factor
            u_next[:, -i - 1] *= damp_factor

        # Record seismograms
        for ir, (rx, ry) in enumerate(receiver_coords):
            seismograms[it, ir] = u_next[ry, rx]

        # Rotate
        u_prev[:] = u_curr
        u_curr[:] = u_next

    return seismograms


class FWIObjective:
    """FWI objective with coarse parameterization for efficiency.

    Uses a coarse inversion grid (n_inv × n_inv) that is interpolated
    to the forward modeling grid (nx × ny). This reduces the number
    of optimization variables significantly.
    """

    def __init__(
        self,
        d_obs_list: list[np.ndarray],
        dx: float,
        dt: float,
        nt: int,
        sources: list[tuple[int, int]],
        source_wavelet: np.ndarray,
        receiver_coords: list[tuple[int, int]],
        nx: int,
        ny: int,
        n_inv: int = 6,  # Coarse inversion grid
        c_min: float = 1.5,
        c_max: float = 2.5,
        regularization: float = 0.1,
    ):
        self.d_obs_list = d_obs_list
        self.dx = dx
        self.dt = dt
        self.nt = nt
        self.sources = sources
        self.source_wavelet = source_wavelet
        self.receiver_coords = receiver_coords
        self.nx = nx
        self.ny = ny
        self.n_inv = n_inv
        self.c_min = c_min
        self.c_max = c_max
        self.regularization = regularization
        self.n_evals = 0
        self.history = []

        # Precompute interpolation grid
        self.x_inv = np.linspace(0, 1, n_inv)
        self.y_inv = np.linspace(0, 1, n_inv)
        self.x_fwd = np.linspace(0, 1, nx)
        self.y_fwd = np.linspace(0, 1, ny)

    def _interpolate(self, c_coarse: np.ndarray) -> np.ndarray:
        """Interpolate from coarse inversion grid to fine forward grid."""
        from scipy.interpolate import RectBivariateSpline
        spline = RectBivariateSpline(self.y_inv, self.x_inv, c_coarse, kx=3, ky=3)
        return spline(self.y_fwd, self.x_fwd)

    def __call__(self, c_flat: np.ndarray) -> float:
        """Compute misfit objective summed over all sources."""
        # Reshape and interpolate
        c_coarse = c_flat.reshape(self.n_inv, self.n_inv)
        c_coarse = np.clip(c_coarse, self.c_min, self.c_max)
        c = self._interpolate(c_coarse)
        c = np.clip(c, self.c_min, self.c_max)

        # Sum misfit over all sources
        total_misfit = 0.0
        for i_src, (sx, sy) in enumerate(self.sources):
            d_pred = forward_modeling(
                c,
                self.dx,
                self.dt,
                self.nt,
                sx,
                sy,
                self.source_wavelet,
                self.receiver_coords,
            )
            total_misfit += 0.5 * np.sum((d_pred - self.d_obs_list[i_src]) ** 2)

        # TV regularization on coarse grid
        grad_x = np.diff(c_coarse, axis=1)
        grad_y = np.diff(c_coarse, axis=0)
        tv_reg = self.regularization * (np.sum(np.abs(grad_x)) + np.sum(np.abs(grad_y)))

        total = total_misfit + tv_reg

        self.n_evals += 1
        self.history.append(total)

        if self.n_evals % 10 == 0:
            print(f"  Eval {self.n_evals}: misfit={total_misfit:.4e}, TV={tv_reg:.4e}, total={total:.4e}")

        return total

    def get_full_model(self, c_flat: np.ndarray) -> np.ndarray:
        """Convert optimization variables to full model."""
        c_coarse = c_flat.reshape(self.n_inv, self.n_inv)
        c_coarse = np.clip(c_coarse, self.c_min, self.c_max)
        return np.clip(self._interpolate(c_coarse), self.c_min, self.c_max)


def run_fwi(
    c_true: np.ndarray,
    c_init: np.ndarray,
    dx: float,
    dt: float,
    nt: int,
    sources: list[tuple[int, int]],
    source_wavelet: np.ndarray,
    receiver_coords: list[tuple[int, int]],
    max_iter: int = 50,
    regularization: float = 0.1,
    n_inv: int = 6,  # Coarse inversion grid size
) -> tuple[np.ndarray, dict]:
    """Run FWI optimization with coarse parameterization."""
    ny, nx = c_true.shape

    print("Generating observed data from true model...")
    d_obs_list = []
    for i_src, (sx, sy) in enumerate(sources):
        d_obs = forward_modeling(
            c_true, dx, dt, nt, sx, sy, source_wavelet, receiver_coords
        )
        d_obs_list.append(d_obs)
        if i_src == 0:
            print(f"  Observed data shape: {d_obs.shape}")
            print(f"  Observed data range: [{d_obs.min():.4e}, {d_obs.max():.4e}]")
    print(f"  Generated data for {len(sources)} sources")

    # Create objective with coarse parameterization
    print(f"\nUsing coarse inversion grid: {n_inv}×{n_inv} = {n_inv*n_inv} parameters")
    objective = FWIObjective(
        d_obs_list=d_obs_list,
        dx=dx,
        dt=dt,
        nt=nt,
        sources=sources,
        source_wavelet=source_wavelet,
        receiver_coords=receiver_coords,
        nx=nx,
        ny=ny,
        n_inv=n_inv,
        regularization=regularization,
    )

    # Initial model on coarse grid
    c_init_coarse = np.ones((n_inv, n_inv)) * np.mean(c_init)
    c_init_flat = c_init_coarse.flatten()

    # Initial evaluation
    print("\nInitial model evaluation...")
    init_misfit = objective(c_init_flat)
    print(f"Initial misfit: {init_misfit:.4e}")

    # L-BFGS-B optimization
    print(f"\nRunning L-BFGS-B optimization (max {max_iter} iterations)...")
    start_time = time.time()

    bounds = [(objective.c_min, objective.c_max)] * len(c_init_flat)

    result = minimize(
        objective,
        c_init_flat,
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": max_iter,
            "maxfun": max_iter * 10,
            "ftol": 1e-8,
            "gtol": 1e-6,
            "disp": True,
        },
    )

    elapsed = time.time() - start_time

    # Get full model from coarse parameters
    c_inverted = objective.get_full_model(result.x)

    info = {
        "n_iterations": result.nit,
        "n_function_evals": objective.n_evals,
        "final_misfit": float(result.fun),
        "success": result.success,
        "elapsed_time_s": elapsed,
        "history": objective.history,
    }

    print("\nOptimization complete!")
    print(f"  Iterations: {result.nit}")
    print(f"  Function evaluations: {objective.n_evals}")
    print(f"  Final misfit: {result.fun:.4e}")
    print(f"  Elapsed time: {elapsed:.1f} s")

    return c_inverted, info


def compute_metrics(c_true: np.ndarray, c_pred: np.ndarray) -> dict:
    """Compute comparison metrics."""
    # Flatten for correlation
    true_flat = c_true.flatten()
    pred_flat = c_pred.flatten()

    # Correlation
    correlation = np.corrcoef(true_flat, pred_flat)[0, 1]

    # Variance ratio
    true_var = np.var(true_flat)
    pred_var = np.var(pred_flat)
    variance_ratio = (pred_var / true_var) * 100 if true_var > 0 else 0

    # RMSE
    rmse = np.sqrt(np.mean((c_true - c_pred) ** 2))

    # Mean absolute error
    mae = np.mean(np.abs(c_true - c_pred))

    return {
        "correlation": float(correlation),
        "variance_ratio_pct": float(variance_ratio),
        "rmse_km_s": float(rmse),
        "mae_km_s": float(mae),
        "pred_mean": float(np.mean(c_pred)),
        "pred_std": float(np.std(c_pred)),
        "true_mean": float(np.mean(c_true)),
        "true_std": float(np.std(c_true)),
    }


def plot_comparison(
    c_true: np.ndarray,
    c_fwi: np.ndarray,
    metrics: dict,
    domain_size: float,
    output_path: Path,
):
    """Create comparison figure."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    extent = [0, domain_size, 0, domain_size]
    vmin, vmax = c_true.min(), c_true.max()

    # True model
    im0 = axes[0].imshow(c_true, extent=extent, origin="lower", cmap="seismic", vmin=vmin, vmax=vmax)
    axes[0].set_title("Ground Truth $c_S$ (km/s)")
    axes[0].set_xlabel("X (km)")
    axes[0].set_ylabel("Y (km)")
    plt.colorbar(im0, ax=axes[0])

    # FWI result
    im1 = axes[1].imshow(c_fwi, extent=extent, origin="lower", cmap="seismic", vmin=vmin, vmax=vmax)
    axes[1].set_title(f"FWI Result (r={metrics['correlation']:.3f})")
    axes[1].set_xlabel("X (km)")
    axes[1].set_ylabel("Y (km)")
    plt.colorbar(im1, ax=axes[1])

    # Difference
    diff = c_fwi - c_true
    vdiff = max(abs(diff.min()), abs(diff.max()))
    im2 = axes[2].imshow(diff, extent=extent, origin="lower", cmap="RdBu_r", vmin=-vdiff, vmax=vdiff)
    axes[2].set_title(f"Difference (RMSE={metrics['rmse_km_s']:.3f} km/s)")
    axes[2].set_xlabel("X (km)")
    axes[2].set_ylabel("Y (km)")
    plt.colorbar(im2, ax=axes[2])

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="FWI baseline for checkerboard test")
    parser.add_argument("--block-size", type=float, default=25.0, help="Block size in km")
    parser.add_argument("--contrast", type=float, default=0.2, help="Velocity contrast")
    parser.add_argument("--domain-size", type=float, default=100.0, help="Domain size in km")
    parser.add_argument("--grid-spacing", type=float, default=2.0, help="Grid spacing in km")
    parser.add_argument("--time-max", type=float, default=20.0, help="Max simulation time")
    parser.add_argument("--dt", type=float, default=0.01, help="Time step in s")
    parser.add_argument("--f0", type=float, default=0.5, help="Source frequency in Hz")
    parser.add_argument("--max-iter", type=int, default=30, help="Max L-BFGS iterations")
    parser.add_argument("--regularization", type=float, default=0.05, help="TV regularization")
    parser.add_argument("--output-dir", type=str, default="artifacts", help="Output directory")
    args = parser.parse_args()

    print("=" * 60)
    print("FWI BASELINE FOR CHECKERBOARD TEST")
    print("=" * 60)

    # Grid setup
    dx = args.grid_spacing
    nx = int(args.domain_size / dx)
    ny = int(args.domain_size / dx)
    nt = int(args.time_max / args.dt)

    print(f"Domain: {args.domain_size} km × {args.domain_size} km")
    print(f"Grid: {nx} × {ny} points, dx = {dx} km")
    print(f"Time steps: {nt}, dt = {args.dt} s")

    # Create true model (S-wave velocity for comparison with PINN dispersion results)
    print("\nCreating checkerboard model...")
    c_true = create_checkerboard_model(
        nx, ny, args.block_size, dx, c_bg=2.0, contrast=args.contrast
    )
    print(f"True velocity range: [{c_true.min():.2f}, {c_true.max():.2f}] km/s")

    # Initial model (homogeneous)
    c_init = np.ones((ny, nx)) * 2.0
    print(f"Initial model: constant {c_init.mean():.2f} km/s")

    # Source position (center)
    # Note: Multi-source FWI would give better results but is computationally expensive
    # with finite-difference gradient estimation. For a quick baseline, we use a single source.
    sources = [(nx // 2, ny // 2)]
    print(f"Sources: {len(sources)} position (center)")

    # Receiver grid - dense coverage (every 2-3 grid points, avoiding edges)
    receiver_coords = []
    receiver_spacing = max(2, nx // 15)  # Ensure at least ~15x15 receivers if possible
    margin = max(2, nx // 10)
    for iy in range(margin, ny - margin, receiver_spacing):
        for ix in range(margin, nx - margin, receiver_spacing):
            receiver_coords.append((ix, iy))
    print(f"Receivers: {len(receiver_coords)}")

    # Source wavelet
    t = np.arange(nt) * args.dt
    source_wavelet = ricker_wavelet(args.f0, t)

    # Run FWI
    c_fwi, info = run_fwi(
        c_true=c_true,
        c_init=c_init,
        dx=dx,
        dt=args.dt,
        nt=nt,
        sources=sources,
        source_wavelet=source_wavelet,
        receiver_coords=receiver_coords,
        max_iter=args.max_iter,
        regularization=args.regularization,
    )

    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_metrics(c_true, c_fwi)
    print(f"  Correlation: {metrics['correlation']:.4f}")
    print(f"  Variance ratio: {metrics['variance_ratio_pct']:.1f}%")
    print(f"  RMSE: {metrics['rmse_km_s']:.4f} km/s")

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "method": "FWI (L-BFGS-B)",
        "parameters": {
            "block_size_km": args.block_size,
            "contrast": args.contrast,
            "domain_size_km": args.domain_size,
            "grid_spacing_km": args.grid_spacing,
            "n_sources": len(sources),
            "n_receivers": len(receiver_coords),
            "max_iterations": args.max_iter,
            "regularization": args.regularization,
        },
        "metrics": metrics,
        "optimization": {
            "n_iterations": info["n_iterations"],
            "n_function_evals": info["n_function_evals"],
            "elapsed_time_s": info["elapsed_time_s"],
            "converged": info["success"],
        },
    }

    json_path = output_dir / "fwi_baseline_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results: {json_path}")

    # Save figure
    fig_path = Path(ROOT) / "figures" / "fwi_baseline_comparison.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plot_comparison(c_true, c_fwi, metrics, args.domain_size, fig_path)

    # Summary
    print("\n" + "=" * 60)
    print("FWI BASELINE RESULTS SUMMARY")
    print("=" * 60)
    print("Method: Traditional FWI (L-BFGS-B optimization)")
    print(f"Data: {len(sources)} sources × {len(receiver_coords)} receivers × {nt} time steps")
    print(f"Correlation (r): {metrics['correlation']:.4f}")
    print(f"Variance recovery: {metrics['variance_ratio_pct']:.1f}%")
    print(f"RMSE: {metrics['rmse_km_s']:.4f} km/s")
    print(f"Runtime: {info['elapsed_time_s']:.1f} s")
    print("=" * 60)


if __name__ == "__main__":
    main()
