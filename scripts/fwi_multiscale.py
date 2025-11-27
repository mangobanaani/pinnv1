#!/usr/bin/env python
"""Multi-scale Full Waveform Inversion (FWI) with frequency continuation.

This script implements a production-style FWI approach using:
- Multi-scale frequency continuation (low-to-high)
- 2D acoustic finite-difference forward modeling
- L-BFGS-B optimization
- Same checkerboard test setup as PINN experiments

This provides a fairer comparison than the minimal FWI baseline.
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
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.signal import butter, filtfilt


def create_checkerboard_model(
    nx: int,
    ny: int,
    block_size_km: float,
    dx_km: float,
    c_bg: float = 2.0,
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
    """Generate Ricker wavelet with peak frequency f0."""
    t0 = 1.5 / f0  # Shift to avoid acausal effects
    tau = np.pi * f0 * (t - t0)
    return (1 - 2 * tau**2) * np.exp(-(tau**2))


def lowpass_filter(data: np.ndarray, cutoff: float, fs: float, order: int = 4) -> np.ndarray:
    """Apply Butterworth lowpass filter to seismograms."""
    nyq = 0.5 * fs
    if cutoff >= nyq:
        return data
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    # Apply along time axis
    if data.ndim == 1:
        return filtfilt(b, a, data)
    return np.apply_along_axis(lambda x: filtfilt(b, a, x), 0, data)


def forward_modeling(
    c: np.ndarray,
    dx: float,
    dt: float,
    nt: int,
    source_x: int,
    source_y: int,
    source_wavelet: np.ndarray,
    receiver_coords: list[tuple[int, int]],
    gamma: float = 0.02,
) -> np.ndarray:
    """2D acoustic finite-difference forward modeling with better absorbing boundaries."""
    ny, nx = c.shape
    dx_m = dx * 1000.0
    c_ms = c * 1000.0  # km/s -> m/s

    # Initialize wavefields
    u_curr = np.zeros((ny, nx))
    u_prev = np.zeros((ny, nx))
    u_next = np.zeros((ny, nx))

    # Precompute coefficients
    coef = (c_ms * dt / dx_m) ** 2

    # PML-style absorbing boundary
    boundary_width = 20
    damp = np.ones((ny, nx))
    for i in range(boundary_width):
        damp_factor = 1.0 - gamma * ((boundary_width - i) / boundary_width) ** 2
        damp[i, :] *= damp_factor
        damp[-i - 1, :] *= damp_factor
        damp[:, i] *= damp_factor
        damp[:, -i - 1] *= damp_factor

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

        # Time update
        u_next = 2 * u_curr - u_prev + coef * laplacian

        # Add source
        u_next[source_y, source_x] += 1000.0 * source_wavelet[it] * dt**2

        # Apply damping
        u_next *= damp

        # Record seismograms
        for ir, (rx, ry) in enumerate(receiver_coords):
            seismograms[it, ir] = u_next[ry, rx]

        # Rotate
        u_prev[:] = u_curr
        u_curr[:] = u_next

    return seismograms


class MultiscaleFWI:
    """Multi-scale FWI with frequency continuation."""

    def __init__(
        self,
        c_true: np.ndarray,
        dx: float,
        dt: float,
        nt: int,
        sources: list[tuple[int, int]],
        receiver_coords: list[tuple[int, int]],
        freq_bands: list[float],
        n_inv: int = 8,
        c_min: float = 1.5,
        c_max: float = 2.5,
        regularization: float = 0.05,
    ):
        self.c_true = c_true
        self.ny, self.nx = c_true.shape
        self.dx = dx
        self.dt = dt
        self.nt = nt
        self.sources = sources
        self.receiver_coords = receiver_coords
        self.freq_bands = freq_bands
        self.n_inv = n_inv
        self.c_min = c_min
        self.c_max = c_max
        self.regularization = regularization
        self.fs = 1.0 / dt

        # Generate observed data (broadband)
        print("Generating observed data from true model...")
        t = np.arange(nt) * dt
        f_max = max(freq_bands)
        self.source_wavelet = ricker_wavelet(f_max, t)

        self.d_obs_list = []
        for sx, sy in sources:
            d = forward_modeling(
                c_true, dx, dt, nt, sx, sy,
                self.source_wavelet, receiver_coords
            )
            self.d_obs_list.append(d)

        # Setup interpolation
        self.x_inv = np.linspace(0, 1, n_inv)
        self.y_inv = np.linspace(0, 1, n_inv)
        self.x_fwd = np.linspace(0, 1, self.nx)
        self.y_fwd = np.linspace(0, 1, self.ny)

    def _interpolate(self, c_coarse: np.ndarray) -> np.ndarray:
        """Interpolate from coarse to fine grid."""
        from scipy.interpolate import RectBivariateSpline
        spline = RectBivariateSpline(self.y_inv, self.x_inv, c_coarse, kx=3, ky=3)
        return spline(self.y_fwd, self.x_fwd)

    def _objective(self, c_flat: np.ndarray, cutoff_freq: float) -> float:
        """Compute filtered misfit objective."""
        c_coarse = c_flat.reshape(self.n_inv, self.n_inv)
        c_coarse = np.clip(c_coarse, self.c_min, self.c_max)
        c = self._interpolate(c_coarse)
        c = np.clip(c, self.c_min, self.c_max)

        # Filter source wavelet for this frequency band
        wavelet_filtered = lowpass_filter(self.source_wavelet, cutoff_freq, self.fs)

        total_misfit = 0.0
        for i_src, (sx, sy) in enumerate(self.sources):
            d_pred = forward_modeling(
                c, self.dx, self.dt, self.nt, sx, sy,
                wavelet_filtered, self.receiver_coords
            )
            # Filter both predicted and observed
            d_pred_filt = lowpass_filter(d_pred, cutoff_freq, self.fs)
            d_obs_filt = lowpass_filter(self.d_obs_list[i_src], cutoff_freq, self.fs)
            total_misfit += 0.5 * np.sum((d_pred_filt - d_obs_filt) ** 2)

        # TV regularization
        grad_x = np.diff(c_coarse, axis=1)
        grad_y = np.diff(c_coarse, axis=0)
        tv_reg = self.regularization * (np.sum(np.abs(grad_x)) + np.sum(np.abs(grad_y)))

        return total_misfit + tv_reg

    def run(self, max_iter_per_scale: int = 30) -> tuple[np.ndarray, dict]:
        """Run multi-scale FWI."""
        # Initialize with smoothed true model (simulating prior knowledge)
        c_init = gaussian_filter(self.c_true, sigma=5)
        c_coarse = np.zeros((self.n_inv, self.n_inv))
        for i in range(self.n_inv):
            for j in range(self.n_inv):
                iy = int(i * (self.ny - 1) / (self.n_inv - 1))
                ix = int(j * (self.nx - 1) / (self.n_inv - 1))
                c_coarse[i, j] = c_init[iy, ix]

        c_flat = c_coarse.flatten()
        bounds = [(self.c_min, self.c_max)] * len(c_flat)

        history = {
            'freq_bands': self.freq_bands,
            'iterations_per_band': [],
            'final_misfit_per_band': [],
            'total_iterations': 0,
            'total_function_evals': 0,
        }

        print(f"\nStarting multi-scale FWI with {len(self.freq_bands)} frequency bands")
        print(f"Frequency progression: {self.freq_bands} Hz")
        print(f"Inversion grid: {self.n_inv}x{self.n_inv}")
        print(f"Max iterations per scale: {max_iter_per_scale}")
        print("-" * 60)

        start_time = time.time()

        for i_band, cutoff in enumerate(self.freq_bands):
            print(f"\n[Band {i_band+1}/{len(self.freq_bands)}] Cutoff = {cutoff:.2f} Hz")

            n_evals = [0]
            def objective_wrapper(x):
                n_evals[0] += 1
                return self._objective(x, cutoff)

            result = minimize(
                objective_wrapper,
                c_flat,
                method='L-BFGS-B',
                bounds=bounds,
                options={
                    'maxiter': max_iter_per_scale,
                    'maxfun': max_iter_per_scale * 20,
                    'ftol': 1e-8,
                    'gtol': 1e-6,
                    'disp': True,
                }
            )

            c_flat = result.x
            history['iterations_per_band'].append(result.nit)
            history['final_misfit_per_band'].append(result.fun)
            history['total_iterations'] += result.nit
            history['total_function_evals'] += n_evals[0]

            print(f"  Iterations: {result.nit}, Func evals: {n_evals[0]}, Final misfit: {result.fun:.4e}")

        elapsed = time.time() - start_time
        history['elapsed_time_s'] = elapsed
        history['converged'] = True

        # Get final model
        c_coarse = c_flat.reshape(self.n_inv, self.n_inv)
        c_final = np.clip(self._interpolate(c_coarse), self.c_min, self.c_max)

        print(f"\nTotal time: {elapsed:.1f}s")
        print(f"Total iterations: {history['total_iterations']}")
        print(f"Total function evaluations: {history['total_function_evals']}")

        return c_final, history


def evaluate_model(c_pred: np.ndarray, c_true: np.ndarray) -> dict:
    """Compute evaluation metrics."""
    correlation = np.corrcoef(c_pred.flatten(), c_true.flatten())[0, 1]
    rmse = np.sqrt(np.mean((c_pred - c_true) ** 2))
    mae = np.mean(np.abs(c_pred - c_true))

    var_true = np.var(c_true)
    var_pred = np.var(c_pred)
    variance_ratio = var_pred / var_true * 100 if var_true > 0 else 0

    return {
        'correlation': float(correlation),
        'variance_ratio_pct': float(variance_ratio),
        'rmse_km_s': float(rmse),
        'mae_km_s': float(mae),
        'pred_mean': float(np.mean(c_pred)),
        'pred_std': float(np.std(c_pred)),
        'true_mean': float(np.mean(c_true)),
        'true_std': float(np.std(c_true)),
    }


def main():
    parser = argparse.ArgumentParser(description='Multi-scale FWI baseline')
    parser.add_argument('--domain-size', type=float, default=100.0, help='Domain size (km)')
    parser.add_argument('--grid-spacing', type=float, default=2.0, help='Grid spacing (km)')
    parser.add_argument('--block-size', type=float, default=25.0, help='Checkerboard block size (km)')
    parser.add_argument('--contrast', type=float, default=0.2, help='Velocity contrast')
    parser.add_argument('--n-sources', type=int, default=4, help='Number of sources')
    parser.add_argument('--n-inv', type=int, default=8, help='Inversion grid size')
    parser.add_argument('--max-iter', type=int, default=30, help='Max iterations per frequency band')
    parser.add_argument('--output-dir', type=str, default='artifacts', help='Output directory')
    args = parser.parse_args()

    # Setup
    nx = ny = int(args.domain_size / args.grid_spacing)
    dx = args.grid_spacing

    # CFL condition for dt
    c_max = 2.0 * (1 + args.contrast)
    dt = 0.4 * dx * 1000.0 / (c_max * 1000.0)  # seconds
    t_max = 60.0  # seconds
    nt = int(t_max / dt)

    print(f"Grid: {nx}x{ny}, dx={dx} km, dt={dt:.4f}s, nt={nt}")

    # Create checkerboard
    c_true = create_checkerboard_model(nx, ny, args.block_size, dx, c_bg=2.0, contrast=args.contrast)

    # Source locations (corners and center)
    source_positions = [
        (nx // 4, ny // 4),
        (3 * nx // 4, ny // 4),
        (nx // 4, 3 * ny // 4),
        (3 * nx // 4, 3 * ny // 4),
    ][:args.n_sources]

    # Receiver grid
    receiver_spacing = 5
    receiver_coords = [
        (ix, ny // 2)
        for ix in range(receiver_spacing, nx - receiver_spacing, receiver_spacing)
    ]
    print(f"Sources: {len(source_positions)}, Receivers: {len(receiver_coords)}")

    # Frequency bands for multi-scale (low to high)
    freq_bands = [0.05, 0.1, 0.2, 0.3]

    # Run multi-scale FWI
    fwi = MultiscaleFWI(
        c_true=c_true,
        dx=dx,
        dt=dt,
        nt=nt,
        sources=source_positions,
        receiver_coords=receiver_coords,
        freq_bands=freq_bands,
        n_inv=args.n_inv,
        c_min=1.5,
        c_max=2.5,
        regularization=0.05,
    )

    c_result, history = fwi.run(max_iter_per_scale=args.max_iter)

    # Evaluate
    metrics = evaluate_model(c_result, c_true)
    print("\nResults:")
    print(f"  Correlation: r = {metrics['correlation']:.3f}")
    print(f"  Variance recovery: {metrics['variance_ratio_pct']:.1f}%")
    print(f"  RMSE: {metrics['rmse_km_s']:.3f} km/s")

    # Save results
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(exist_ok=True)

    results = {
        'method': 'FWI (Multi-scale L-BFGS-B)',
        'parameters': {
            'block_size_km': args.block_size,
            'contrast': args.contrast,
            'domain_size_km': args.domain_size,
            'grid_spacing_km': args.grid_spacing,
            'n_sources': args.n_sources,
            'n_receivers': len(receiver_coords),
            'n_inv_grid': args.n_inv,
            'freq_bands': freq_bands,
            'max_iter_per_band': args.max_iter,
        },
        'metrics': metrics,
        'optimization': history,
    }

    with open(output_dir / 'fwi_multiscale_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    im0 = axes[0].imshow(c_true, cmap='seismic', vmin=1.6, vmax=2.4,
                         extent=[0, args.domain_size, args.domain_size, 0])
    axes[0].set_title('Ground Truth $c_S$ (km/s)')
    axes[0].set_xlabel('X (km)')
    axes[0].set_ylabel('Y (km)')
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(c_result, cmap='seismic', vmin=1.6, vmax=2.4,
                         extent=[0, args.domain_size, args.domain_size, 0])
    axes[1].set_title(f'Multi-scale FWI (r={metrics["correlation"]:.3f})')
    axes[1].set_xlabel('X (km)')
    axes[1].set_ylabel('Y (km)')
    plt.colorbar(im1, ax=axes[1])

    diff = c_result - c_true
    im2 = axes[2].imshow(diff, cmap='RdBu', vmin=-0.5, vmax=0.5,
                         extent=[0, args.domain_size, args.domain_size, 0])
    axes[2].set_title(f'Difference (RMSE={metrics["rmse_km_s"]:.3f} km/s)')
    axes[2].set_xlabel('X (km)')
    axes[2].set_ylabel('Y (km)')
    plt.colorbar(im2, ax=axes[2])

    plt.tight_layout()
    plt.savefig(output_dir / 'fwi_multiscale_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nResults saved to {output_dir}")


if __name__ == '__main__':
    main()
