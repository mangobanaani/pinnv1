#!/usr/bin/env python
"""Plot energy conservation validation for heterogeneous media PINN checkpoint.

This script validates energy conservation for the heterogeneous media implementation,
demonstrating physical consistency of the PINN solution with spatially-varying wave velocities.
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

from pinn_warning.energy_utils import calculate_energy_timeseries
from pinn_warning.features import FourierFeatures, FourierFeaturesConfig
from pinn_warning.model_mcdo import PINNModel


def create_heterogeneous_velocity_functions(
    device: torch.device,
    velocity_type: str = "smooth",
) -> tuple[callable, callable]:
    """Create spatially-varying velocity functions for heterogeneous media.

    Args:
        device: Torch device
        velocity_type: Type of heterogeneity ('smooth', 'layered', 'gaussian')

    Returns:
        Tuple of (cP_func, cS_func) callable functions
    """
    if velocity_type == "smooth":
        # Smooth gradient from 5.5 to 6.5 km/s for P-wave
        def cP_func(x):
            x_norm = (x - x.min()) / (x.max() - x.min() + 1e-8)
            return 5.5 + 1.0 * torch.sin(2 * np.pi * x_norm)

        def cS_func(x):
            x_norm = (x - x.min()) / (x.max() - x.min() + 1e-8)
            return 3.0 + 0.5 * torch.sin(2 * np.pi * x_norm)

    elif velocity_type == "layered":
        # Two-layer medium with discontinuity
        def cP_func(x):
            mask = x < (x.max() - x.min()) / 2
            result = torch.where(
                mask, torch.tensor(5.8, device=device), torch.tensor(6.2, device=device)
            )
            return result.reshape_as(x)

        def cS_func(x):
            mask = x < (x.max() - x.min()) / 2
            result = torch.where(
                mask, torch.tensor(3.2, device=device), torch.tensor(3.8, device=device)
            )
            return result.reshape_as(x)

    elif velocity_type == "gaussian":
        # Gaussian anomaly in the middle
        def cP_func(x):
            center = (x.max() + x.min()) / 2
            width = (x.max() - x.min()) / 10
            anomaly = 0.5 * torch.exp(-((x - center) ** 2) / (2 * width**2))
            return 6.0 - anomaly

        def cS_func(x):
            center = (x.max() + x.min()) / 2
            width = (x.max() - x.min()) / 10
            anomaly = 0.3 * torch.exp(-((x - center) ** 2) / (2 * width**2))
            return 3.5 - anomaly

    else:
        # Default: constant velocities
        def cP_func(x):
            return torch.full_like(x, 6.0)

        def cS_func(x):
            return torch.full_like(x, 3.5)

    return cP_func, cS_func


def load_heterogeneous_checkpoint(checkpoint_path: str, device: torch.device):
    """Load heterogeneous media PINN checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        device: Torch device

    Returns:
        Tuple of (model, checkpoint_data)
    """
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config = checkpoint.get("config", {})

    # Extract model configuration
    hidden_dim = config.get("hidden_dim", 256)
    depth = config.get("depth", 8)
    dropout_rate = config.get("dropout_rate", 0.0)
    fourier_freqs = config.get("fourier_freqs", 128)
    fourier_sigma = config.get("fourier_sigma", 10.0)

    print("Model configuration:")
    print(f"  Hidden dim: {hidden_dim}")
    print(f"  Depth: {depth}")
    print(f"  Dropout rate: {dropout_rate}")
    print(f"  Fourier frequencies: {fourier_freqs}")
    print(f"  Fourier sigma: {fourier_sigma}")

    # Create Fourier features
    ff = None
    if fourier_freqs > 0:
        ff_cfg = FourierFeaturesConfig(
            enabled=True,
            num_frequencies=fourier_freqs,
            sigma=fourier_sigma,
        )
        # Determine input dimension from checkpoint
        input_dim = config.get("input_dim", 7)  # Default for real earthquake data
        ff = FourierFeatures(ff_cfg, input_dim=input_dim)

        # Restore Fourier basis if available
        if "fourier_basis" in checkpoint:
            ff._basis = checkpoint["fourier_basis"].to(device)

    # Create model
    model = PINNModel(
        input_dim=config.get("input_dim", 7),
        hidden_dim=hidden_dim,
        depth=depth,
        dropout_rate=dropout_rate,
        fourier_features=ff,
    )

    # Load state
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    return model, checkpoint


def plot_energy_conservation_heterogeneous(
    checkpoint_path: str,
    output_path: str,
    velocity_type: str = "smooth",
    domain_x: tuple[float, float] = (0.0, 120.0),
    t_max: float = 30.0,
    n_x: int = 500,
    n_t: int = 100,
    device_name: str | None = None,
):
    """Plot energy conservation for heterogeneous media PINN.

    Args:
        checkpoint_path: Path to trained checkpoint
        output_path: Where to save the figure
        velocity_type: Type of velocity heterogeneity
        domain_x: Spatial domain (km)
        t_max: Maximum time (s)
        n_x: Spatial resolution
        n_t: Temporal resolution
        device_name: Device name
    """
    # Setup device
    if device_name:
        device = torch.device(device_name)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")
    print(f"Velocity heterogeneity type: {velocity_type}")
    print()

    # Load model
    model, checkpoint = load_heterogeneous_checkpoint(checkpoint_path, device)

    # Extract earthquake metadata from checkpoint if available
    metadata = checkpoint.get("metadata", {})
    epicenter_x = metadata.get("epicenter_x", 126.74)
    epicenter_y = metadata.get("epicenter_y", 6.89)
    magnitude = metadata.get("magnitude", 6.6)
    depth_km = metadata.get("depth", 14.0)

    print("\nEarthquake metadata:")
    print(f"  Epicenter: ({epicenter_x:.2f}, {epicenter_y:.2f})")
    print(f"  Magnitude: {magnitude:.1f}")
    print(f"  Depth: {depth_km:.1f} km")

    # Create heterogeneous velocity functions
    cP_func, cS_func = create_heterogeneous_velocity_functions(device, velocity_type)

    # Create spatial and temporal grids
    # For real earthquake model, x_grid represents station x-coordinate along a transect
    x_grid = torch.linspace(domain_x[0], domain_x[1], n_x, device=device)
    t_grid = torch.linspace(0.0, t_max, n_t, device=device)

    print(f"\nComputing energy conservation with {n_x} spatial points and {n_t} time steps...")
    print("This may take a few minutes...")

    # Calculate energy time series
    E_total = calculate_energy_timeseries(
        model=model,
        x_grid=x_grid,
        t_grid=t_grid,
        cP_func=cP_func,
        cS_func=cS_func,
        device=device,
        rho=1.0,  # Normalized density
        station_y=epicenter_y,  # Station y-coordinate at epicenter latitude
        epicenter_x=epicenter_x,
        epicenter_y=epicenter_y,
        magnitude=magnitude,
        depth=depth_km,
    )

    # Convert to numpy
    E_total_np = E_total.detach().cpu().numpy()
    t_np = t_grid.cpu().numpy()

    # Normalize to initial energy
    E_normalized = E_total_np / E_total_np[0]

    # Compute statistics
    mean_energy = np.mean(E_normalized)
    std_energy = np.std(E_normalized)
    max_deviation = np.max(np.abs(E_normalized - 1.0))
    final_energy = E_normalized[-1]

    print("\n" + "=" * 70)
    print("ENERGY CONSERVATION ANALYSIS - HETEROGENEOUS MEDIA")
    print("=" * 70)
    print(f"Initial energy E(0): {E_total_np[0]:.6e}")
    print(f"Final energy E(T): {E_total_np[-1]:.6e}")
    print(f"Mean normalized energy: {mean_energy:.6f}")
    print(f"Standard deviation: {std_energy:.6f}")
    print(f"Maximum deviation: {max_deviation:.6f} ({max_deviation*100:.3f}%)")
    print(f"Energy at t={t_max:.1f}s: {final_energy:.6f} ({(final_energy-1)*100:.3f}% change)")

    # Determine if energy is conserved (within reasonable tolerance for heterogeneous media)
    tolerance = 0.05  # 5% tolerance for heterogeneous media
    if max_deviation < tolerance:
        print(f"✓ PASS: Energy conserved within {tolerance*100:.1f}% tolerance")
    else:
        print(
            f"✗ WARNING: Energy deviation {max_deviation*100:.2f}% exceeds {tolerance*100:.1f}% tolerance"
        )

    print("=" * 70)

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # Plot 1: Energy conservation over time
    ax1.plot(
        t_np,
        E_normalized,
        label=f"Heterogeneous Media ({velocity_type})",
        color="#1f77b4",
        linewidth=2,
    )

    # Reference line for perfect conservation
    ax1.axhline(
        1.0,
        color="red",
        linestyle="--",
        linewidth=1.5,
        alpha=0.7,
        label="Perfect Conservation",
    )

    # Tolerance band
    ax1.fill_between(
        t_np,
        1 - tolerance,
        1 + tolerance,
        color="green",
        alpha=0.1,
        label=f"±{tolerance*100:.1f}% Tolerance",
    )

    ax1.set_title("Energy Conservation in Heterogeneous Media", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Time (s)", fontsize=12)
    ax1.set_ylabel("Normalized Energy E(t)/E(0)", fontsize=12)
    ax1.set_ylim(max(0.8, E_normalized.min() - 0.05), min(1.2, E_normalized.max() + 0.05))
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="best", fontsize=10)

    # Plot 2: Velocity profile
    x_plot = torch.linspace(domain_x[0], domain_x[1], 200, device=device)
    cp_profile = cP_func(x_plot).cpu().numpy()
    cs_profile = cS_func(x_plot).cpu().numpy()
    x_plot_np = x_plot.cpu().numpy()

    ax2.plot(x_plot_np, cp_profile, label="P-wave velocity", color="blue", linewidth=2)
    ax2.plot(x_plot_np, cs_profile, label="S-wave velocity", color="orange", linewidth=2)
    ax2.set_title(
        f"Heterogeneous Velocity Profile ({velocity_type})", fontsize=14, fontweight="bold"
    )
    ax2.set_xlabel("Position (km)", fontsize=12)
    ax2.set_ylabel("Wave Velocity (km/s)", fontsize=12)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="best", fontsize=10)

    # Add text box with statistics
    textstr = f"Max Deviation: {max_deviation*100:.2f}%\nFinal Energy: {final_energy:.4f}"
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
    ax1.text(
        0.02,
        0.15,
        textstr,
        transform=ax1.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=props,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Plot energy conservation for heterogeneous media PINN"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained heterogeneous PINN checkpoint",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="figures/energy_conservation_heterogeneous.png",
        help="Output path for figure",
    )
    parser.add_argument(
        "--velocity-type",
        type=str,
        default="smooth",
        choices=["smooth", "layered", "gaussian", "constant"],
        help="Type of velocity heterogeneity",
    )
    parser.add_argument("--domain-x-min", type=float, default=0.0, help="Spatial domain min (km)")
    parser.add_argument("--domain-x-max", type=float, default=120.0, help="Spatial domain max (km)")
    parser.add_argument("--t-max", type=float, default=30.0, help="Maximum time (s)")
    parser.add_argument("--n-x", type=int, default=500, help="Spatial resolution")
    parser.add_argument("--n-t", type=int, default=100, help="Temporal resolution")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu/cuda/mps)")

    args = parser.parse_args()

    # Ensure output directory exists
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    plot_energy_conservation_heterogeneous(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        velocity_type=args.velocity_type,
        domain_x=(args.domain_x_min, args.domain_x_max),
        t_max=args.t_max,
        n_x=args.n_x,
        n_t=args.n_t,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
