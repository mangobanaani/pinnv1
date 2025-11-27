#!/usr/bin/env python
"""Generate synthetic P-wave first-arrival travel time observations.

This script computes theoretical P-wave travel times from the checkerboard
velocity model using the Eikonal equation solver. The travel times serve as
complementary constraints to dispersion curves for joint inversion.

Key features:
- Dense spatial sampling (100x100 receiver grid)
- Multiple source locations for ray path coverage
- Realistic observation noise (0.05s std dev)
- Compatible format for PINN training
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

from src.physics.eikonal_solver import extract_travel_times_at_receivers, solve_eikonal_2d


def create_receiver_grid(
    domain_size: float = 100.0,
    n_receivers_per_dim: int = 10,
    margin: float = 5.0,
) -> np.ndarray:
    """Create a regular grid of seismic receivers.

    Args:
        domain_size: Domain size in km
        n_receivers_per_dim: Number of receivers along each dimension
        margin: Margin from domain edges in km

    Returns:
        receivers: (N, 2) array of (x, y) receiver coordinates in km
    """
    x = np.linspace(margin, domain_size - margin, n_receivers_per_dim)
    y = np.linspace(margin, domain_size - margin, n_receivers_per_dim)

    X, Y = np.meshgrid(x, y)
    receivers = np.column_stack([X.ravel(), Y.ravel()])

    return receivers


def generate_pwave_travel_times(
    checkerboard_path: Path,
    output_path: Path,
    figure_path: Path,
    n_receivers: int = 100,
    n_sources: int = 4,
    noise_std: float = 0.05,
    seed: int = 42,
):
    """Generate P-wave travel time observations from checkerboard model.

    Args:
        checkerboard_path: Path to checkerboard data file
        output_path: Path to save travel time observations
        figure_path: Path to save visualization
        n_receivers: Number of receivers (√n × √n grid)
        n_sources: Number of source locations
        noise_std: Travel time noise standard deviation (seconds)
        seed: Random seed for reproducibility
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    print("=" * 70)
    print("GENERATING P-WAVE TRAVEL TIME OBSERVATIONS")
    print("=" * 70)

    # Load checkerboard data
    print(f"\nLoading checkerboard model: {checkerboard_path}")
    data = torch.load(checkerboard_path, weights_only=False)

    c_P_true = data["ground_truth_c_P"].numpy()  # (ny, nx)
    c_S_true = data["ground_truth_c_S"].numpy()
    x_grid = data["x_grid"].numpy()
    y_grid = data["y_grid"].numpy()

    ny, nx = c_P_true.shape
    dx_km = x_grid[0, 1] - x_grid[0, 0]

    print(f"  Grid size: {nx} × {ny}")
    print(f"  Grid spacing: {dx_km:.2f} km")
    print(f"  c_P range: [{c_P_true.min():.2f}, {c_P_true.max():.2f}] km/s")
    print(f"  c_S range: [{c_S_true.min():.2f}, {c_S_true.max():.2f}] km/s")

    # Create receiver grid
    n_per_dim = int(np.sqrt(n_receivers))
    receivers = create_receiver_grid(domain_size=100.0, n_receivers_per_dim=n_per_dim, margin=5.0)

    n_receivers_actual = len(receivers)
    print("\nReceiver array:")
    print(f"  Grid: {n_per_dim} × {n_per_dim} = {n_receivers_actual} receivers")
    print("  Coverage: 5-95 km (avoiding edges)")

    # Create source locations (distributed across domain)
    # Use corners and center for good ray path coverage
    if n_sources == 4:
        sources = np.array(
            [
                [20.0, 20.0],  # SW
                [20.0, 80.0],  # NW
                [80.0, 20.0],  # SE
                [80.0, 80.0],  # NE
            ]
        )
    elif n_sources == 1:
        sources = np.array([[50.0, 50.0]])  # Center
    else:
        # Random sources
        sources = np.random.uniform(10, 90, size=(n_sources, 2))

    print(f"\nSource locations: {n_sources} sources")
    for i, (sx, sy) in enumerate(sources):
        print(f"  Source {i+1}: ({sx:.1f}, {sy:.1f}) km")

    # Generate travel times for each source
    print("\nComputing travel times...")

    all_travel_times = []
    all_source_indices = []
    all_receiver_indices = []

    x_coords = x_grid[0, :]
    y_coords = y_grid[:, 0]

    for src_idx, (src_x, src_y) in enumerate(tqdm(sources, desc="Sources")):
        # Convert physical coordinates to grid indices
        src_x_idx = int(src_x / dx_km)
        src_y_idx = int(src_y / dx_km)

        # Solve Eikonal equation for P-wave
        T_field = solve_eikonal_2d(c_P_true, source_loc=(src_x_idx, src_y_idx), dx=dx_km)

        # Extract travel times at receivers
        t_receivers = extract_travel_times_at_receivers(T_field, receivers, x_coords, y_coords)

        # Add realistic noise
        t_noisy = t_receivers + np.random.normal(0, noise_std, len(t_receivers))

        # Store
        all_travel_times.extend(t_noisy)
        all_source_indices.extend([src_idx] * n_receivers_actual)
        all_receiver_indices.extend(range(n_receivers_actual))

    # Convert to arrays
    travel_times_obs = np.array(all_travel_times)
    source_indices = np.array(all_source_indices)
    receiver_indices = np.array(all_receiver_indices)

    n_total = len(travel_times_obs)

    print(f"\n✓ Generated {n_total:,} travel time observations")
    print(f"  = {n_sources} sources × {n_receivers_actual} receivers")
    print(f"  Travel time range: {travel_times_obs.min():.2f} - {travel_times_obs.max():.2f} s")
    print(f"  Mean: {travel_times_obs.mean():.2f} s")
    print(f"  Std dev: {travel_times_obs.std():.2f} s")

    # Save data
    output_data = {
        "sources": torch.tensor(sources, dtype=torch.float32),
        "receivers": torch.tensor(receivers, dtype=torch.float32),
        "travel_times_obs": torch.tensor(travel_times_obs, dtype=torch.float32),
        "source_indices": torch.tensor(source_indices, dtype=torch.long),
        "receiver_indices": torch.tensor(receiver_indices, dtype=torch.long),
        "metadata": {
            "n_sources": n_sources,
            "n_receivers": n_receivers_actual,
            "n_observations": n_total,
            "noise_std_seconds": noise_std,
            "grid_spacing_km": dx_km,
            "velocity_model": "checkerboard_25km",
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_data, output_path)

    print(f"\n✓ Saved: {output_path}")
    print(f"  File size: {output_path.stat().st_size / 1024:.1f} KB")

    # Visualization
    print("\nCreating visualization...")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    extent = [0, 100, 0, 100]

    # Panel 1: P-wave velocity model + sources/receivers
    ax = axes[0, 0]
    im = ax.imshow(c_P_true, extent=extent, origin="lower", cmap="RdBu_r", aspect="auto")
    ax.scatter(
        sources[:, 0],
        sources[:, 1],
        c="yellow",
        s=200,
        marker="*",
        edgecolors="black",
        linewidths=2,
        label=f"Sources (N={n_sources})",
        zorder=10,
    )
    ax.scatter(
        receivers[:, 0],
        receivers[:, 1],
        c="black",
        s=20,
        alpha=0.5,
        label=f"Receivers (N={n_receivers_actual})",
        zorder=5,
    )
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_title("P-wave Velocity Model\n+ Source/Receiver Geometry", fontweight="bold")
    ax.legend()
    plt.colorbar(im, ax=ax, label="$c_P$ (km/s)")

    # Panel 2: Travel time field for first source
    ax = axes[0, 1]
    src_x_idx = int(sources[0, 0] / dx_km)
    src_y_idx = int(sources[0, 1] / dx_km)
    T_example = solve_eikonal_2d(c_P_true, (src_x_idx, src_y_idx), dx=dx_km)
    im = ax.imshow(T_example, extent=extent, origin="lower", cmap="viridis", aspect="auto")
    ax.scatter(
        [sources[0, 0]],
        [sources[0, 1]],
        c="red",
        s=200,
        marker="*",
        edgecolors="white",
        linewidths=2,
        zorder=10,
    )
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_title(
        f"P-wave Travel Time Field\n(Source at {sources[0, 0]:.0f}, {sources[0, 1]:.0f} km)",
        fontweight="bold",
    )
    plt.colorbar(im, ax=ax, label="Travel time (s)")

    # Panel 3: Travel time histogram
    ax = axes[0, 2]
    ax.hist(travel_times_obs, bins=50, edgecolor="black", alpha=0.7)
    ax.axvline(
        travel_times_obs.mean(),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean = {travel_times_obs.mean():.2f} s",
    )
    ax.set_xlabel("Travel Time (s)")
    ax.set_ylabel("Frequency")
    ax.set_title("Travel Time Distribution", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 4: Travel time vs distance (for first source)
    ax = axes[1, 0]
    src_0 = sources[0]
    distances = np.sqrt((receivers[:, 0] - src_0[0]) ** 2 + (receivers[:, 1] - src_0[1]) ** 2)
    src_0_times = travel_times_obs[source_indices == 0]

    ax.scatter(distances, src_0_times, alpha=0.5, s=30)

    # Add theoretical curve for uniform medium
    c_P_mean = c_P_true.mean()
    dist_theory = np.linspace(0, distances.max(), 100)
    time_theory = dist_theory / c_P_mean

    ax.plot(
        dist_theory, time_theory, "r--", linewidth=2, label=f"Uniform $c_P$ = {c_P_mean:.2f} km/s"
    )

    ax.set_xlabel("Source-Receiver Distance (km)")
    ax.set_ylabel("Travel Time (s)")
    ax.set_title("Travel Time vs Distance\n(Source 1)", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 5: Ray path coverage
    ax = axes[1, 1]
    ax.imshow(c_P_true, extent=extent, origin="lower", cmap="gray", alpha=0.3, aspect="auto")

    # Draw sample ray paths (first 20)
    for i in range(min(20, n_receivers_actual)):
        ax.plot(
            [sources[0, 0], receivers[i, 0]],
            [sources[0, 1], receivers[i, 1]],
            "blue",
            alpha=0.2,
            linewidth=0.5,
        )

    ax.scatter(
        sources[:, 0],
        sources[:, 1],
        c="red",
        s=150,
        marker="*",
        edgecolors="white",
        linewidths=1.5,
        zorder=10,
    )
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_title("Ray Path Coverage\n(Sample paths from Source 1)", fontweight="bold")

    # Panel 6: Data summary
    ax = axes[1, 2]
    ax.axis("off")
    summary_text = f"""
P-WAVE TRAVEL TIME DATA

Sources: {n_sources}
Receivers: {n_receivers_actual}
Total observations: {n_total:,}

Travel Time Statistics:
  Min:  {travel_times_obs.min():.2f} s
  Max:  {travel_times_obs.max():.2f} s
  Mean: {travel_times_obs.mean():.2f} s
  Std:  {travel_times_obs.std():.2f} s

Noise Level:
  σ = {noise_std:.3f} s (Gaussian)

Coverage:
  Domain: 100 × 100 km
  Receiver spacing: ~{100.0/(n_per_dim-1):.1f} km

Purpose:
  Complementary constraint to
  dispersion curves for joint
  P-wave + S-wave inversion
"""
    ax.text(
        0.1,
        0.5,
        summary_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="center",
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )

    plt.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    print(f"  ✓ Saved figure: {figure_path}")
    plt.close()

    print("\n" + "=" * 70)
    print("GENERATION COMPLETE")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic P-wave travel time observations"
    )
    parser.add_argument(
        "--checkerboard-data",
        type=Path,
        default=Path("data/synthetic/checkerboard_25km.pt"),
        help="Path to checkerboard data file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/synthetic/pwave_travel_times.pt"),
        help="Output path for travel time data",
    )
    parser.add_argument(
        "--figure",
        type=Path,
        default=Path("artifacts/pwave_travel_times_visualization.png"),
        help="Path to save visualization",
    )
    parser.add_argument(
        "--n-receivers",
        type=int,
        default=100,
        help="Number of receivers (will create √n × √n grid)",
    )
    parser.add_argument(
        "--n-sources",
        type=int,
        default=4,
        help="Number of source locations",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.05,
        help="Travel time noise standard deviation (seconds)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )

    args = parser.parse_args()

    generate_pwave_travel_times(
        checkerboard_path=args.checkerboard_data,
        output_path=args.output,
        figure_path=args.figure,
        n_receivers=args.n_receivers,
        n_sources=args.n_sources,
        noise_std=args.noise_std,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
