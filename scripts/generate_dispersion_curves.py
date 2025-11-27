#!/usr/bin/env python
"""Generate synthetic Rayleigh wave dispersion curves from checkerboard model.

Rayleigh waves are surface waves that sample the velocity structure along paths
between station pairs. Different frequencies have different depth sensitivities:
- High frequency (1-2 Hz): shallow (<5 km)
- Medium frequency (0.3-1 Hz): intermediate (5-15 km)
- Low frequency (0.1-0.3 Hz): deep (15-30 km)

For this 2D checkerboard test, we use a simplified approach:
    c_Rayleigh(f) ≈ 0.92 × c_S_path_avg

where c_S_path_avg is the path-averaged S-wave velocity between station pairs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def create_station_array(domain_size: float = 100.0, n_stations: int = 10):
    """Create a regular grid of seismic stations.

    Args:
        domain_size: Domain size in km
        n_stations: Number of stations per dimension (total = n_stations^2)

    Returns:
        stations: (N, 2) array of (x, y) coordinates
    """
    # Create regular grid
    x = np.linspace(5, domain_size - 5, n_stations)  # Avoid domain edges
    y = np.linspace(5, domain_size - 5, n_stations)

    X, Y = np.meshgrid(x, y)
    stations = np.column_stack([X.ravel(), Y.ravel()])

    return stations


def compute_path_averaged_velocity(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    c_S_grid: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    n_points: int = 100,
) -> float:
    """Compute path-averaged S-wave velocity between two stations.

    Args:
        x1, y1: Station 1 coordinates (km)
        x2, y2: Station 2 coordinates (km)
        c_S_grid: S-wave velocity field (nx, ny)
        x_grid: X coordinates (nx, ny)
        y_grid: Y coordinates (nx, ny)
        n_points: Number of points along path for averaging

    Returns:
        Path-averaged S-wave velocity (km/s)
    """
    # Create path from station 1 to station 2
    t = np.linspace(0, 1, n_points)
    x_path = x1 + t * (x2 - x1)
    y_path = y1 + t * (y2 - y1)

    # Sample velocity along path (using nearest neighbor for simplicity)
    velocities = []
    for x, y in zip(x_path, y_path):
        # Find nearest grid point
        dist = (x_grid - x) ** 2 + (y_grid - y) ** 2
        idx = np.unravel_index(np.argmin(dist), dist.shape)
        velocities.append(c_S_grid[idx])

    # Path average (harmonic mean for wave propagation)
    c_S_avg = len(velocities) / np.sum(1.0 / np.array(velocities))

    return c_S_avg


def generate_dispersion_curves(
    checkerboard_path: Path,
    n_stations: int = 10,
    min_distance: float = 15.0,
    max_distance: float = 70.0,
):
    """Generate synthetic Rayleigh wave dispersion curves.

    Args:
        checkerboard_path: Path to checkerboard data
        n_stations: Number of stations per dimension
        min_distance: Minimum inter-station distance (km)
        max_distance: Maximum inter-station distance (km)

    Returns:
        Dictionary with dispersion curve data
    """
    print("=" * 70)
    print("GENERATING SYNTHETIC RAYLEIGH WAVE DISPERSION CURVES")
    print("=" * 70)

    # Load checkerboard model
    print(f"\nLoading checkerboard model: {checkerboard_path}")
    data = torch.load(checkerboard_path, weights_only=False)

    c_S_grid = data["ground_truth_c_S"].cpu().numpy()
    x_grid = data["x_grid"].cpu().numpy()
    y_grid = data["y_grid"].cpu().numpy()

    print(f"  Grid shape: {c_S_grid.shape}")
    print(f"  c_S range: [{c_S_grid.min():.2f}, {c_S_grid.max():.2f}] km/s")

    # Create station array
    print(f"\nCreating station array: {n_stations}×{n_stations} = {n_stations**2} stations")
    stations = create_station_array(domain_size=100.0, n_stations=n_stations)

    # Generate station pairs and compute dispersion
    print("\nComputing path-averaged velocities...")
    print(f"  Distance range: [{min_distance:.1f}, {max_distance:.1f}] km")

    pairs = []
    distances = []
    c_rayleigh_obs = []

    n_total = len(stations)
    for i in range(n_total):
        for j in range(i + 1, n_total):
            x1, y1 = stations[i]
            x2, y2 = stations[j]

            # Compute distance
            dist = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

            # Filter by distance
            if dist < min_distance or dist > max_distance:
                continue

            # Compute path-averaged S-wave velocity
            c_S_avg = compute_path_averaged_velocity(x1, y1, x2, y2, c_S_grid, x_grid, y_grid)

            # Convert to Rayleigh wave velocity
            # Empirical relationship: c_Rayleigh ≈ 0.92 × c_S (Poisson solid)
            c_R = 0.92 * c_S_avg

            pairs.append([i, j])
            distances.append(dist)
            c_rayleigh_obs.append(c_R)

    pairs = np.array(pairs)
    distances = np.array(distances)
    c_rayleigh_obs = np.array(c_rayleigh_obs)

    print(f"\nGenerated {len(pairs):,} station pairs")
    print(f"  Distance range: [{distances.min():.1f}, {distances.max():.1f}] km")
    print(f"  c_Rayleigh range: [{c_rayleigh_obs.min():.3f}, {c_rayleigh_obs.max():.3f}] km/s")
    print(f"  Mean: {c_rayleigh_obs.mean():.3f} km/s")
    print(f"  Std: {c_rayleigh_obs.std():.3f} km/s")

    return {
        "stations": torch.tensor(stations, dtype=torch.float32),
        "pairs": torch.tensor(pairs, dtype=torch.long),
        "distances": torch.tensor(distances, dtype=torch.float32),
        "c_rayleigh_obs": torch.tensor(c_rayleigh_obs, dtype=torch.float32),
        "metadata": {
            "n_stations": n_stations,
            "n_pairs": len(pairs),
            "min_distance_km": float(min_distance),
            "max_distance_km": float(max_distance),
            "conversion_factor": 0.92,  # c_R = 0.92 * c_S
        },
    }


def visualize_dispersion_data(dispersion_data: dict, output_path: Path):
    """Create visualization of dispersion curve data."""
    stations = dispersion_data["stations"].numpy()
    pairs = dispersion_data["pairs"].numpy()
    distances = dispersion_data["distances"].numpy()
    c_rayleigh = dispersion_data["c_rayleigh_obs"].numpy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left panel: Station locations and paths
    ax1 = axes[0]
    ax1.scatter(
        stations[:, 0],
        stations[:, 1],
        c="red",
        s=100,
        marker="^",
        edgecolors="black",
        linewidths=1.5,
        label=f"Stations (N={len(stations)})",
    )

    # Draw sample paths (first 50 to avoid clutter)
    for k in range(min(50, len(pairs))):
        i, j = pairs[k]
        x = [stations[i, 0], stations[j, 0]]
        y = [stations[i, 1], stations[j, 1]]
        ax1.plot(x, y, "gray", alpha=0.3, linewidth=0.5)

    ax1.set_xlabel("x (km)", fontsize=12)
    ax1.set_ylabel("y (km)", fontsize=12)
    ax1.set_title(
        f"Station Array and Ray Paths\n{len(pairs):,} station pairs", fontsize=13, fontweight="bold"
    )
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)

    # Right panel: Dispersion curve (c_R vs distance)
    ax2 = axes[1]
    scatter = ax2.scatter(distances, c_rayleigh, c=c_rayleigh, cmap="RdBu_r", s=30, alpha=0.6)

    ax2.set_xlabel("Inter-station Distance (km)", fontsize=12)
    ax2.set_ylabel("Rayleigh Wave Velocity (km/s)", fontsize=12)
    ax2.set_title(
        f"Synthetic Dispersion Observations\n"
        f"Mean = {c_rayleigh.mean():.3f} km/s, "
        f"Std = {c_rayleigh.std():.3f} km/s",
        fontsize=13,
        fontweight="bold",
    )
    ax2.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax2, label="c_Rayleigh (km/s)")

    # Add statistics text
    stats_text = (
        f"Stations: {len(stations)}\n"
        f"Pairs: {len(pairs):,}\n"
        f"Distance range: {distances.min():.1f}-{distances.max():.1f} km"
    )
    ax2.text(
        0.02,
        0.98,
        stats_text,
        transform=ax2.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\nVisualization saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic Rayleigh wave dispersion curves"
    )
    parser.add_argument(
        "--checkerboard-data",
        type=str,
        required=True,
        help="Path to checkerboard data with ground truth velocities",
    )
    parser.add_argument(
        "--n-stations",
        type=int,
        default=10,
        help="Number of stations per dimension (default: 10, total=100)",
    )
    parser.add_argument(
        "--min-distance",
        type=float,
        default=15.0,
        help="Minimum inter-station distance (km)",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=70.0,
        help="Maximum inter-station distance (km)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/synthetic/dispersion_curves.pt",
        help="Output path for dispersion data",
    )

    args = parser.parse_args()

    # Generate dispersion curves
    dispersion_data = generate_dispersion_curves(
        checkerboard_path=Path(args.checkerboard_data),
        n_stations=args.n_stations,
        min_distance=args.min_distance,
        max_distance=args.max_distance,
    )

    # Save data
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(dispersion_data, output_path)
    print("\n" + "=" * 70)
    print(f"Dispersion data saved: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024:.1f} KB")
    print("=" * 70)

    # Create visualization
    viz_path = output_path.parent / "dispersion_curves_visualization.png"
    visualize_dispersion_data(dispersion_data, viz_path)

    print("\n" + "=" * 70)
    print("GENERATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
