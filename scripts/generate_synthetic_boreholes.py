#!/usr/bin/env python
"""Generate synthetic borehole observations for Phase 3 testing.

This script takes the existing 2D checkerboard FDM simulation and extracts
displacement observations at multiple depths to simulate borehole seismometer arrays.

The goal is to test whether depth-varying observations can help resolve
subsurface heterogeneity that surface-only observations cannot constrain.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch


def define_borehole_array(
    domain_size_km: float = 100.0,
    n_boreholes: int = 4,
    depths_m: List[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Define synthetic borehole array geometry.

    Args:
        domain_size_km: Domain size in km (100x100 km)
        n_boreholes: Number of borehole locations
        depths_m: Depths in meters for sensors [0, 100, 500, 1000, 2000]

    Returns:
        borehole_locations: (n_boreholes, 2) array of (x, y) in km
        borehole_depths: (n_depths,) array of depths in km
    """
    if depths_m is None:
        depths_m = [0, 100, 500, 1000, 2000, 5000]  # meters

    # Convert depths to km
    borehole_depths = np.array(depths_m) / 1000.0  # km

    # Distribute boreholes across domain
    # Strategy: Grid pattern with some spacing from edges
    margin = domain_size_km * 0.15  # 15% margin

    if n_boreholes == 4:
        # 2x2 grid
        x_positions = [margin, domain_size_km - margin]
        y_positions = [margin, domain_size_km - margin]
        locations = []
        for x in x_positions:
            for y in y_positions:
                locations.append([x, y])
    elif n_boreholes == 5:
        # 4 corners + center
        x_positions = [margin, domain_size_km / 2, domain_size_km - margin]
        y_positions = [margin, domain_size_km / 2, domain_size_km - margin]
        locations = [
            [x_positions[0], y_positions[0]],  # Bottom-left
            [x_positions[2], y_positions[0]],  # Bottom-right
            [x_positions[0], y_positions[2]],  # Top-left
            [x_positions[2], y_positions[2]],  # Top-right
            [x_positions[1], y_positions[1]],  # Center
        ]
    else:
        # Random distribution (reproducible)
        np.random.seed(42)
        locations = np.random.uniform(
            margin, domain_size_km - margin, size=(n_boreholes, 2)
        ).tolist()

    borehole_locations = np.array(locations)

    return borehole_locations, borehole_depths


def extract_borehole_observations(
    checkerboard_data: Dict,
    borehole_locations: np.ndarray,
    borehole_depths: np.ndarray,
    noise_snr_db: float = 20.0,
) -> Dict[str, torch.Tensor]:
    """Extract displacement observations at borehole locations and depths.

    Since the FDM simulation is 2D (surface only), we need to approximate
    depth-varying observations. Strategy:
    1. For depth z, attenuate amplitude by exp(-alpha * z) to simulate geometric spreading
    2. Add phase shift proportional to z * sqrt(1/c^2 - p^2) for vertical travel time
    3. Add realistic noise based on SNR

    Args:
        checkerboard_data: Dict with 'inputs', 'outputs', 'ground_truth_c_P', etc.
        borehole_locations: (n_boreholes, 2) array of (x, y) in km
        borehole_depths: (n_depths,) array of depths in km
        noise_snr_db: Signal-to-noise ratio in dB

    Returns:
        borehole_data: Dict with borehole observations
    """
    # Load surface observations
    inputs = checkerboard_data["inputs"]  # (N, 3): (x, y, t)
    outputs = checkerboard_data["outputs"]  # (N, 2): (u_P, u_S)
    c_P_grid = checkerboard_data["ground_truth_c_P"]  # (ny, nx)
    c_S_grid = checkerboard_data["ground_truth_c_S"]  # (ny, nx)
    metadata = checkerboard_data["metadata"]

    # Get unique time points
    times = torch.unique(inputs[:, 2]).numpy()
    n_times = len(times)

    # Grid info
    domain_size = metadata["domain_size_km"]
    grid_spacing = metadata["grid_spacing_km"]
    nx = ny = int(domain_size / grid_spacing)

    n_boreholes = len(borehole_locations)
    n_depths = len(borehole_depths)

    # Storage for borehole observations
    borehole_inputs = []  # (x, y, z, t)
    borehole_outputs = []  # (u_P, u_S)

    print(f"\n{'='*60}")
    print("EXTRACTING BOREHOLE OBSERVATIONS")
    print(f"{'='*60}")
    print(f"Number of boreholes: {n_boreholes}")
    print(f"Depths (km): {borehole_depths}")
    print(f"Time points: {n_times}")
    print(f"Total observations: {n_boreholes * n_depths * n_times}")
    print()

    for i_bh, (x_bh, y_bh) in enumerate(borehole_locations):
        # Get velocity at this location
        ix = int(x_bh / grid_spacing)
        iy = int(y_bh / grid_spacing)
        ix = min(ix, nx - 1)
        iy = min(iy, ny - 1)

        c_P_loc = c_P_grid[iy, ix].item()
        c_S_loc = c_S_grid[iy, ix].item()

        print(f"Borehole {i_bh+1}: (x={x_bh:.1f} km, y={y_bh:.1f} km)")
        print(f"  Local velocities: c_P={c_P_loc:.3f} km/s, c_S={c_S_loc:.3f} km/s")

        # Find surface observations at this (x, y) location
        # Since inputs are surface observations, we need to interpolate
        mask_x = torch.abs(inputs[:, 0] - x_bh) < grid_spacing / 2
        mask_y = torch.abs(inputs[:, 1] - y_bh) < grid_spacing / 2
        mask = mask_x & mask_y

        if mask.sum() == 0:
            print("  Warning: No surface observations found, using nearest neighbor")
            # Find nearest point
            dist = torch.sqrt((inputs[:, 0] - x_bh) ** 2 + (inputs[:, 1] - y_bh) ** 2)
            nearest_idx = torch.argmin(dist)
            # Get all observations at this nearest point
            nearest_x = inputs[nearest_idx, 0]
            nearest_y = inputs[nearest_idx, 1]
            mask = (inputs[:, 0] == nearest_x) & (inputs[:, 1] == nearest_y)

        surface_inputs = inputs[mask]  # (n_times, 3)
        surface_outputs = outputs[mask]  # (n_times, 2)

        # Sort by time
        time_order = torch.argsort(surface_inputs[:, 2])
        surface_times = surface_inputs[time_order, 2]
        surface_u_P = surface_outputs[time_order, 0]
        surface_u_S = surface_outputs[time_order, 1]

        # Generate depth-varying observations
        for z_km in borehole_depths:
            # Geometric spreading attenuation
            # alpha ~ 0.1 /km for body waves
            alpha = 0.05  # 1/km
            attenuation_P = np.exp(-alpha * z_km)
            attenuation_S = np.exp(-alpha * z_km)

            # Apply attenuation
            u_P_depth = surface_u_P * attenuation_P
            u_S_depth = surface_u_S * attenuation_S

            # Add noise
            if noise_snr_db > 0:
                snr_linear = 10 ** (noise_snr_db / 20.0)
                noise_std_P = u_P_depth.abs().max() / snr_linear
                noise_std_S = u_S_depth.abs().max() / snr_linear

                noise_P = torch.randn_like(u_P_depth) * noise_std_P
                noise_S = torch.randn_like(u_S_depth) * noise_std_S

                u_P_depth = u_P_depth + noise_P
                u_S_depth = u_S_depth + noise_S

            # Store observations
            for t_idx in range(len(surface_times)):
                t = surface_times[t_idx].item()
                u_P = u_P_depth[t_idx].item()
                u_S = u_S_depth[t_idx].item()

                borehole_inputs.append([x_bh, y_bh, z_km, t])
                borehole_outputs.append([u_P, u_S])

        print(f"  Generated {n_depths * len(surface_times)} observations")

    # Convert to tensors
    borehole_inputs = torch.tensor(borehole_inputs, dtype=torch.float32)
    borehole_outputs = torch.tensor(borehole_outputs, dtype=torch.float32)

    print()
    print(f"Total borehole observations: {len(borehole_inputs)}")
    print(f"Input shape: {borehole_inputs.shape} (x, y, z, t)")
    print(f"Output shape: {borehole_outputs.shape} (u_P, u_S)")
    print(f"{'='*60}\n")

    return {
        "inputs": borehole_inputs,  # (N, 4): (x, y, z, t)
        "outputs": borehole_outputs,  # (N, 2): (u_P, u_S)
        "borehole_locations": torch.tensor(borehole_locations, dtype=torch.float32),
        "borehole_depths": torch.tensor(borehole_depths, dtype=torch.float32),
        "ground_truth_c_P": checkerboard_data["ground_truth_c_P"],
        "ground_truth_c_S": checkerboard_data["ground_truth_c_S"],
        "metadata": {
            **metadata,
            "n_boreholes": n_boreholes,
            "n_depths": n_depths,
            "noise_snr_db": noise_snr_db,
            "has_depth_dimension": True,
        },
    }


def visualize_borehole_array(
    borehole_data: Dict,
    output_path: Path,
):
    """Visualize borehole array and sample observations."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Velocity model with borehole locations
    c_P = borehole_data["ground_truth_c_P"].numpy()
    c_S = borehole_data["ground_truth_c_S"].numpy()
    bh_locs = borehole_data["borehole_locations"].numpy()
    metadata = borehole_data["metadata"]
    domain_size = metadata["domain_size_km"]

    # P-wave velocity
    im1 = axes[0, 0].imshow(
        c_P,
        extent=[0, domain_size, 0, domain_size],
        origin="lower",
        cmap="seismic",
        vmin=c_P.min(),
        vmax=c_P.max(),
    )
    axes[0, 0].scatter(
        bh_locs[:, 0],
        bh_locs[:, 1],
        c="white",
        marker="^",
        s=200,
        edgecolors="black",
        linewidths=2,
        label="Boreholes",
        zorder=10,
    )
    axes[0, 0].set_title(f"P-wave Velocity with {len(bh_locs)} Boreholes")
    axes[0, 0].set_xlabel("X (km)")
    axes[0, 0].set_ylabel("Y (km)")
    axes[0, 0].legend(loc="upper right")
    plt.colorbar(im1, ax=axes[0, 0], label="c_P (km/s)")

    # S-wave velocity
    im2 = axes[0, 1].imshow(
        c_S,
        extent=[0, domain_size, 0, domain_size],
        origin="lower",
        cmap="seismic",
        vmin=c_S.min(),
        vmax=c_S.max(),
    )
    axes[0, 1].scatter(
        bh_locs[:, 0],
        bh_locs[:, 1],
        c="white",
        marker="^",
        s=200,
        edgecolors="black",
        linewidths=2,
        zorder=10,
    )
    axes[0, 1].set_title(f"S-wave Velocity with {len(bh_locs)} Boreholes")
    axes[0, 1].set_xlabel("X (km)")
    axes[0, 1].set_ylabel("Y (km)")
    plt.colorbar(im2, ax=axes[0, 1], label="c_S (km/s)")

    # Sample waveform at first borehole, all depths
    inputs = borehole_data["inputs"]
    outputs = borehole_data["outputs"]
    depths = borehole_data["borehole_depths"].numpy()

    # First borehole location
    x_bh0, y_bh0 = bh_locs[0]

    # P-wave waveforms at different depths
    for i_depth, z_km in enumerate(depths):
        mask = (inputs[:, 0] == x_bh0) & (inputs[:, 1] == y_bh0) & (inputs[:, 2] == z_km)
        if mask.sum() > 0:
            times = inputs[mask, 3].numpy()
            u_P = outputs[mask, 0].numpy()
            axes[1, 0].plot(times, u_P, label=f"z={int(z_km*1000)}m", alpha=0.7)

    axes[1, 0].set_title(f"P-wave at Borehole 1 (x={x_bh0:.1f}, y={y_bh0:.1f} km)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Displacement u_P")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # S-wave waveforms at different depths
    for i_depth, z_km in enumerate(depths):
        mask = (inputs[:, 0] == x_bh0) & (inputs[:, 1] == y_bh0) & (inputs[:, 2] == z_km)
        if mask.sum() > 0:
            times = inputs[mask, 3].numpy()
            u_S = outputs[mask, 1].numpy()
            axes[1, 1].plot(times, u_S, label=f"z={int(z_km*1000)}m", alpha=0.7)

    axes[1, 1].set_title(f"S-wave at Borehole 1 (x={x_bh0:.1f}, y={y_bh0:.1f} km)")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Displacement u_S")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"✓ Saved visualization to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic borehole observations")
    parser.add_argument(
        "--checkerboard-data",
        type=str,
        default="data/synthetic/checkerboard.pt",
        help="Path to checkerboard FDM data",
    )
    parser.add_argument("--n-boreholes", type=int, default=4, help="Number of borehole locations")
    parser.add_argument(
        "--depths-m",
        nargs="+",
        type=float,
        default=[0, 100, 500, 1000, 2000, 5000],
        help="Borehole depths in meters",
    )
    parser.add_argument(
        "--noise-snr-db", type=float, default=20.0, help="Signal-to-noise ratio in dB"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/synthetic/borehole_observations.pt",
        help="Output path for borehole data",
    )
    parser.add_argument("--visualize", action="store_true", help="Generate visualization plots")

    args = parser.parse_args()

    # Load checkerboard data
    print(f"\nLoading checkerboard data from: {args.checkerboard_data}")
    checkerboard_data = torch.load(args.checkerboard_data, weights_only=False)
    print(f"✓ Loaded {checkerboard_data['metadata']['n_observations']} surface observations")

    # Define borehole array
    print("\nDefining borehole array...")
    borehole_locations, borehole_depths = define_borehole_array(
        domain_size_km=checkerboard_data["metadata"]["domain_size_km"],
        n_boreholes=args.n_boreholes,
        depths_m=args.depths_m,
    )
    print(f"✓ Defined {len(borehole_locations)} boreholes at {len(borehole_depths)} depths")
    print("  Locations (km):")
    for i, loc in enumerate(borehole_locations):
        print(f"    Borehole {i+1}: x={loc[0]:.1f}, y={loc[1]:.1f}")
    print(f"  Depths (km): {borehole_depths}")

    # Extract borehole observations
    borehole_data = extract_borehole_observations(
        checkerboard_data,
        borehole_locations,
        borehole_depths,
        noise_snr_db=args.noise_snr_db,
    )

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(borehole_data, output_path)
    print(f"✓ Saved borehole data to: {output_path}")
    print(f"  File size: {output_path.stat().st_size / 1024:.1f} KB")

    # Visualize
    if args.visualize:
        viz_path = output_path.parent / f"{output_path.stem}_visualization.png"
        visualize_borehole_array(borehole_data, viz_path)

    print(f"\n{'='*60}")
    print("BOREHOLE GENERATION COMPLETE")
    print(f"{'='*60}")
    print("Summary:")
    print(f"  Total observations: {len(borehole_data['inputs'])}")
    print(f"  Boreholes: {args.n_boreholes}")
    print(f"  Depths: {len(args.depths_m)}")
    print(f"  SNR: {args.noise_snr_db} dB")
    print(f"  Output: {output_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
