#!/usr/bin/env python3
"""Generate borehole observations for density sweep experiment.

Tests configurations: 4, 16, 36, 64 boreholes to empirically validate
Nyquist sampling requirements for resolving 25km checkerboard blocks.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch


def create_uniform_grid_boreholes(n_per_side: int, domain_size_km: float = 100.0):
    """Create uniform grid of boreholes.

    Args:
        n_per_side: Number of boreholes per side (e.g., 2 -> 2x2 = 4 boreholes)
        domain_size_km: Domain size in km

    Returns:
        borehole_locations: (n_total, 2) array of (x, y) in km
        spacing: Spacing between boreholes in km
    """
    # Uniform spacing across domain
    spacing = domain_size_km / (n_per_side + 1)

    locations = []
    for i in range(n_per_side):
        for j in range(n_per_side):
            x = spacing * (i + 1)
            y = spacing * (j + 1)
            locations.append([x, y])

    return np.array(locations), spacing


def extract_borehole_observations(
    checkerboard_data: dict,
    borehole_locations: np.ndarray,
    borehole_depths: np.ndarray,
):
    """Extract displacement observations at borehole locations.

    Similar to generate_synthetic_boreholes.py but simplified for sweep.
    """
    inputs = checkerboard_data["inputs"]
    outputs = checkerboard_data["outputs"]
    c_P_grid = checkerboard_data["ground_truth_c_P"]
    c_S_grid = checkerboard_data["ground_truth_c_S"]
    metadata = checkerboard_data["metadata"]

    times = torch.unique(inputs[:, 2]).numpy()
    n_times = len(times)

    grid_spacing = metadata["grid_spacing_km"]
    domain_size = metadata["domain_size_km"]
    nx = ny = int(domain_size / grid_spacing)

    n_boreholes = len(borehole_locations)
    n_depths = len(borehole_depths)

    borehole_inputs = []
    borehole_outputs = []

    print(f"Extracting observations for {n_boreholes} boreholes at {n_depths} depths...")

    for i_bh, (x_bh, y_bh) in enumerate(borehole_locations):
        # Get local velocity
        ix = min(int(x_bh / grid_spacing), nx - 1)
        iy = min(int(y_bh / grid_spacing), ny - 1)

        c_P_loc = c_P_grid[iy, ix].item()
        c_S_loc = c_S_grid[iy, ix].item()

        # Find nearest surface observations
        mask_x = torch.abs(inputs[:, 0] - x_bh) < grid_spacing / 2
        mask_y = torch.abs(inputs[:, 1] - y_bh) < grid_spacing / 2
        mask = mask_x & mask_y

        if mask.sum() == 0:
            # Use nearest neighbor
            dist = torch.sqrt((inputs[:, 0] - x_bh) ** 2 + (inputs[:, 1] - y_bh) ** 2)
            nearest_idx = torch.argmin(dist)
            nearest_x = inputs[nearest_idx, 0]
            nearest_y = inputs[nearest_idx, 1]
            mask = (inputs[:, 0] == nearest_x) & (inputs[:, 1] == nearest_y)

        surface_inputs = inputs[mask]
        surface_outputs = outputs[mask]

        # Sort by time
        time_order = torch.argsort(surface_inputs[:, 2])
        surface_times = surface_inputs[time_order, 2]
        surface_u_P = surface_outputs[time_order, 0]
        surface_u_S = surface_outputs[time_order, 1]

        # Generate depth-varying observations
        for z_km in borehole_depths:
            # Geometric spreading attenuation
            alpha = 0.05  # 1/km
            attenuation = np.exp(-alpha * z_km)

            u_P_depth = surface_u_P * attenuation
            u_S_depth = surface_u_S * attenuation

            # Add moderate noise (SNR=20dB)
            snr_db = 20.0
            snr_linear = 10 ** (snr_db / 20.0)

            if u_P_depth.abs().max() > 0:
                noise_std_P = u_P_depth.abs().max() / snr_linear
                u_P_depth = u_P_depth + torch.randn_like(u_P_depth) * noise_std_P

            if u_S_depth.abs().max() > 0:
                noise_std_S = u_S_depth.abs().max() / snr_linear
                u_S_depth = u_S_depth + torch.randn_like(u_S_depth) * noise_std_S

            # Store observations
            for t_idx in range(len(surface_times)):
                t = surface_times[t_idx].item()
                u_P = u_P_depth[t_idx].item()
                u_S = u_S_depth[t_idx].item()

                borehole_inputs.append([x_bh, y_bh, z_km, t])
                borehole_outputs.append([u_P, u_S])

    borehole_inputs = torch.tensor(borehole_inputs, dtype=torch.float32)
    borehole_outputs = torch.tensor(borehole_outputs, dtype=torch.float32)

    return {
        "inputs": borehole_inputs,
        "outputs": borehole_outputs,
        "borehole_locations": torch.tensor(borehole_locations, dtype=torch.float32),
        "borehole_depths": torch.tensor(borehole_depths, dtype=torch.float32),
        "ground_truth_c_P": checkerboard_data["ground_truth_c_P"],
        "ground_truth_c_S": checkerboard_data["ground_truth_c_S"],
        "metadata": {
            **metadata,
            "n_boreholes": n_boreholes,
            "n_depths": n_depths,
            "has_depth_dimension": True,
        },
    }


def main():
    # Load checkerboard data
    checkerboard_path = Path("data/synthetic/checkerboard.pt")
    print(f"Loading checkerboard data from: {checkerboard_path}")
    checkerboard_data = torch.load(checkerboard_path, weights_only=False)

    # Standard depths (same for all configs)
    depths_m = [0, 100, 500, 1000, 2000, 5000]
    depths_km = np.array(depths_m) / 1000.0

    # Configurations to test
    configs = [
        {"n_per_side": 2, "n_total": 4, "name": "4bh"},    # Current sparse
        {"n_per_side": 4, "n_total": 16, "name": "16bh"},  # Undersampled
        {"n_per_side": 6, "n_total": 36, "name": "36bh"},  # Approaching Nyquist
        {"n_per_side": 8, "n_total": 64, "name": "64bh"},  # Nyquist-compliant
    ]

    print("\n" + "=" * 80)
    print("BOREHOLE DENSITY SWEEP DATA GENERATION")
    print("=" * 80)
    print("Block size: 25 km")
    print("Nyquist requirement: spacing < 12.5 km")
    print(f"Depths: {depths_m} m")
    print()

    for config in configs:
        n_per_side = config["n_per_side"]
        n_total = config["n_total"]
        name = config["name"]

        # Create borehole grid
        locations, spacing = create_uniform_grid_boreholes(n_per_side)

        print(f"\nGenerating {n_total} boreholes ({n_per_side}×{n_per_side} grid):")
        print(f"  Spacing: {spacing:.1f} km")
        print(f"  Nyquist compliant: {spacing < 12.5}")
        print(f"  Total observations: {n_total * len(depths_km) * len(torch.unique(checkerboard_data['inputs'][:, 2]))}")

        # Extract observations
        borehole_data = extract_borehole_observations(
            checkerboard_data,
            locations,
            depths_km,
        )

        # Save
        output_path = Path(f"data/synthetic/borehole_observations_{name}.pt")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(borehole_data, output_path)
        print(f"  ✓ Saved: {output_path}")
        print(f"    File size: {output_path.stat().st_size / 1024:.1f} KB")

    print("\n" + "=" * 80)
    print("DENSITY SWEEP DATA GENERATION COMPLETE")
    print("=" * 80)
    print("\nGenerated files:")
    for config in configs:
        print(f"  - data/synthetic/borehole_observations_{config['name']}.pt")
    print()


if __name__ == "__main__":
    main()
