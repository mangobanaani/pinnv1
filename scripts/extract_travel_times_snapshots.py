#!/usr/bin/env python3
"""
Extract travel times from sparse wavefield snapshots.

This script is adapted for snapshot data where we have sparse temporal sampling
at each location. Instead of continuous waveforms, we identify the first snapshot
time when significant amplitude is observed at each location.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def load_snapshot_data(filepath):
    """Load wavefield snapshot data."""
    data = torch.load(filepath, map_location="cpu", weights_only=False)

    # Extract inputs and outputs
    inputs = data["inputs"].numpy()  # [N, 7]: x, y, t, src_x, src_y, mag, depth
    outputs = data["outputs"].numpy()  # [N, 2]: u_P, u_S
    metadata = data["metadata"]

    # Parse coordinates
    x = inputs[:, 0] / 1000  # Convert m to km
    y = inputs[:, 1] / 1000
    t = inputs[:, 2]
    u_P = outputs[:, 0]
    u_S = outputs[:, 1]

    # Source location
    src_x = inputs[0, 3] / 1000  # km
    src_y = inputs[0, 4] / 1000  # km

    return {
        "x": x,
        "y": y,
        "t": t,
        "u_P": u_P,
        "u_S": u_S,
        "src_x": src_x,
        "src_y": src_y,
        "metadata": metadata,
    }


def group_snapshots_by_location(data, spatial_resolution=0.1):
    """
    Group snapshot observations by spatial location.

    Args:
        data: Snapshot data dict
        spatial_resolution: Grid resolution in km for grouping nearby points

    Returns:
        Dict mapping (x, y) -> list of (t, u_P, u_S) tuples
    """
    locations = defaultdict(list)

    for i in range(len(data["x"])):
        # Round to spatial grid
        x_grid = round(data["x"][i] / spatial_resolution) * spatial_resolution
        y_grid = round(data["y"][i] / spatial_resolution) * spatial_resolution

        loc_key = (x_grid, y_grid)

        locations[loc_key].append((data["t"][i], data["u_P"][i], data["u_S"][i]))

    # Sort each location by time
    for loc_key in locations:
        locations[loc_key] = sorted(locations[loc_key], key=lambda x: x[0])

    return locations


def extract_first_arrival_snapshot(observations, threshold_factor=0.1, min_points=2):
    """
    Extract first-arrival time from sparse snapshots.

    Args:
        observations: List of (t, u_P, u_S) tuples
        threshold_factor: Fraction of max amplitude for detection
        min_points: Minimum number of observations required

    Returns:
        (t_P, t_S) or (None, None) if insufficient data
    """
    if len(observations) < min_points:
        return None, None

    times, u_P_vals, u_S_vals = zip(*observations)
    times = np.array(times)
    u_P_vals = np.array(u_P_vals)
    u_S_vals = np.array(u_S_vals)

    # Compute thresholds
    max_P = np.max(np.abs(u_P_vals))
    max_S = np.max(np.abs(u_S_vals))

    if max_P == 0 or max_S == 0:
        return None, None

    threshold_P = threshold_factor * max_P
    threshold_S = threshold_factor * max_S

    # Find first exceedance
    t_P = None
    t_S = None

    for i, t in enumerate(times):
        if t_P is None and np.abs(u_P_vals[i]) > threshold_P:
            t_P = t
        if t_S is None and np.abs(u_S_vals[i]) > threshold_S:
            t_S = t
        if t_P is not None and t_S is not None:
            break

    # Require both arrivals found
    if t_P is not None and t_S is not None:
        return t_P, t_S
    else:
        return None, None


def extract_all_arrivals(data, threshold_factor=0.1, spatial_resolution=0.1, min_points=2):
    """Extract first arrivals from all locations."""

    # Group by location
    print(f"Grouping observations by location (resolution={spatial_resolution} km)...")
    locations = group_snapshots_by_location(data, spatial_resolution)
    print(f"Found {len(locations)} unique spatial locations")

    # Extract arrivals
    x_arr = []
    y_arr = []
    t_P_arr = []
    t_S_arr = []

    for (x, y), obs in locations.items():
        t_P, t_S = extract_first_arrival_snapshot(obs, threshold_factor, min_points)

        if t_P is not None and t_S is not None:
            x_arr.append(x)
            y_arr.append(y)
            t_P_arr.append(t_P)
            t_S_arr.append(t_S)

    print(f"Successfully extracted arrivals for {len(x_arr)} locations")

    if len(x_arr) == 0:
        print("WARNING: No arrivals extracted! Try adjusting threshold_factor or min_points")
        return None

    return {
        "x": np.array(x_arr),
        "y": np.array(y_arr),
        "t_P": np.array(t_P_arr),
        "t_S": np.array(t_S_arr),
        "src_x": data["src_x"],
        "src_y": data["src_y"],
        "method": "snapshot_threshold",
        "method_params": {
            "threshold_factor": threshold_factor,
            "spatial_resolution": spatial_resolution,
            "min_points": min_points,
        },
    }


def visualize_travel_times(travel_times, output_path):
    """Create visualization of extracted travel times."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    x = travel_times["x"]
    y = travel_times["y"]
    t_P = travel_times["t_P"]
    t_S = travel_times["t_S"]
    src_x = travel_times["src_x"]
    src_y = travel_times["src_y"]

    # P-wave travel times
    scatter = axes[0, 0].scatter(x, y, c=t_P, cmap="viridis", s=30, alpha=0.6)
    axes[0, 0].plot(src_x, src_y, "r*", markersize=20, label="Epicenter")
    axes[0, 0].set_xlabel("Longitude (km)", fontsize=12)
    axes[0, 0].set_ylabel("Latitude (km)", fontsize=12)
    axes[0, 0].set_title("P-wave First Arrivals", fontweight="bold", fontsize=14)
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    plt.colorbar(scatter, ax=axes[0, 0], label="Time (s)")

    # S-wave travel times
    scatter = axes[0, 1].scatter(x, y, c=t_S, cmap="plasma", s=30, alpha=0.6)
    axes[0, 1].plot(src_x, src_y, "r*", markersize=20, label="Epicenter")
    axes[0, 1].set_xlabel("Longitude (km)", fontsize=12)
    axes[0, 1].set_ylabel("Latitude (km)", fontsize=12)
    axes[0, 1].set_title("S-wave First Arrivals", fontweight="bold", fontsize=14)
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    plt.colorbar(scatter, ax=axes[0, 1], label="Time (s)")

    # S-P differential time
    t_SP = t_S - t_P
    scatter = axes[1, 0].scatter(x, y, c=t_SP, cmap="RdYlBu_r", s=30, alpha=0.6)
    axes[1, 0].plot(src_x, src_y, "r*", markersize=20, label="Epicenter")
    axes[1, 0].set_xlabel("Longitude (km)", fontsize=12)
    axes[1, 0].set_ylabel("Latitude (km)", fontsize=12)
    axes[1, 0].set_title("S-P Differential Time", fontweight="bold", fontsize=14)
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    plt.colorbar(scatter, ax=axes[1, 0], label="Time (s)")

    # Distance vs travel time
    dist = np.sqrt((x - src_x) ** 2 + (y - src_y) ** 2)
    axes[1, 1].scatter(dist, t_P, alpha=0.5, label="P-wave", s=20, color="blue")
    axes[1, 1].scatter(dist, t_S, alpha=0.5, label="S-wave", s=20, color="red")
    axes[1, 1].set_xlabel("Distance from epicenter (km)", fontsize=12)
    axes[1, 1].set_ylabel("Travel time (s)", fontsize=12)
    axes[1, 1].set_title("Travel Time vs Distance", fontweight="bold", fontsize=14)
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    # Estimate apparent velocities
    if len(dist) > 10 and np.max(dist) > 0:
        # Robust linear fit (through origin)
        valid_p = (t_P > 0) & (dist > 0)
        valid_s = (t_S > 0) & (dist > 0)

        if valid_p.sum() > 5:
            v_P_app = np.median(dist[valid_p] / t_P[valid_p])
            d_fit = np.linspace(0, dist.max(), 50)
            axes[1, 1].plot(
                d_fit,
                d_fit / v_P_app,
                "b--",
                alpha=0.5,
                label=f"V_P ≈ {v_P_app:.2f} km/s",
                linewidth=2,
            )

        if valid_s.sum() > 5:
            v_S_app = np.median(dist[valid_s] / t_S[valid_s])
            axes[1, 1].plot(
                d_fit,
                d_fit / v_S_app,
                "r--",
                alpha=0.5,
                label=f"V_S ≈ {v_S_app:.2f} km/s",
                linewidth=2,
            )

        axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Visualization saved to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Extract travel times from sparse wavefield snapshots"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6.pt",
        help="Path to wavefield snapshot file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/travel_times/mindanao_2019_picks.pt",
        help="Output path for travel-time picks",
    )
    parser.add_argument(
        "--figure",
        type=str,
        default="artifacts/travel_times_mindanao_2019.png",
        help="Output path for visualization",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Threshold factor for amplitude detection (default: 0.1)",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=0.5,
        help="Spatial resolution for grouping in km (default: 0.5)",
    )
    parser.add_argument(
        "--min-points",
        type=int,
        default=2,
        help="Minimum number of snapshots required per location (default: 2)",
    )

    args = parser.parse_args()

    # Load data
    print(f"Loading snapshot data from {args.data_path}...")
    data = load_snapshot_data(args.data_path)
    print(f'Loaded {len(data["x"])} snapshot observations')

    # Extract arrivals
    print("\nExtracting first arrivals...")
    print(f"  Threshold factor: {args.threshold}")
    print(f"  Spatial resolution: {args.resolution} km")
    print(f"  Minimum points: {args.min_points}")

    travel_times = extract_all_arrivals(
        data,
        threshold_factor=args.threshold,
        spatial_resolution=args.resolution,
        min_points=args.min_points,
    )

    if travel_times is None:
        print("\nERROR: No travel times extracted!")
        return

    # Save results
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(travel_times, args.output)
    print(f"\nTravel times saved to: {args.output}")

    # Visualize
    figure_dir = Path(args.figure).parent
    figure_dir.mkdir(parents=True, exist_ok=True)

    visualize_travel_times(travel_times, args.figure)

    # Print summary statistics
    print("\n" + "=" * 70)
    print("TRAVEL TIME EXTRACTION SUMMARY")
    print("=" * 70)
    print("Method: snapshot threshold detection")
    print(f'Locations with picks: {len(travel_times["x"])}')
    print("\nP-wave travel times:")
    print(f'  Range: [{travel_times["t_P"].min():.2f}, {travel_times["t_P"].max():.2f}] s')
    print(f'  Mean: {travel_times["t_P"].mean():.2f} s')
    print(f'  Median: {np.median(travel_times["t_P"]):.2f} s')
    print("\nS-wave travel times:")
    print(f'  Range: [{travel_times["t_S"].min():.2f}, {travel_times["t_S"].max():.2f}] s')
    print(f'  Mean: {travel_times["t_S"].mean():.2f} s')
    print(f'  Median: {np.median(travel_times["t_S"]):.2f} s')
    print("\nS-P differential times:")
    t_SP = travel_times["t_S"] - travel_times["t_P"]
    print(f"  Range: [{t_SP.min():.2f}, {t_SP.max():.2f}] s")
    print(f"  Mean: {t_SP.mean():.2f} s")
    print(f"  Median: {np.median(t_SP):.2f} s")

    # Apparent velocities
    dist = np.sqrt(
        (travel_times["x"] - travel_times["src_x"]) ** 2
        + (travel_times["y"] - travel_times["src_y"]) ** 2
    )
    valid_p = (travel_times["t_P"] > 0) & (dist > 0)
    valid_s = (travel_times["t_S"] > 0) & (dist > 0)

    if valid_p.sum() > 0:
        v_P_app = np.median(dist[valid_p] / travel_times["t_P"][valid_p])
        print(f"\nApparent P-wave velocity: {v_P_app:.2f} km/s")
    if valid_s.sum() > 0:
        v_S_app = np.median(dist[valid_s] / travel_times["t_S"][valid_s])
        print(f"Apparent S-wave velocity: {v_S_app:.2f} km/s")
        if valid_p.sum() > 0:
            print(f"Vp/Vs ratio: {v_P_app/v_S_app:.2f}")

    print("=" * 70)
    print("\nTravel-time extraction complete!")


if __name__ == "__main__":
    main()
