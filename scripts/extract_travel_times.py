#!/usr/bin/env python3
"""
Extract P-wave and S-wave travel times from wavefield snapshots.

This script processes wavefield observations to identify first-arrival times
for P-waves and S-waves at each spatial location. These travel times will be
used as additional constraints in the PINN inversion (Phase 2).

Travel-time extraction methods:
1. Threshold crossing: Find first time when |u(t)| exceeds threshold
2. STA/LTA: Short-term average / long-term average picker
3. Energy-based: Find first time when cumulative energy exceeds threshold
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d


def load_wavefield_data(filepath):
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


def group_by_location(data):
    """
    Group time series data by spatial location.

    Returns dict mapping (x, y) -> {'t': array, 'u_P': array, 'u_S': array}
    """
    locations = {}

    # Create unique location keys
    for i in range(len(data["x"])):
        x_i = data["x"][i]
        y_i = data["y"][i]
        t_i = data["t"][i]
        u_P_i = data["u_P"][i]
        u_S_i = data["u_S"][i]

        # Round to avoid floating point issues
        loc_key = (round(x_i, 2), round(y_i, 2))

        if loc_key not in locations:
            locations[loc_key] = {"t": [], "u_P": [], "u_S": []}

        locations[loc_key]["t"].append(t_i)
        locations[loc_key]["u_P"].append(u_P_i)
        locations[loc_key]["u_S"].append(u_S_i)

    # Convert lists to sorted arrays
    for loc_key in locations:
        loc_data = locations[loc_key]

        # Sort by time
        sorted_idx = np.argsort(loc_data["t"])
        loc_data["t"] = np.array(loc_data["t"])[sorted_idx]
        loc_data["u_P"] = np.array(loc_data["u_P"])[sorted_idx]
        loc_data["u_S"] = np.array(loc_data["u_S"])[sorted_idx]

    return locations


def extract_travel_time_threshold(t, u, threshold_factor=0.05):
    """
    Extract first-arrival time using threshold crossing.

    Args:
        t: Time array
        u: Displacement array
        threshold_factor: Threshold as fraction of max amplitude

    Returns:
        First-arrival time, or None if not found
    """
    # Compute envelope (absolute value)
    envelope = np.abs(u)

    # Smooth envelope slightly to avoid noise
    if len(envelope) > 3:
        envelope = gaussian_filter1d(envelope, sigma=0.5)

    # Threshold based on maximum amplitude
    max_amp = envelope.max()
    threshold = threshold_factor * max_amp

    # Find first crossing
    crossings = np.where(envelope > threshold)[0]

    if len(crossings) > 0:
        first_idx = crossings[0]
        return t[first_idx]
    else:
        return None


def extract_travel_time_sta_lta(t, u, sta_window=1.0, lta_window=5.0, trigger_ratio=3.0):
    """
    Extract first-arrival time using STA/LTA picker.

    Args:
        t: Time array
        u: Displacement array
        sta_window: Short-term average window (seconds)
        lta_window: Long-term average window (seconds)
        trigger_ratio: STA/LTA ratio threshold for trigger

    Returns:
        First-arrival time, or None if not found
    """
    # Compute squared amplitude (energy)
    energy = u**2

    # Determine window sizes in samples
    dt = np.median(np.diff(t))
    sta_samples = max(2, int(sta_window / dt))
    lta_samples = max(sta_samples + 1, int(lta_window / dt))

    # Compute STA and LTA
    sta = np.convolve(energy, np.ones(sta_samples) / sta_samples, mode="same")
    lta = np.convolve(energy, np.ones(lta_samples) / lta_samples, mode="same")

    # Avoid division by zero
    lta[lta == 0] = 1e-10

    # STA/LTA ratio
    ratio = sta / lta

    # Find first trigger
    triggers = np.where(ratio > trigger_ratio)[0]

    if len(triggers) > 0:
        first_idx = triggers[0]
        return t[first_idx]
    else:
        return None


def extract_travel_time_energy(t, u, energy_fraction=0.01):
    """
    Extract first-arrival time using cumulative energy.

    Args:
        t: Time array
        u: Displacement array
        energy_fraction: Fraction of total energy for arrival time

    Returns:
        First-arrival time
    """
    # Cumulative energy
    energy = u**2
    cumulative_energy = np.cumsum(energy)
    total_energy = cumulative_energy[-1]

    if total_energy == 0:
        return None

    # Normalize
    cumulative_energy /= total_energy

    # Find time when energy fraction is reached
    idx = np.where(cumulative_energy >= energy_fraction)[0]

    if len(idx) > 0:
        return t[idx[0]]
    else:
        return None


def extract_all_travel_times(data, method="threshold", **kwargs):
    """
    Extract travel times for all spatial locations.

    Args:
        data: Wavefield data dict
        method: 'threshold', 'sta_lta', or 'energy'
        **kwargs: Method-specific parameters

    Returns:
        Dict with x, y, t_P, t_S arrays
    """
    # Group by location
    locations = group_by_location(data)

    # Extract travel times
    x_arr = []
    y_arr = []
    t_P_arr = []
    t_S_arr = []

    print(f"Extracting travel times using {method} method for {len(locations)} locations...")

    for (x, y), loc_data in locations.items():
        t = loc_data["t"]
        u_P = loc_data["u_P"]
        u_S = loc_data["u_S"]

        # Skip if insufficient data
        if len(t) < 3:
            continue

        # Extract travel times
        if method == "threshold":
            t_P_arrival = extract_travel_time_threshold(t, u_P, **kwargs)
            t_S_arrival = extract_travel_time_threshold(t, u_S, **kwargs)
        elif method == "sta_lta":
            t_P_arrival = extract_travel_time_sta_lta(t, u_P, **kwargs)
            t_S_arrival = extract_travel_time_sta_lta(t, u_S, **kwargs)
        elif method == "energy":
            t_P_arrival = extract_travel_time_energy(t, u_P, **kwargs)
            t_S_arrival = extract_travel_time_energy(t, u_S, **kwargs)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Only include if both P and S arrivals found
        if t_P_arrival is not None and t_S_arrival is not None:
            x_arr.append(x)
            y_arr.append(y)
            t_P_arr.append(t_P_arrival)
            t_S_arr.append(t_S_arrival)

    print(f"Successfully extracted travel times for {len(x_arr)} locations")

    return {
        "x": np.array(x_arr),
        "y": np.array(y_arr),
        "t_P": np.array(t_P_arr),
        "t_S": np.array(t_S_arr),
        "src_x": data["src_x"],
        "src_y": data["src_y"],
        "method": method,
        "method_params": kwargs,
    }


def visualize_travel_times(travel_times, output_path):
    """Create visualization of extracted travel times."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    x = travel_times["x"]
    y = travel_times["y"]
    t_P = travel_times["t_P"]
    t_S = travel_times["t_S"]
    src_x = travel_times["src_x"]
    src_y = travel_times["src_y"]

    # P-wave travel times
    scatter = axes[0, 0].scatter(x, y, c=t_P, cmap="viridis", s=50)
    axes[0, 0].plot(src_x, src_y, "r*", markersize=20, label="Source")
    axes[0, 0].set_xlabel("X (km)")
    axes[0, 0].set_ylabel("Y (km)")
    axes[0, 0].set_title("P-wave Travel Times", fontweight="bold")
    axes[0, 0].legend()
    axes[0, 0].set_aspect("equal")
    plt.colorbar(scatter, ax=axes[0, 0], label="Time (s)")

    # S-wave travel times
    scatter = axes[0, 1].scatter(x, y, c=t_S, cmap="plasma", s=50)
    axes[0, 1].plot(src_x, src_y, "r*", markersize=20, label="Source")
    axes[0, 1].set_xlabel("X (km)")
    axes[0, 1].set_ylabel("Y (km)")
    axes[0, 1].set_title("S-wave Travel Times", fontweight="bold")
    axes[0, 1].legend()
    axes[0, 1].set_aspect("equal")
    plt.colorbar(scatter, ax=axes[0, 1], label="Time (s)")

    # S-P differential time
    t_SP = t_S - t_P
    scatter = axes[1, 0].scatter(x, y, c=t_SP, cmap="RdYlBu_r", s=50)
    axes[1, 0].plot(src_x, src_y, "r*", markersize=20, label="Source")
    axes[1, 0].set_xlabel("X (km)")
    axes[1, 0].set_ylabel("Y (km)")
    axes[1, 0].set_title("S-P Differential Time", fontweight="bold")
    axes[1, 0].legend()
    axes[1, 0].set_aspect("equal")
    plt.colorbar(scatter, ax=axes[1, 0], label="Time (s)")

    # Distance vs travel time
    dist = np.sqrt((x - src_x) ** 2 + (y - src_y) ** 2)
    axes[1, 1].scatter(dist, t_P, alpha=0.6, label="P-wave", s=30)
    axes[1, 1].scatter(dist, t_S, alpha=0.6, label="S-wave", s=30)
    axes[1, 1].set_xlabel("Distance from source (km)")
    axes[1, 1].set_ylabel("Travel time (s)")
    axes[1, 1].set_title("Travel Time vs Distance", fontweight="bold")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    # Estimate apparent velocities
    if len(dist) > 10:
        # Fit line through origin
        v_P_app = dist @ t_P / (t_P @ t_P) if (t_P @ t_P) > 0 else 0
        v_S_app = dist @ t_S / (t_S @ t_S) if (t_S @ t_S) > 0 else 0

        if v_P_app > 0:
            axes[1, 1].plot(
                dist, dist / v_P_app, "b--", alpha=0.5, label=f"V_P ≈ {v_P_app:.2f} km/s"
            )
        if v_S_app > 0:
            axes[1, 1].plot(
                dist,
                dist / v_S_app,
                "orange",
                linestyle="--",
                alpha=0.5,
                label=f"V_S ≈ {v_S_app:.2f} km/s",
            )
        axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Visualization saved to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Extract travel times from wavefield snapshots")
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
        default="artifacts/travel_times_visualization.png",
        help="Output path for visualization",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="threshold",
        choices=["threshold", "sta_lta", "energy"],
        help="Travel-time extraction method",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="Threshold factor for threshold method (default: 0.05)",
    )

    args = parser.parse_args()

    # Load data
    print(f"Loading wavefield data from {args.data_path}...")
    data = load_wavefield_data(args.data_path)
    print(f'Loaded {len(data["x"])} observations')

    # Extract travel times
    if args.method == "threshold":
        kwargs = {"threshold_factor": args.threshold}
    elif args.method == "sta_lta":
        kwargs = {"sta_window": 1.0, "lta_window": 5.0, "trigger_ratio": 3.0}
    else:  # energy
        kwargs = {"energy_fraction": 0.01}

    travel_times = extract_all_travel_times(data, method=args.method, **kwargs)

    # Save results
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(travel_times, args.output)
    print(f"Travel times saved to: {args.output}")

    # Visualize
    figure_dir = Path(args.figure).parent
    figure_dir.mkdir(parents=True, exist_ok=True)

    visualize_travel_times(travel_times, args.figure)

    # Print summary statistics
    print("\n" + "=" * 70)
    print("TRAVEL TIME EXTRACTION SUMMARY")
    print("=" * 70)
    print(f"Method: {args.method}")
    print(f'Locations with picks: {len(travel_times["x"])}')
    print("\nP-wave travel times:")
    print(f'  Range: [{travel_times["t_P"].min():.2f}, {travel_times["t_P"].max():.2f}] s')
    print(f'  Mean: {travel_times["t_P"].mean():.2f} s')
    print("\nS-wave travel times:")
    print(f'  Range: [{travel_times["t_S"].min():.2f}, {travel_times["t_S"].max():.2f}] s')
    print(f'  Mean: {travel_times["t_S"].mean():.2f} s')
    print("\nS-P differential times:")
    t_SP = travel_times["t_S"] - travel_times["t_P"]
    print(f"  Range: [{t_SP.min():.2f}, {t_SP.max():.2f}] s")
    print(f"  Mean: {t_SP.mean():.2f} s")
    print("=" * 70)

    print("\nTravel-time extraction complete!")


if __name__ == "__main__":
    main()
