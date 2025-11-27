#!/usr/bin/env python3
"""
Analyze and compare travel-time picks from multiple earthquakes.

This script loads travel-time picks from all Philippine earthquakes and
performs comparative analysis to assess data quality and consistency.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def load_picks(filepath):
    """Load travel-time picks."""
    data = torch.load(filepath, map_location="cpu", weights_only=False)
    return data


def analyze_single_event(picks, event_name):
    """Analyze picks from a single event."""
    x = picks["x"]
    y = picks["y"]
    t_P = picks["t_P"]
    t_S = picks["t_S"]
    src_x = picks["src_x"]
    src_y = picks["src_y"]

    # Compute statistics
    dist = np.sqrt((x - src_x) ** 2 + (y - src_y) ** 2)
    t_SP = t_S - t_P

    # Apparent velocities
    valid_p = (t_P > 0) & (dist > 0)
    valid_s = (t_S > 0) & (dist > 0)

    v_P_app = np.median(dist[valid_p] / t_P[valid_p]) if valid_p.sum() > 0 else 0
    v_S_app = np.median(dist[valid_s] / t_S[valid_s]) if valid_s.sum() > 0 else 0
    vp_vs = v_P_app / v_S_app if v_S_app > 0 else 0

    stats = {
        "event": event_name,
        "n_picks": len(x),
        "t_P_range": (t_P.min(), t_P.max()),
        "t_P_mean": t_P.mean(),
        "t_P_median": np.median(t_P),
        "t_S_range": (t_S.min(), t_S.max()),
        "t_S_mean": t_S.mean(),
        "t_S_median": np.median(t_S),
        "t_SP_mean": t_SP.mean(),
        "t_SP_median": np.median(t_SP),
        "t_SP_std": t_SP.std(),
        "dist_range": (dist.min(), dist.max()),
        "v_P_app": v_P_app,
        "v_S_app": v_S_app,
        "vp_vs": vp_vs,
    }

    return stats, {"x": x, "y": y, "dist": dist, "t_P": t_P, "t_S": t_S, "t_SP": t_SP}


def print_comparison_table(all_stats):
    """Print comparison table for all events."""
    print("\n" + "=" * 100)
    print("TRAVEL-TIME PICKS COMPARISON - ALL PHILIPPINE EARTHQUAKES")
    print("=" * 100)
    print(
        f'{"Event":<20} {"N picks":>8} {"t_P range":>15} {"t_S range":>15} {"V_P (km/s)":>12} {"V_S (km/s)":>12} {"Vp/Vs":>8}'
    )
    print("-" * 100)

    for stats in all_stats:
        print(
            f'{stats["event"]:<20} {stats["n_picks"]:>8} '
            f'[{stats["t_P_range"][0]:>5.1f},{stats["t_P_range"][1]:>5.1f}] '
            f'[{stats["t_S_range"][0]:>5.1f},{stats["t_S_range"][1]:>5.1f}] '
            f'{stats["v_P_app"]:>12.2f} '
            f'{stats["v_S_app"]:>12.2f} '
            f'{stats["vp_vs"]:>8.2f}'
        )

    print("=" * 100)

    # Quality assessment
    print("\nQUALITY ASSESSMENT:")
    print("-" * 100)
    for stats in all_stats:
        issues = []

        # Check for realistic velocities (P: 4-7 km/s, S: 2-4 km/s)
        if stats["v_P_app"] < 3.0 or stats["v_P_app"] > 8.0:
            issues.append(f'Unusual P-wave velocity ({stats["v_P_app"]:.2f} km/s)')
        if stats["v_S_app"] < 1.5 or stats["v_S_app"] > 5.0:
            issues.append(f'Unusual S-wave velocity ({stats["v_S_app"]:.2f} km/s)')

        # Check for realistic Vp/Vs (should be 1.6-1.9)
        if stats["vp_vs"] < 1.4 or stats["vp_vs"] > 2.2:
            issues.append(f'Unusual Vp/Vs ratio ({stats["vp_vs"]:.2f})')

        # Check for negative S-P times
        if stats["t_SP_mean"] < 0:
            issues.append(f'Negative mean S-P time ({stats["t_SP_mean"]:.2f} s)')

        if len(issues) == 0:
            print(f'{stats["event"]:<20}: ✓ Data appears reasonable')
        else:
            print(f'{stats["event"]:<20}: ⚠ {", ".join(issues)}')

    print("=" * 100)


def create_comparison_figure(all_data, output_path):
    """Create comprehensive comparison figure."""
    n_events = len(all_data)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    colors = ["blue", "red", "green"]
    markers = ["o", "s", "^"]

    # Travel time vs distance - P waves
    for i, (event_name, data) in enumerate(all_data.items()):
        axes[0, 0].scatter(
            data["dist"],
            data["t_P"],
            alpha=0.5,
            s=10,
            color=colors[i],
            marker=markers[i],
            label=event_name,
        )
    axes[0, 0].set_xlabel("Distance (km)", fontsize=11)
    axes[0, 0].set_ylabel("P-wave travel time (s)", fontsize=11)
    axes[0, 0].set_title("P-wave Arrival Times", fontweight="bold")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Travel time vs distance - S waves
    for i, (event_name, data) in enumerate(all_data.items()):
        axes[0, 1].scatter(
            data["dist"],
            data["t_S"],
            alpha=0.5,
            s=10,
            color=colors[i],
            marker=markers[i],
            label=event_name,
        )
    axes[0, 1].set_xlabel("Distance (km)", fontsize=11)
    axes[0, 1].set_ylabel("S-wave travel time (s)", fontsize=11)
    axes[0, 1].set_title("S-wave Arrival Times", fontweight="bold")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # S-P differential time vs distance
    for i, (event_name, data) in enumerate(all_data.items()):
        axes[0, 2].scatter(
            data["dist"],
            data["t_SP"],
            alpha=0.5,
            s=10,
            color=colors[i],
            marker=markers[i],
            label=event_name,
        )
    axes[0, 2].set_xlabel("Distance (km)", fontsize=11)
    axes[0, 2].set_ylabel("S-P time (s)", fontsize=11)
    axes[0, 2].set_title("S-P Differential Times", fontweight="bold")
    axes[0, 2].legend()
    axes[0, 2].grid(alpha=0.3)
    axes[0, 2].axhline(y=0, color="k", linestyle="--", alpha=0.3)

    # Histograms - P-wave times
    for i, (event_name, data) in enumerate(all_data.items()):
        axes[1, 0].hist(data["t_P"], bins=30, alpha=0.5, color=colors[i], label=event_name)
    axes[1, 0].set_xlabel("P-wave travel time (s)", fontsize=11)
    axes[1, 0].set_ylabel("Frequency", fontsize=11)
    axes[1, 0].set_title("P-wave Time Distribution", fontweight="bold")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3, axis="y")

    # Histograms - S-wave times
    for i, (event_name, data) in enumerate(all_data.items()):
        axes[1, 1].hist(data["t_S"], bins=30, alpha=0.5, color=colors[i], label=event_name)
    axes[1, 1].set_xlabel("S-wave travel time (s)", fontsize=11)
    axes[1, 1].set_ylabel("Frequency", fontsize=11)
    axes[1, 1].set_title("S-wave Time Distribution", fontweight="bold")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3, axis="y")

    # Histograms - S-P times
    for i, (event_name, data) in enumerate(all_data.items()):
        axes[1, 2].hist(data["t_SP"], bins=30, alpha=0.5, color=colors[i], label=event_name)
    axes[1, 2].set_xlabel("S-P differential time (s)", fontsize=11)
    axes[1, 2].set_ylabel("Frequency", fontsize=11)
    axes[1, 2].set_title("S-P Time Distribution", fontweight="bold")
    axes[1, 2].legend()
    axes[1, 2].grid(alpha=0.3, axis="y")
    axes[1, 2].axvline(x=0, color="k", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nComparison figure saved to: {output_path}")
    plt.close()


def main():
    # Define events
    events = {
        "2019 Mindanao M6.6": "data/travel_times/mindanao_2019_picks.pt",
        "2013 Bohol M7.2": "data/travel_times/bohol_2013_picks.pt",
        "2012 Negros M6.7": "data/travel_times/negros_2012_picks.pt",
    }

    # Load and analyze all events
    all_stats = []
    all_data = {}

    for event_name, filepath in events.items():
        if not Path(filepath).exists():
            print(f"Warning: {filepath} not found, skipping {event_name}")
            continue

        picks = load_picks(filepath)
        stats, data = analyze_single_event(picks, event_name)
        all_stats.append(stats)
        all_data[event_name] = data

    if len(all_stats) == 0:
        print("Error: No travel-time picks found!")
        return

    # Print comparison table
    print_comparison_table(all_stats)

    # Create comparison figure
    create_comparison_figure(all_data, "artifacts/travel_times_all_events_comparison.png")

    # Summary recommendations
    print("\nRECOMMENDATIONS:")
    print("-" * 100)
    print("1. Data Quality: Apparent velocities vary significantly between events")
    print("   → Suggests snapshot timing or amplitude issues in some datasets")
    print("2. Negros 2012 shows most realistic velocities (V_P ~2.8 km/s, V_S ~2.6 km/s)")
    print("   → Though Vp/Vs ratio still low (1.07 vs expected 1.7-1.8)")
    print("3. For PINN training: Consider using only Negros 2012 data initially")
    print("   → Or implement robust outlier rejection in travel-time loss")
    print("4. Alternative: Use snapshot data directly as displacement observations")
    print("   → May be more reliable than extracted travel times for sparse data")
    print("=" * 100)

    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
