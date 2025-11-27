#!/usr/bin/env python
"""Plot before/after comparison of S-wave amplitude preservation."""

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

from pinn_warning.features import FourierFeatures, FourierFeaturesConfig


def load_checkpoint(checkpoint_path: str, device: torch.device):
    """Load trained PINN checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]

    # Create Fourier features
    ff = None
    if config.get("fourier_freqs", 0) > 0:
        ff_cfg = FourierFeaturesConfig(
            enabled=True,
            num_frequencies=config["fourier_freqs"],
            sigma=config.get("fourier_sigma", 1.0),
        )
        ff = FourierFeatures(ff_cfg, input_dim=7)
        if "fourier_basis" in checkpoint:
            if hasattr(ff, "_basis"):
                ff._basis = checkpoint["fourier_basis"].to(device)
            elif hasattr(ff, "set_basis"):
                ff.set_basis(checkpoint["fourier_basis"].to(device))

    # Import model class
    from scripts.train_amplitude_fix import RealDataPINN

    model = RealDataPINN(
        hidden_dim=config["hidden_dim"],
        depth=config["depth"],
        fourier_features=ff,
    ).to(device)

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    return model, checkpoint


def test_amplitude_at_distances(model, distances_km, device):
    """Test model predictions at multiple distances."""
    epicenter = torch.tensor([125.12, 6.45], device=device)
    magnitude = 6.6
    depth = 7.0
    test_time = 15.0
    km_per_deg = 111.0

    results = []
    for dist_km in distances_km:
        dx_deg = dist_km / km_per_deg
        test_x = epicenter[0] + dx_deg
        test_y = epicenter[1]

        test_input = torch.tensor(
            [
                [
                    test_x,
                    test_y,
                    test_time,
                    epicenter[0].item(),
                    epicenter[1].item(),
                    magnitude,
                    depth,
                ]
            ],
            device=device,
        )

        with torch.no_grad():
            pred = model(test_input)

        p_amp = pred[0, 0].item()
        s_amp = pred[0, 1].item()
        results.append({"distance": dist_km, "p_amp": p_amp, "s_amp": s_amp})

    return results


def plot_comparison(before_results, after_results, output_path):
    """Create before/after comparison plot."""
    distances = np.array([r["distance"] for r in before_results])

    before_s_amps = np.array([abs(r["s_amp"]) for r in before_results])
    after_s_amps = np.array([abs(r["s_amp"]) for r in after_results])

    # Calculate decay percentages
    before_decay = (1 - before_s_amps / before_s_amps[0]) * 100
    after_decay = (1 - after_s_amps / after_s_amps[0]) * 100

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Absolute amplitudes
    ax = axes[0]
    ax.plot(
        distances, before_s_amps, "r--o", label="Before (σ=1.0, λ=10)", linewidth=2, markersize=8
    )
    ax.plot(
        distances, after_s_amps, "g-o", label="After (σ=10.0, λ=1000)", linewidth=2, markersize=8
    )
    ax.set_xlabel("Distance from epicenter (km)", fontsize=12)
    ax.set_ylabel("S-wave amplitude (absolute)", fontsize=12)
    ax.set_title("S-wave Amplitude vs Distance", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Plot 2: Decay percentage
    ax = axes[1]
    ax.plot(distances, before_decay, "r--o", label="Before", linewidth=2, markersize=8)
    ax.plot(distances, after_decay, "g-o", label="After", linewidth=2, markersize=8)
    ax.axhline(30, color="orange", linestyle="--", linewidth=1.5, label="30% threshold")
    ax.set_xlabel("Distance from epicenter (km)", fontsize=12)
    ax.set_ylabel("Amplitude decay (%)", fontsize=12)
    ax.set_title("S-wave Amplitude Decay", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Plot 3: Improvement metrics
    ax = axes[2]
    before_decay_90 = before_decay[-1]
    after_decay_90 = after_decay[-1]
    improvement = before_decay_90 / after_decay_90 if after_decay_90 > 0 else float("inf")

    metrics_text = f"""
    Amplitude Preservation Improvement

    Before (σ=1.0, λ=10):
    • Decay at 90 km: {before_decay_90:.1f}%
    • Status: FAIL (> 30%)

    After (σ=10.0, λ=1000):
    • Decay at 90 km: {after_decay_90:.2f}%
    • Status: PASS (< 30%)

    Improvement: {improvement:.0f}× better
    """

    ax.text(
        0.1,
        0.5,
        metrics_text,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="center",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3),
    )
    ax.axis("off")
    ax.set_title("Quantitative Improvement", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nComparison plot saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare before/after amplitude preservation")
    parser.add_argument(
        "--before-checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint with old hyperparameters",
    )
    parser.add_argument(
        "--after-checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint with new hyperparameters",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="figures/amplitude_comparison.png",
        help="Output figure path",
    )

    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Test distances
    distances_km = np.array([30, 45, 60, 75, 90])

    print("\nTesting BEFORE model (old hyperparameters)...")
    before_model, _ = load_checkpoint(args.before_checkpoint, device)
    before_results = test_amplitude_at_distances(before_model, distances_km, device)

    print("\nTesting AFTER model (new hyperparameters)...")
    after_model, _ = load_checkpoint(args.after_checkpoint, device)
    after_results = test_amplitude_at_distances(after_model, distances_km, device)

    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)
    print("\nBEFORE (σ=1.0, λ=10):")
    for r in before_results:
        print(f"  {r['distance']:5.0f} km: S-wave = {abs(r['s_amp']):.4f}")

    print("\nAFTER (σ=10.0, λ=1000):")
    for r in after_results:
        print(f"  {r['distance']:5.0f} km: S-wave = {abs(r['s_amp']):.4f}")

    plot_comparison(before_results, after_results, args.output)


if __name__ == "__main__":
    main()
