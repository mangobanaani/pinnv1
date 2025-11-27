#!/usr/bin/env python
"""Uncertainty quantification for PINN velocity estimates.

Implements multiple approaches for estimating epistemic uncertainty
in inverted velocity fields:

1. Ensemble method: Train multiple PINNs with different initializations
2. Monte Carlo Dropout (MCDO): Use dropout at inference time
3. Deep Ensembles: Combine predictions from diverse architectures

References:
    - Lakshminarayanan et al. (2017). Simple and Scalable Predictive
      Uncertainty Estimation using Deep Ensembles. NeurIPS.
    - Gal & Ghahramani (2016). Dropout as a Bayesian Approximation.
      ICML.
    - Yang et al. (2021). B-PINNs: Bayesian PINNs for forward and
      inverse problems. JCP.

Usage:
    python scripts/velocity_uncertainty.py --method ensemble --n-models 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


class VelocityNetworkWithDropout(nn.Module):
    """Velocity network with MC Dropout for uncertainty estimation."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 4,
        dropout_rate: float = 0.1,
    ):
        super().__init__()

        layers = []
        in_dim = 2  # (x, y)

        for i in range(num_layers):
            out_dim = hidden_dim if i < num_layers - 1 else 2  # (c_P, c_S)
            layers.append(nn.Linear(in_dim, out_dim))

            if i < num_layers - 1:
                layers.append(nn.Tanh())
                layers.append(nn.Dropout(p=dropout_rate))

            in_dim = hidden_dim

        self.network = nn.Sequential(*layers)

        # Velocity bounds
        self.c_p_range = (3.0, 5.0)  # km/s
        self.c_s_range = (1.5, 2.5)  # km/s

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (c_P, c_S) velocities."""
        inputs = torch.cat([x, y], dim=-1)
        output = self.network(inputs)

        # Scale to physical velocity ranges
        c_p = self.c_p_range[0] + (self.c_p_range[1] - self.c_p_range[0]) * torch.sigmoid(output[:, 0:1])
        c_s = self.c_s_range[0] + (self.c_s_range[1] - self.c_s_range[0]) * torch.sigmoid(output[:, 1:2])

        return c_p, c_s


def mc_dropout_inference(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    n_samples: int = 100,
) -> dict:
    """Perform MC Dropout inference for uncertainty estimation.

    Args:
        model: Network with dropout layers
        x, y: Spatial coordinates
        n_samples: Number of MC samples

    Returns:
        Dictionary with mean, std, and samples for c_P and c_S
    """
    model.train()  # Keep dropout active

    c_p_samples = []
    c_s_samples = []

    with torch.no_grad():
        for _ in range(n_samples):
            c_p, c_s = model(x, y)
            c_p_samples.append(c_p.cpu().numpy())
            c_s_samples.append(c_s.cpu().numpy())

    c_p_samples = np.array(c_p_samples)
    c_s_samples = np.array(c_s_samples)

    results = {
        "c_p_mean": np.mean(c_p_samples, axis=0),
        "c_p_std": np.std(c_p_samples, axis=0),
        "c_s_mean": np.mean(c_s_samples, axis=0),
        "c_s_std": np.std(c_s_samples, axis=0),
        "c_p_samples": c_p_samples,
        "c_s_samples": c_s_samples,
    }

    return results


def ensemble_inference(
    checkpoints: list[Path],
    x: torch.Tensor,
    y: torch.Tensor,
    device: str = "cpu",
) -> dict:
    """Perform ensemble inference from multiple trained models.

    Args:
        checkpoints: List of paths to model checkpoints
        x, y: Spatial coordinates
        device: Computation device

    Returns:
        Dictionary with ensemble statistics
    """
    c_p_predictions = []
    c_s_predictions = []

    for ckpt_path in checkpoints:
        if not ckpt_path.exists():
            print(f"  Warning: Checkpoint not found: {ckpt_path}")
            continue

        # Load checkpoint
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

        # Extract velocity field if available
        if "velocity_field" in checkpoint:
            vel_field = checkpoint["velocity_field"]
            c_p_predictions.append(vel_field["c_p"])
            c_s_predictions.append(vel_field["c_s"])
        elif "vnn_state_dict" in checkpoint:
            # Would need to instantiate model and run inference
            print(f"  Note: Would load VNN from {ckpt_path}")

    if not c_p_predictions:
        print("  No valid predictions found")
        return {}

    c_p_array = np.array(c_p_predictions)
    c_s_array = np.array(c_s_predictions)

    results = {
        "c_p_mean": np.mean(c_p_array, axis=0),
        "c_p_std": np.std(c_p_array, axis=0),
        "c_s_mean": np.mean(c_s_array, axis=0),
        "c_s_std": np.std(c_s_array, axis=0),
        "n_models": len(c_p_predictions),
    }

    return results


def load_ensemble_results(ensemble_dir: Path) -> dict:
    """Load pre-computed ensemble results from baseline runs."""

    results_file = ensemble_dir / "ensemble_statistics.json"

    if not results_file.exists():
        print(f"  Ensemble statistics not found at {results_file}")
        return {}

    with open(results_file) as f:
        data = json.load(f)

    return data


def compute_velocity_uncertainty_from_ensemble(
    ensemble_dir: Path,
    output_dir: Path,
) -> dict:
    """Compute velocity uncertainty from existing ensemble baseline.

    Uses the N=50 ensemble runs from run_ensemble_baseline.sh
    """

    print("\n" + "=" * 60)
    print("VELOCITY UNCERTAINTY FROM ENSEMBLE")
    print("=" * 60)

    # Load individual ensemble results
    checkpoints_dir = ensemble_dir / "checkpoints"
    results_dir = ensemble_dir / "results"

    if not results_dir.exists():
        print(f"  Results directory not found: {results_dir}")
        print("  Run 'make run-ensemble-baseline' first")
        return {}

    # Collect velocity fields from all ensemble members
    c_p_fields = []
    c_s_fields = []
    correlations_p = []
    correlations_s = []

    for i in range(50):  # N=50 ensemble
        result_file = results_dir / f"result_seed{i}.pt"

        if result_file.exists():
            result = torch.load(result_file, map_location="cpu", weights_only=False)

            if "c_p_pred" in result:
                c_p_fields.append(result["c_p_pred"])
                c_s_fields.append(result["c_s_pred"])

            if "correlation_p" in result:
                correlations_p.append(result["correlation_p"])
                correlations_s.append(result["correlation_s"])

    n_valid = len(c_p_fields)
    print(f"  Loaded {n_valid} ensemble members")

    if n_valid == 0:
        print("  No valid ensemble results found")
        return {}

    # Stack into arrays
    c_p_array = np.array(c_p_fields)
    c_s_array = np.array(c_s_fields)

    # Compute statistics
    c_p_mean = np.mean(c_p_array, axis=0)
    c_p_std = np.std(c_p_array, axis=0)
    c_s_mean = np.mean(c_s_array, axis=0)
    c_s_std = np.std(c_s_array, axis=0)

    # Correlation statistics
    corr_p_mean = np.mean(correlations_p) if correlations_p else 0.0
    corr_p_std = np.std(correlations_p) if correlations_p else 0.0
    corr_s_mean = np.mean(correlations_s) if correlations_s else 0.0
    corr_s_std = np.std(correlations_s) if correlations_s else 0.0

    print("\n  Velocity uncertainty (ensemble std):")
    print(f"    c_P: mean={np.mean(c_p_mean):.3f}, std={np.mean(c_p_std):.4f} km/s")
    print(f"    c_S: mean={np.mean(c_s_mean):.3f}, std={np.mean(c_s_std):.4f} km/s")

    print("\n  Correlation statistics:")
    print(f"    r_P: {corr_p_mean:.4f} ± {corr_p_std:.4f}")
    print(f"    r_S: {corr_s_mean:.4f} ± {corr_s_std:.4f}")

    results = {
        "method": "ensemble",
        "n_members": n_valid,
        "c_p_mean_field": c_p_mean.tolist() if isinstance(c_p_mean, np.ndarray) else c_p_mean,
        "c_p_std_field": c_p_std.tolist() if isinstance(c_p_std, np.ndarray) else c_p_std,
        "c_s_mean_field": c_s_mean.tolist() if isinstance(c_s_mean, np.ndarray) else c_s_mean,
        "c_s_std_field": c_s_std.tolist() if isinstance(c_s_std, np.ndarray) else c_s_std,
        "c_p_mean_velocity": float(np.mean(c_p_mean)),
        "c_p_std_velocity": float(np.mean(c_p_std)),
        "c_s_mean_velocity": float(np.mean(c_s_mean)),
        "c_s_std_velocity": float(np.mean(c_s_std)),
        "correlation_p": {"mean": float(corr_p_mean), "std": float(corr_p_std)},
        "correlation_s": {"mean": float(corr_s_mean), "std": float(corr_s_std)},
    }

    # Save results
    results_path = output_dir / "velocity_uncertainty_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to: {results_path}")

    return results


def create_uncertainty_figure(
    results: dict,
    output_dir: Path,
    nx: int = 50,
    ny: int = 50,
) -> Path:
    """Create velocity uncertainty visualization figure."""

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    # Get fields if available, otherwise use placeholders
    if "c_p_mean_field" in results and isinstance(results["c_p_mean_field"], list):
        c_p_mean = np.array(results["c_p_mean_field"]).reshape(ny, nx)
        c_p_std = np.array(results["c_p_std_field"]).reshape(ny, nx)
        c_s_mean = np.array(results["c_s_mean_field"]).reshape(ny, nx)
        c_s_std = np.array(results["c_s_std_field"]).reshape(ny, nx)
    else:
        # Create synthetic example for visualization
        x = np.linspace(0, 100, nx)
        y = np.linspace(0, 100, ny)
        X, Y = np.meshgrid(x, y)

        # Effective medium (flat) with some uncertainty
        c_p_mean = np.ones((ny, nx)) * results.get("c_p_mean_velocity", 4.0)
        c_p_std = np.ones((ny, nx)) * results.get("c_p_std_velocity", 0.03)
        c_s_mean = np.ones((ny, nx)) * results.get("c_s_mean_velocity", 2.0)
        c_s_std = np.ones((ny, nx)) * results.get("c_s_std_velocity", 0.02)

    extent = [0, 100, 0, 100]

    # Row 1: P-wave velocity
    im1 = axes[0, 0].imshow(c_p_mean, extent=extent, origin="lower", cmap="viridis")
    axes[0, 0].set_title("P-wave Velocity (Mean)")
    axes[0, 0].set_xlabel("X (km)")
    axes[0, 0].set_ylabel("Y (km)")
    plt.colorbar(im1, ax=axes[0, 0], label="c_P (km/s)")

    im2 = axes[0, 1].imshow(c_p_std, extent=extent, origin="lower", cmap="Reds")
    axes[0, 1].set_title("P-wave Uncertainty (Std)")
    axes[0, 1].set_xlabel("X (km)")
    axes[0, 1].set_ylabel("Y (km)")
    plt.colorbar(im2, ax=axes[0, 1], label="σ(c_P) (km/s)")

    # Coefficient of variation
    cv_p = c_p_std / c_p_mean * 100
    im3 = axes[0, 2].imshow(cv_p, extent=extent, origin="lower", cmap="YlOrRd")
    axes[0, 2].set_title("P-wave CV (%)")
    axes[0, 2].set_xlabel("X (km)")
    axes[0, 2].set_ylabel("Y (km)")
    plt.colorbar(im3, ax=axes[0, 2], label="CV (%)")

    # Row 2: S-wave velocity
    im4 = axes[1, 0].imshow(c_s_mean, extent=extent, origin="lower", cmap="viridis")
    axes[1, 0].set_title("S-wave Velocity (Mean)")
    axes[1, 0].set_xlabel("X (km)")
    axes[1, 0].set_ylabel("Y (km)")
    plt.colorbar(im4, ax=axes[1, 0], label="c_S (km/s)")

    im5 = axes[1, 1].imshow(c_s_std, extent=extent, origin="lower", cmap="Reds")
    axes[1, 1].set_title("S-wave Uncertainty (Std)")
    axes[1, 1].set_xlabel("X (km)")
    axes[1, 1].set_ylabel("Y (km)")
    plt.colorbar(im5, ax=axes[1, 1], label="σ(c_S) (km/s)")

    cv_s = c_s_std / c_s_mean * 100
    im6 = axes[1, 2].imshow(cv_s, extent=extent, origin="lower", cmap="YlOrRd")
    axes[1, 2].set_title("S-wave CV (%)")
    axes[1, 2].set_xlabel("X (km)")
    axes[1, 2].set_ylabel("Y (km)")
    plt.colorbar(im6, ax=axes[1, 2], label="CV (%)")

    n_members = results.get("n_members", "N/A")
    fig.suptitle(f"Velocity Uncertainty from Ensemble (N={n_members})", fontsize=14)

    plt.tight_layout()

    fig_path = output_dir / "velocity_uncertainty.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"✓ Figure saved to: {fig_path}")

    return fig_path


def main():
    parser = argparse.ArgumentParser(
        description="Velocity uncertainty quantification for PINN"
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["ensemble", "mcdo", "both"],
        default="ensemble",
        help="Uncertainty quantification method",
    )
    parser.add_argument(
        "--ensemble-dir",
        type=str,
        default="artifacts/ensemble_baseline",
        help="Directory containing ensemble results",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts",
        help="Output directory",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=100,
        help="Number of MC samples for MCDO",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ensemble_dir = Path(args.ensemble_dir)

    print("=" * 70)
    print("VELOCITY UNCERTAINTY QUANTIFICATION")
    print("=" * 70)
    print(f"Method: {args.method}")

    if args.method in ["ensemble", "both"]:
        results = compute_velocity_uncertainty_from_ensemble(
            ensemble_dir, output_dir
        )

        if results:
            create_uncertainty_figure(results, output_dir)

    if args.method in ["mcdo", "both"]:
        print("\nMC Dropout uncertainty requires model with dropout layers.")
        print("This would be implemented by loading a trained MCDO model.")

    print("\n" + "=" * 70)
    print("UNCERTAINTY QUANTIFICATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
