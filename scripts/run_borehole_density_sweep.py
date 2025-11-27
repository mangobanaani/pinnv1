#!/usr/bin/env python3
"""Run and evaluate borehole density sweep experiment.

Trains PINN with 4, 16, 36, 64 boreholes and evaluates correlation
to empirically validate Nyquist sampling requirements.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch


def train_config(config_name, borehole_file, checkpoint_file, epochs=5000):
    """Train PINN for given borehole configuration."""
    print(f"\n{'='*80}")
    print(f"TRAINING: {config_name}")
    print(f"{'='*80}")

    cmd = [
        "python",
        "-u",
        "scripts/train_pinn_borehole.py",
        "--checkerboard-data",
        "data/synthetic/checkerboard.pt",
        "--borehole-data",
        borehole_file,
        "--epochs",
        str(epochs),
        "--gamma",
        "0.01",
        "--lambda-data",
        "100000.0",
        "--lambda-borehole",
        "500.0",
        "--checkpoint",
        checkpoint_file,
    ]

    result = subprocess.run(cmd, cwd=ROOT)
    return result.returncode == 0


def compute_correlation(checkpoint_path, data_path, device):
    """Compute correlation coefficient for trained model."""
    from scripts.train_pinn_borehole import PINN_Borehole

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)
    config = checkpoint["config"]

    # Create model
    model = PINN_Borehole(
        hidden_dim=config.get("hidden_dim", 128),
        depth=config.get("depth", 6),
        vnn_hidden_dim=config.get("vnn_hidden_dim", 64),
        vnn_depth=config.get("vnn_depth", 4),
    ).to(device)

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # Load ground truth
    data = torch.load(data_path, weights_only=False)
    c_P_true = data["ground_truth_c_P"].to(device)
    c_S_true = data["ground_truth_c_S"].to(device)
    x_grid = data["x_grid"].to(device)
    y_grid = data["y_grid"].to(device)

    # Predict on grid (surface, z=0)
    nx, ny = x_grid.shape
    x_flat = x_grid.reshape(-1, 1)
    y_flat = y_grid.reshape(-1, 1)
    z_flat = torch.zeros_like(x_flat)

    xyz = torch.cat([x_flat, y_flat, z_flat], dim=1)

    with torch.no_grad():
        c_pred = model.forward_velocity(x_flat, y_flat, z_flat)

    c_P_pred = c_pred[:, 0].reshape(nx, ny)
    c_S_pred = c_pred[:, 1].reshape(nx, ny)

    # Compute correlation
    c_P_pred_np = c_P_pred.cpu().numpy().ravel()
    c_P_true_np = c_P_true.cpu().numpy().ravel()
    c_S_pred_np = c_S_pred.cpu().numpy().ravel()
    c_S_true_np = c_S_true.cpu().numpy().ravel()

    r_P = np.corrcoef(c_P_pred_np, c_P_true_np)[0, 1]
    r_S = np.corrcoef(c_S_pred_np, c_S_true_np)[0, 1]

    # Compute variance recovery
    var_P = (np.var(c_P_pred_np) / np.var(c_P_true_np)) * 100
    var_S = (np.var(c_S_pred_np) / np.var(c_S_true_np)) * 100

    return {
        "r_P": r_P,
        "r_S": r_S,
        "var_P": var_P,
        "var_S": var_S,
    }


def create_figure(results, output_path):
    """Create publication-quality figure."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    n_boreholes = [r["n_boreholes"] for r in results]
    spacings = [r["spacing"] for r in results]
    r_P = [r["metrics"]["r_P"] for r in results]
    r_S = [r["metrics"]["r_S"] for r in results]
    var_P = [r["metrics"]["var_P"] for r in results]
    var_S = [r["metrics"]["var_S"] for r in results]

    # Plot 1: Correlation vs Number of Boreholes
    axes[0].plot(n_boreholes, r_P, "o-", linewidth=2, markersize=10, label="P-wave", color="C0")
    axes[0].plot(n_boreholes, r_S, "s-", linewidth=2, markersize=10, label="S-wave", color="C1")
    axes[0].axhline(0.8, color="green", linestyle="--", alpha=0.5, label="Good recovery (r=0.8)")
    axes[0].axhline(0.0, color="red", linestyle="--", alpha=0.5)
    axes[0].set_xlabel("Number of Boreholes", fontsize=12)
    axes[0].set_ylabel("Correlation Coefficient (r)", fontsize=12)
    axes[0].set_title("Velocity Inversion Quality vs Borehole Density", fontsize=13, weight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(-0.1, 1.0)

    # Add spacing annotations
    for i, (nb, sp) in enumerate(zip(n_boreholes, spacings)):
        axes[0].annotate(
            f"{sp:.1f} km",
            (nb, -0.05),
            fontsize=9,
            ha="center",
            color="gray",
        )
    axes[0].text(
        0.5,
        -0.15,
        "Borehole spacing",
        transform=axes[0].transAxes,
        fontsize=9,
        ha="center",
        color="gray",
    )

    # Plot 2: Variance Recovery vs Spacing
    axes[1].plot(spacings, var_P, "o-", linewidth=2, markersize=10, label="P-wave", color="C0")
    axes[1].plot(spacings, var_S, "s-", linewidth=2, markersize=10, label="S-wave", color="C1")
    axes[1].axvline(12.5, color="green", linestyle="--", alpha=0.5, label="Nyquist limit (12.5 km)")
    axes[1].axhline(80, color="green", linestyle=":", alpha=0.5, label="Good recovery (80%)")
    axes[1].set_xlabel("Borehole Spacing (km)", fontsize=12)
    axes[1].set_ylabel("Variance Recovery (%)", fontsize=12)
    axes[1].set_title("Sampling Resolution vs Nyquist Criterion", fontsize=13, weight="bold")
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].invert_xaxis()  # Smaller spacing (better) on right
    axes[1].set_ylim(0, 110)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\n✓ Saved figure: {output_path}")


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    configs = [
        {
            "name": "4 boreholes",
            "n_boreholes": 4,
            "spacing": 33.3,
            "borehole_file": "data/synthetic/borehole_observations_4bh.pt",
            "checkpoint": "artifacts/pinn_borehole_density_4bh.pt",
        },
        {
            "name": "16 boreholes",
            "n_boreholes": 16,
            "spacing": 20.0,
            "borehole_file": "data/synthetic/borehole_observations_16bh.pt",
            "checkpoint": "artifacts/pinn_borehole_density_16bh.pt",
        },
        {
            "name": "36 boreholes",
            "n_boreholes": 36,
            "spacing": 14.3,
            "borehole_file": "data/synthetic/borehole_observations_36bh.pt",
            "checkpoint": "artifacts/pinn_borehole_density_36bh.pt",
        },
        {
            "name": "64 boreholes",
            "n_boreholes": 64,
            "spacing": 11.1,
            "borehole_file": "data/synthetic/borehole_observations_64bh.pt",
            "checkpoint": "artifacts/pinn_borehole_density_64bh.pt",
        },
    ]

    print("\n" + "=" * 80)
    print("BOREHOLE DENSITY SWEEP EXPERIMENT")
    print("=" * 80)
    print("Configurations:")
    for cfg in configs:
        print(f"  - {cfg['name']}: spacing={cfg['spacing']} km")
    print()

    # Train all configurations (skip if checkpoint exists)
    for cfg in configs:
        checkpoint_path = Path(cfg["checkpoint"])
        if checkpoint_path.exists():
            print(f"\n✓ {cfg['name']}: checkpoint exists, skipping training")
        else:
            success = train_config(
                cfg["name"],
                cfg["borehole_file"],
                cfg["checkpoint"],
                epochs=5000,
            )
            if not success:
                print(f"✗ Training failed for {cfg['name']}")
                return

    # Evaluate all configurations
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print(f"{'Config':<20} {'N':<6} {'Spacing':<12} {'r_P':<8} {'r_S':<8} {'Var_P':<10} {'Var_S':<10}")
    print("-" * 80)

    results = []
    data_path = Path("data/synthetic/checkerboard.pt")

    for cfg in configs:
        checkpoint_path = Path(cfg["checkpoint"])
        if not checkpoint_path.exists():
            print(f"✗ {cfg['name']}: checkpoint not found")
            continue

        metrics = compute_correlation(checkpoint_path, data_path, device)

        print(
            f"{cfg['name']:<20} "
            f"{cfg['n_boreholes']:<6} "
            f"{cfg['spacing']:<12.1f} "
            f"{metrics['r_P']:<8.3f} "
            f"{metrics['r_S']:<8.3f} "
            f"{metrics['var_P']:<10.1f} "
            f"{metrics['var_S']:<10.1f}"
        )

        results.append(
            {
                "name": cfg["name"],
                "n_boreholes": cfg["n_boreholes"],
                "spacing": cfg["spacing"],
                "metrics": metrics,
            }
        )

    print("=" * 80)

    # Create figure
    if len(results) == len(configs):
        output_path = Path("artifacts/borehole_density_sweep_results.png")
        create_figure(results, output_path)

        # Save numerical results
        results_file = Path("artifacts/borehole_density_sweep_results.txt")
        with open(results_file, "w") as f:
            f.write("BOREHOLE DENSITY SWEEP RESULTS\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"{'Config':<20} {'N':<6} {'Spacing':<12} {'r_P':<8} {'r_S':<8} {'Var_P':<10} {'Var_S':<10}\n")
            f.write("-" * 80 + "\n")
            for r in results:
                f.write(
                    f"{r['name']:<20} "
                    f"{r['n_boreholes']:<6} "
                    f"{r['spacing']:<12.1f} "
                    f"{r['metrics']['r_P']:<8.3f} "
                    f"{r['metrics']['r_S']:<8.3f} "
                    f"{r['metrics']['var_P']:<10.1f} "
                    f"{r['metrics']['var_S']:<10.1f}\n"
                )
            f.write("=" * 80 + "\n")
        print(f"✓ Saved results: {results_file}")

        print("\n" + "=" * 80)
        print("KEY FINDINGS")
        print("=" * 80)
        print("Block size: 25 km → Nyquist requires spacing < 12.5 km")
        print("\nObserved transition:")
        for r in results:
            status = "✓" if r["spacing"] < 12.5 else "✗"
            quality = "Good" if r["metrics"]["r_P"] > 0.6 else "Poor"
            print(f"  {status} {r['n_boreholes']:>2} boreholes ({r['spacing']:>4.1f} km): r_P={r['metrics']['r_P']:.3f} - {quality}")
        print("=" * 80)


if __name__ == "__main__":
    main()
