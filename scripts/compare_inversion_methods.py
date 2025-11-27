#!/usr/bin/env python
"""Compare different inversion methods: baseline, travel-time, curriculum learning.

Generates comprehensive comparison plots and metrics table for manuscript.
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
from matplotlib.gridspec import GridSpec


def load_inversion_results(checkpoint_path: str, device: torch.device):
    """Load saved inversion results."""
    data = torch.load(checkpoint_path, map_location=device, weights_only=False)
    return data


def compute_metrics(c_true: torch.Tensor, c_inv: torch.Tensor) -> dict:
    """Compute comparison metrics between true and inverted velocity."""
    c_true_np = c_true.cpu().numpy().flatten()
    c_inv_np = c_inv.cpu().numpy().flatten()

    # Correlation
    corr = np.corrcoef(c_true_np, c_inv_np)[0, 1]

    # RMSE
    rmse = np.sqrt(np.mean((c_true_np - c_inv_np) ** 2))

    # Standard deviation
    std_true = np.std(c_true_np)
    std_inv = np.std(c_inv_np)

    # Mean absolute error
    mae = np.mean(np.abs(c_true_np - c_inv_np))

    # SSIM (simplified structural similarity)
    mean_true = np.mean(c_true_np)
    mean_inv = np.mean(c_inv_np)
    cov = np.mean((c_true_np - mean_true) * (c_inv_np - mean_inv))
    ssim = (
        (2 * mean_true * mean_inv + 1e-8)
        * (2 * cov + 1e-8)
        / ((mean_true**2 + mean_inv**2 + 1e-8) * (std_true**2 + std_inv**2 + 1e-8))
    )

    return {
        "correlation": corr,
        "rmse": rmse,
        "mae": mae,
        "std_true": std_true,
        "std_inv": std_inv,
        "ssim": ssim,
    }


def create_comparison_figure(
    results: dict,
    ground_truth: torch.Tensor | None,
    output_path: str = "artifacts/method_comparison.png",
):
    """Create comprehensive comparison figure.

    Args:
        results: Dict with keys 'baseline', 'traveltime', 'curriculum', each containing
                velocity fields and metrics
        ground_truth: Optional ground truth velocity field for synthetic tests
        output_path: Save path for figure
    """
    n_methods = len(results)
    has_gt = ground_truth is not None

    if has_gt:
        n_rows = n_methods + 1  # +1 for ground truth
    else:
        n_rows = n_methods

    fig = plt.figure(figsize=(15, 4 * n_rows))
    gs = GridSpec(n_rows, 4, figure=fig, hspace=0.3, wspace=0.3)

    row_idx = 0

    # Ground truth (if available)
    if has_gt:
        gt_P = ground_truth[:, :, 0].cpu().numpy()
        gt_S = ground_truth[:, :, 1].cpu().numpy()

        ax1 = fig.add_subplot(gs[row_idx, 0])
        im1 = ax1.imshow(gt_P, origin="lower", cmap="seismic", vmin=3.0, vmax=5.0)
        ax1.set_title("Ground Truth: P-wave velocity")
        ax1.set_xlabel("X (km)")
        ax1.set_ylabel("Y (km)")
        plt.colorbar(im1, ax=ax1, label="c_P (km/s)")

        ax2 = fig.add_subplot(gs[row_idx, 1])
        im2 = ax2.imshow(gt_S, origin="lower", cmap="seismic", vmin=1.5, vmax=2.5)
        ax2.set_title("Ground Truth: S-wave velocity")
        ax2.set_xlabel("X (km)")
        ax2.set_ylabel("Y (km)")
        plt.colorbar(im2, ax=ax2, label="c_S (km/s)")

        ax3 = fig.add_subplot(gs[row_idx, 2])
        ax3.hist(gt_P.flatten(), bins=50, alpha=0.7, label="P-wave", color="blue")
        ax3.hist(gt_S.flatten(), bins=50, alpha=0.7, label="S-wave", color="red")
        ax3.set_xlabel("Velocity (km/s)")
        ax3.set_ylabel("Frequency")
        ax3.set_title("Ground Truth Distribution")
        ax3.legend()

        # Text summary
        ax4 = fig.add_subplot(gs[row_idx, 3])
        ax4.axis("off")
        summary_text = (
            f"Ground Truth Statistics:\n\n"
            f"P-wave:\n"
            f"  Mean: {gt_P.mean():.3f} km/s\n"
            f"  Std: {gt_P.std():.3f} km/s\n"
            f"  Range: [{gt_P.min():.3f}, {gt_P.max():.3f}]\n\n"
            f"S-wave:\n"
            f"  Mean: {gt_S.mean():.3f} km/s\n"
            f"  Std: {gt_S.std():.3f} km/s\n"
            f"  Range: [{gt_S.min():.3f}, {gt_S.max():.3f}]"
        )
        ax4.text(
            0.1, 0.5, summary_text, fontsize=10, family="monospace", verticalalignment="center"
        )

        row_idx += 1

    # Each method
    method_names = {
        "baseline": "Baseline (λ_data=1000)",
        "traveltime": "Travel-Time Constraint",
        "curriculum": "Curriculum Learning",
    }

    for method_key, method_data in results.items():
        c_inv = method_data["velocity"]
        metrics = method_data["metrics"]

        c_P = c_inv[:, :, 0].cpu().numpy()
        c_S = c_inv[:, :, 1].cpu().numpy()

        # P-wave velocity
        ax1 = fig.add_subplot(gs[row_idx, 0])
        im1 = ax1.imshow(c_P, origin="lower", cmap="seismic", vmin=3.0, vmax=5.0)
        ax1.set_title(f"{method_names.get(method_key, method_key)}: P-wave")
        ax1.set_xlabel("X (km)")
        ax1.set_ylabel("Y (km)")
        plt.colorbar(im1, ax=ax1, label="c_P (km/s)")

        # S-wave velocity
        ax2 = fig.add_subplot(gs[row_idx, 1])
        im2 = ax2.imshow(c_S, origin="lower", cmap="seismic", vmin=1.5, vmax=2.5)
        ax2.set_title(f"{method_names.get(method_key, method_key)}: S-wave")
        ax2.set_xlabel("X (km)")
        ax2.set_ylabel("Y (km)")
        plt.colorbar(im2, ax=ax2, label="c_S (km/s)")

        # Distribution
        ax3 = fig.add_subplot(gs[row_idx, 2])
        ax3.hist(c_P.flatten(), bins=50, alpha=0.7, label="P-wave", color="blue")
        ax3.hist(c_S.flatten(), bins=50, alpha=0.7, label="S-wave", color="red")
        if has_gt:
            gt_P = ground_truth[:, :, 0].cpu().numpy()
            gt_S = ground_truth[:, :, 1].cpu().numpy()
            ax3.hist(gt_P.flatten(), bins=50, alpha=0.3, label="GT P", color="cyan", linestyle="--")
            ax3.hist(
                gt_S.flatten(), bins=50, alpha=0.3, label="GT S", color="orange", linestyle="--"
            )
        ax3.set_xlabel("Velocity (km/s)")
        ax3.set_ylabel("Frequency")
        ax3.set_title(f"Distribution: {method_names.get(method_key, method_key)}")
        ax3.legend()

        # Metrics text
        ax4 = fig.add_subplot(gs[row_idx, 3])
        ax4.axis("off")

        if has_gt and "P" in metrics and "S" in metrics:
            metrics_text = (
                f"{method_names.get(method_key, method_key)}\n\n"
                f"P-wave Metrics:\n"
                f"  Correlation: {metrics['P']['correlation']:.4f}\n"
                f"  RMSE: {metrics['P']['rmse']:.4f} km/s\n"
                f"  MAE: {metrics['P']['mae']:.4f} km/s\n"
                f"  Std (inv): {metrics['P']['std_inv']:.4f} km/s\n"
                f"  SSIM: {metrics['P']['ssim']:.4f}\n\n"
                f"S-wave Metrics:\n"
                f"  Correlation: {metrics['S']['correlation']:.4f}\n"
                f"  RMSE: {metrics['S']['rmse']:.4f} km/s\n"
                f"  MAE: {metrics['S']['mae']:.4f} km/s\n"
                f"  Std (inv): {metrics['S']['std_inv']:.4f} km/s\n"
                f"  SSIM: {metrics['S']['ssim']:.4f}"
            )
        else:
            metrics_text = (
                f"{method_names.get(method_key, method_key)}\n\n"
                f"P-wave:\n"
                f"  Mean: {c_P.mean():.3f} km/s\n"
                f"  Std: {c_P.std():.3f} km/s\n"
                f"  Range: [{c_P.min():.3f}, {c_P.max():.3f}]\n\n"
                f"S-wave:\n"
                f"  Mean: {c_S.mean():.3f} km/s\n"
                f"  Std: {c_S.std():.3f} km/s\n"
                f"  Range: [{c_S.min():.3f}, {c_S.max():.3f}]\n\n"
                f"Training Loss: {method_data.get('loss', 'N/A')}"
            )

        ax4.text(0.1, 0.5, metrics_text, fontsize=9, family="monospace", verticalalignment="center")

        row_idx += 1

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\nComparison figure saved: {output_path}")
    plt.close()


def generate_metrics_table(results: dict, ground_truth: torch.Tensor | None, output_path: str):
    """Generate LaTeX table of metrics for manuscript."""

    table_lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Comparison of inversion methods on synthetic checkerboard test (25 km blocks).}",
        "\\label{tab:method_comparison}",
        "\\begin{tabular}{lcccccc}",
        "\\hline",
        "Method & $\\lambda_{data}$ & Correlation & RMSE & Std($c_P$) & SSIM & Training Time \\\\",
        "\\hline",
    ]

    method_info = {
        "baseline": ("Baseline", 1000, "1.5 hr"),
        "traveltime": ("Travel-Time", "1000 + 100 TT", "2 days"),
        "curriculum": ("Curriculum", "1→1000", "1.5 hr"),
    }

    if ground_truth is not None:
        gt_std = ground_truth[:, :, 0].std().item()
        table_lines.append(f"Ground Truth & - & 1.000 & 0.000 & {gt_std:.3f} & 1.000 & - \\\\")
        table_lines.append("\\hline")

    for method_key, method_data in results.items():
        if method_key in method_info:
            name, lambda_str, time_str = method_info[method_key]
            metrics = method_data["metrics"]

            if "P" in metrics:
                m = metrics["P"]
                corr = m["correlation"]
                rmse = m["rmse"]
                std = m["std_inv"]
                ssim = m["ssim"]

                table_lines.append(
                    f"{name} & {lambda_str} & {corr:.4f} & {rmse:.3f} & {std:.3f} & {ssim:.3f} & {time_str} \\\\"
                )

    table_lines.extend(
        [
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )

    with open(output_path, "w") as f:
        f.write("\n".join(table_lines))

    print(f"LaTeX table saved: {output_path}")
    print("\nTable preview:")
    print("\n".join(table_lines))


def main():
    parser = argparse.ArgumentParser(description="Compare inversion methods")
    parser.add_argument("--baseline", type=str, help="Baseline checkpoint")
    parser.add_argument("--traveltime", type=str, help="Travel-time checkpoint")
    parser.add_argument("--curriculum", type=str, help="Curriculum checkpoint")
    parser.add_argument("--ground-truth", type=str, help="Ground truth data (synthetic tests)")
    parser.add_argument("--output-fig", type=str, default="artifacts/method_comparison.png")
    parser.add_argument("--output-table", type=str, default="artifacts/method_comparison_table.tex")
    args = parser.parse_args()

    device = torch.device("cpu")

    # Load ground truth if available
    ground_truth = None
    if args.ground_truth:
        print(f"Loading ground truth from: {args.ground_truth}")
        gt_data = torch.load(args.ground_truth, map_location=device, weights_only=False)
        ground_truth = gt_data["velocity"]  # Expected shape: (nx, ny, 2)

    # Load results from each method
    results = {}

    if args.baseline:
        print(f"Loading baseline results: {args.baseline}")
        baseline = load_inversion_results(args.baseline, device)
        # Extract velocity field (implement based on your checkpoint structure)
        # Placeholder:
        results["baseline"] = {
            "velocity": baseline.get("velocity", torch.zeros(100, 100, 2)),
            "metrics": {},
            "loss": baseline.get("loss", None),
        }

    if args.traveltime:
        print(f"Loading travel-time results: {args.traveltime}")
        traveltime = load_inversion_results(args.traveltime, device)
        results["traveltime"] = {
            "velocity": traveltime.get("velocity", torch.zeros(100, 100, 2)),
            "metrics": {},
            "loss": traveltime.get("loss", None),
        }

    if args.curriculum:
        print(f"Loading curriculum results: {args.curriculum}")
        curriculum = load_inversion_results(args.curriculum, device)
        results["curriculum"] = {
            "velocity": curriculum.get("velocity", torch.zeros(100, 100, 2)),
            "metrics": {},
            "loss": curriculum.get("loss", None),
        }

    # Compute metrics against ground truth
    if ground_truth is not None:
        for method_key, method_data in results.items():
            c_inv = method_data["velocity"]
            metrics_P = compute_metrics(ground_truth[:, :, 0], c_inv[:, :, 0])
            metrics_S = compute_metrics(ground_truth[:, :, 1], c_inv[:, :, 1])
            method_data["metrics"] = {"P": metrics_P, "S": metrics_S}

    # Create comparison figure
    create_comparison_figure(results, ground_truth, args.output_fig)

    # Generate LaTeX table
    generate_metrics_table(results, ground_truth, args.output_table)


if __name__ == "__main__":
    main()
