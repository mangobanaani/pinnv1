#!/usr/bin/env python3
"""
Analyze ensemble convergence: how statistics stabilize with increasing N.

This script shows how cumulative mean and std evolve as more ensemble
members are added, helping determine the minimum N needed for robust statistics.

Usage:
    python scripts/plot_ensemble_convergence.py --ensemble-dir artifacts/ensemble_baseline
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def load_ensemble_results(ensemble_dir):
    """Load all results files from ensemble directory."""
    ensemble_path = Path(ensemble_dir)

    if not ensemble_path.exists():
        raise FileNotFoundError(f"Ensemble directory not found: {ensemble_dir}")

    result_files = sorted(ensemble_path.glob("results_seed*.pt"))

    if len(result_files) == 0:
        raise FileNotFoundError(f"No results files found in {ensemble_dir}")

    print(f"Found {len(result_files)} ensemble members")

    results = []
    for result_file in result_files:
        try:
            data = torch.load(result_file, map_location="cpu", weights_only=False)
            results.append(data)
        except Exception as e:
            print(f"Warning: Failed to load {result_file}: {e}")

    print(f"Successfully loaded {len(results)} ensemble members")
    return results


def extract_metric_values(results, metric_key):
    """Extract specific metric from all results."""
    values = []

    for result in results:
        m = result["metrics"]

        if metric_key in ["corr_p", "corr_s", "rmse_p", "rmse_s", "ssim_p", "ssim_s"]:
            value = m.get(metric_key, np.nan)
        elif metric_key in ["var_ratio_p", "var_ratio_s"]:
            # Compute variance ratio
            wave = "P" if "p" in metric_key else "S"
            c_true_key = f"c_{wave}_true"
            c_inv_key = f"c_{wave}_inv"

            c_true = (
                m[c_true_key] if isinstance(m[c_true_key], np.ndarray) else m[c_true_key].numpy()
            )
            c_inv = m[c_inv_key] if isinstance(m[c_inv_key], np.ndarray) else m[c_inv_key].numpy()

            true_std = np.std(c_true)
            pred_std = np.std(c_inv)

            value = (pred_std / true_std) * 100 if true_std > 0 else 0
        else:
            value = np.nan

        values.append(value)

    return np.array(values)


def compute_cumulative_statistics(values):
    """Compute cumulative mean and std as N increases."""
    n_members = len(values)

    cumulative_mean = np.zeros(n_members)
    cumulative_std = np.zeros(n_members)

    for i in range(1, n_members + 1):
        subset = values[:i]
        cumulative_mean[i - 1] = np.mean(subset)
        cumulative_std[i - 1] = np.std(subset, ddof=1) if i > 1 else 0.0

    return cumulative_mean, cumulative_std


def plot_convergence(ensemble_dir, output_path):
    """Create convergence analysis plots."""
    results = load_ensemble_results(ensemble_dir)
    n_members = len(results)

    if n_members < 3:
        print(f"Warning: Need at least 3 members for convergence analysis (have {n_members})")
        return

    # Metrics to analyze
    metrics_to_plot = [
        ("corr_p", "P-wave Correlation"),
        ("corr_s", "S-wave Correlation"),
        ("var_ratio_p", "P-wave Variance Ratio (%)"),
        ("var_ratio_s", "S-wave Variance Ratio (%)"),
        ("rmse_p", "P-wave RMSE (km/s)"),
        ("ssim_p", "P-wave SSIM"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, (metric_key, label) in enumerate(metrics_to_plot):
        ax = axes[idx]

        # Extract values
        values = extract_metric_values(results, metric_key)

        if np.all(np.isnan(values)):
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(label)
            continue

        # Compute cumulative statistics
        cumulative_mean, cumulative_std = compute_cumulative_statistics(values)
        n_range = np.arange(1, n_members + 1)

        # Plot cumulative mean
        ax.plot(n_range, cumulative_mean, "b-", linewidth=2, label="Cumulative mean")

        # Plot confidence band
        upper = cumulative_mean + cumulative_std
        lower = cumulative_mean - cumulative_std
        ax.fill_between(n_range, lower, upper, alpha=0.3, color="blue", label="± 1 std")

        # Plot individual values
        ax.scatter(n_range, values, alpha=0.4, s=30, color="gray", label="Individual values")

        # Final value reference line
        final_mean = cumulative_mean[-1]
        ax.axhline(
            final_mean,
            color="red",
            linestyle="--",
            linewidth=1,
            alpha=0.5,
            label=f"Final: {final_mean:.4f}",
        )

        ax.set_xlabel("Number of Ensemble Members (N)", fontsize=10)
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(f"{label}\n(Final: {final_mean:.4f} ± {cumulative_std[-1]:.4f})", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")

        # Set x-axis to start at 1
        ax.set_xlim(0.5, n_members + 0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nConvergence plot saved to: {output_path}")
    plt.close()


def assess_convergence(ensemble_dir):
    """Assess whether ensemble has converged."""
    results = load_ensemble_results(ensemble_dir)
    n_members = len(results)

    if n_members < 10:
        print("\n⚠ Warning: N < 10 is too small to assess convergence")
        return

    print("\n" + "=" * 80)
    print("CONVERGENCE ASSESSMENT")
    print("=" * 80)

    metrics = ["corr_p", "var_ratio_p", "rmse_p"]
    labels = ["P-wave Correlation", "Variance Ratio", "RMSE"]

    for metric, label in zip(metrics, labels):
        values = extract_metric_values(results, metric)

        if np.all(np.isnan(values)):
            continue

        # Compare first half vs second half
        n_half = n_members // 2
        first_half_mean = np.mean(values[:n_half])
        second_half_mean = np.mean(values[n_half:])

        # Compare last 20% vs previous 20%
        n_fifth = max(3, n_members // 5)
        recent_mean = np.mean(values[-n_fifth:])
        previous_mean = (
            np.mean(values[-2 * n_fifth : -n_fifth])
            if n_members >= 2 * n_fifth
            else first_half_mean
        )

        diff_half = abs(second_half_mean - first_half_mean) / (abs(first_half_mean) + 1e-10)
        diff_recent = abs(recent_mean - previous_mean) / (abs(previous_mean) + 1e-10)

        print(f"\n{label}:")
        print(f"  First half mean: {first_half_mean:.4f}")
        print(f"  Second half mean: {second_half_mean:.4f}")
        print(f"  Relative difference: {diff_half:.2%}")

        if diff_recent < 0.05:
            print("  ✓ CONVERGED (recent change < 5%)")
        elif diff_recent < 0.10:
            print("  ~ STABILIZING (recent change < 10%)")
        else:
            print("  ⚠ NOT CONVERGED (recent change > 10%)")
            print(f"    Recommendation: Increase N to {n_members + 10}-{n_members + 20}")

    print("=" * 80)

    # Overall recommendation
    print("\nOVERALL RECOMMENDATION:")
    if n_members < 20:
        print(f"  Current N={n_members} is small. Recommend N≥30 for publication.")
    elif n_members < 30:
        print(f"  Current N={n_members} is acceptable. Consider N≥50 for stronger statistics.")
    elif n_members < 50:
        print(f"  Current N={n_members} is good. Sufficient for publication.")
    else:
        print(f"  Current N={n_members} is excellent. More than sufficient.")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze ensemble convergence and determine minimum N"
    )
    parser.add_argument(
        "--ensemble-dir", type=str, required=True, help="Directory containing ensemble results"
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Output path for convergence plot (default: ensemble_dir/convergence.png)",
    )

    args = parser.parse_args()

    if args.output_path is None:
        args.output_path = str(Path(args.ensemble_dir) / "convergence_analysis.png")

    print("=" * 80)
    print("ENSEMBLE CONVERGENCE ANALYSIS")
    print("=" * 80)
    print(f"Ensemble directory: {args.ensemble_dir}")
    print(f"Output path: {args.output_path}")
    print("=" * 80)

    # Create convergence plot
    print("\nCreating convergence plots...")
    plot_convergence(args.ensemble_dir, args.output_path)

    # Assess convergence
    assess_convergence(args.ensemble_dir)

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
