#!/usr/bin/env python3
"""
Analyze ensemble inversion results to quantify uncertainty.

This script aggregates results from multiple PINN training runs with
different random seeds to compute uncertainty estimates for all metrics.

Usage:
    python scripts/analyze_ensemble.py --ensemble-dir artifacts/ensemble_baseline
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats


def load_ensemble_results(ensemble_dir):
    """Load all results files from ensemble directory."""
    ensemble_path = Path(ensemble_dir)

    if not ensemble_path.exists():
        raise FileNotFoundError(f"Ensemble directory not found: {ensemble_dir}")

    # Find all result files
    result_files = sorted(ensemble_path.glob("results_seed*.pt"))

    if len(result_files) == 0:
        raise FileNotFoundError(f"No results files found in {ensemble_dir}")

    print(f"Found {len(result_files)} ensemble members")

    # Load all results
    results = []
    failed_seeds = []

    for result_file in result_files:
        try:
            data = torch.load(result_file, map_location="cpu", weights_only=False)
            results.append(data)
        except Exception as e:
            seed = result_file.stem.split("seed")[-1]
            failed_seeds.append(seed)
            print(f"Warning: Failed to load {result_file}: {e}")

    if len(failed_seeds) > 0:
        print(f"Failed seeds: {failed_seeds}")

    print(f"Successfully loaded {len(results)} ensemble members")

    return results


def extract_metrics(results):
    """Extract metrics from all ensemble members."""
    metrics = {
        "corr_p": [],
        "corr_s": [],
        "rmse_p": [],
        "rmse_s": [],
        "ssim_p": [],
        "ssim_s": [],
        "var_ratio_p": [],
        "var_ratio_s": [],
        "true_std_p": [],
        "pred_std_p": [],
        "true_std_s": [],
        "pred_std_s": [],
    }

    for result in results:
        m = result["metrics"]

        metrics["corr_p"].append(m.get("corr_p", np.nan))
        metrics["corr_s"].append(m.get("corr_s", np.nan))
        metrics["rmse_p"].append(m.get("rmse_p", np.nan))
        metrics["rmse_s"].append(m.get("rmse_s", np.nan))
        metrics["ssim_p"].append(m.get("ssim_p", np.nan))
        metrics["ssim_s"].append(m.get("ssim_s", np.nan))

        # Compute variance ratios
        c_P_true = m["c_P_true"] if isinstance(m["c_P_true"], np.ndarray) else m["c_P_true"].numpy()
        c_P_inv = m["c_P_inv"] if isinstance(m["c_P_inv"], np.ndarray) else m["c_P_inv"].numpy()
        c_S_true = m["c_S_true"] if isinstance(m["c_S_true"], np.ndarray) else m["c_S_true"].numpy()
        c_S_inv = m["c_S_inv"] if isinstance(m["c_S_inv"], np.ndarray) else m["c_S_inv"].numpy()

        true_std_p = np.std(c_P_true)
        pred_std_p = np.std(c_P_inv)
        true_std_s = np.std(c_S_true)
        pred_std_s = np.std(c_S_inv)

        metrics["true_std_p"].append(true_std_p)
        metrics["pred_std_p"].append(pred_std_p)
        metrics["true_std_s"].append(true_std_s)
        metrics["pred_std_s"].append(pred_std_s)
        metrics["var_ratio_p"].append((pred_std_p / true_std_p) * 100 if true_std_p > 0 else 0)
        metrics["var_ratio_s"].append((pred_std_s / true_std_s) * 100 if true_std_s > 0 else 0)

    # Convert to arrays
    for key in metrics:
        metrics[key] = np.array(metrics[key])

    return metrics


def compute_statistics(metrics):
    """Compute mean, std, and confidence intervals for all metrics."""
    stats_dict = {}

    for key, values in metrics.items():
        # Remove NaN values
        valid_values = values[~np.isnan(values)]

        if len(valid_values) == 0:
            continue

        stats_dict[key] = {
            "mean": np.mean(valid_values),
            "std": np.std(valid_values, ddof=1),  # Sample std
            "median": np.median(valid_values),
            "ci_95": np.percentile(valid_values, [2.5, 97.5]),
            "min": np.min(valid_values),
            "max": np.max(valid_values),
            "n": len(valid_values),
        }

    return stats_dict


def print_statistics_table(ensemble_stats):
    """Print formatted statistics table."""
    print("\n" + "=" * 90)
    print("ENSEMBLE STATISTICS (Mean ± Std [95% CI])")
    print("=" * 90)

    metrics_order = [
        ("corr_p", "P-wave Correlation"),
        ("corr_s", "S-wave Correlation"),
        ("var_ratio_p", "P-wave Variance Ratio (%)"),
        ("var_ratio_s", "S-wave Variance Ratio (%)"),
        ("rmse_p", "P-wave RMSE (km/s)"),
        ("rmse_s", "S-wave RMSE (km/s)"),
        ("ssim_p", "P-wave SSIM"),
        ("ssim_s", "S-wave SSIM"),
    ]

    for key, label in metrics_order:
        if key not in ensemble_stats:
            continue

        s = ensemble_stats[key]
        print(
            f'{label:<30}: {s["mean"]:>8.4f} ± {s["std"]:>6.4f}   '
            f'[{s["ci_95"][0]:>7.4f}, {s["ci_95"][1]:>7.4f}]   '
            f'(n={s["n"]})'
        )

    print("=" * 90)


def plot_ensemble_distributions(metrics, ensemble_stats, output_path):
    """Create visualization of metric distributions."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    metrics_to_plot = [
        ("corr_p", "P-wave Correlation"),
        ("corr_s", "S-wave Correlation"),
        ("var_ratio_p", "P-wave Variance Ratio (%)"),
        ("var_ratio_s", "S-wave Variance Ratio (%)"),
        ("rmse_p", "P-wave RMSE (km/s)"),
        ("rmse_s", "S-wave RMSE (km/s)"),
        ("ssim_p", "P-wave SSIM"),
        ("ssim_s", "S-wave SSIM"),
    ]

    for idx, (key, label) in enumerate(metrics_to_plot):
        ax = axes[idx]

        if key not in metrics:
            ax.axis("off")
            continue

        values = metrics[key][~np.isnan(metrics[key])]
        s = ensemble_stats[key]

        # Histogram
        ax.hist(values, bins=20, alpha=0.6, color="steelblue", edgecolor="black")

        # Overlay statistics
        ax.axvline(
            s["mean"], color="red", linestyle="-", linewidth=2, label=f'Mean: {s["mean"]:.3f}'
        )
        ax.axvline(s["ci_95"][0], color="red", linestyle="--", linewidth=1, alpha=0.6)
        ax.axvline(s["ci_95"][1], color="red", linestyle="--", linewidth=1, alpha=0.6)

        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel("Frequency", fontsize=10)
        ax.set_title(f'{label}\n{s["mean"]:.3f} ± {s["std"]:.3f}', fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nDistribution plot saved to: {output_path}")
    plt.close()


def test_significance(stats_baseline, stats_enhanced, metric_key):
    """Test if difference between baseline and enhanced is statistically significant."""
    # This is a placeholder - would need access to both ensembles for proper test
    # For now, check if confidence intervals overlap

    if metric_key not in stats_baseline or metric_key not in stats_enhanced:
        return None

    ci_base = stats_baseline[metric_key]["ci_95"]
    ci_enh = stats_enhanced[metric_key]["ci_95"]

    # Check overlap
    overlap = not (ci_base[1] < ci_enh[0] or ci_enh[1] < ci_base[0])

    mean_base = stats_baseline[metric_key]["mean"]
    mean_enh = stats_enhanced[metric_key]["mean"]
    diff = mean_enh - mean_base

    return {
        "baseline_mean": mean_base,
        "enhanced_mean": mean_enh,
        "difference": diff,
        "ci_overlap": overlap,
        "likely_significant": not overlap,
    }


def save_results(ensemble_stats, metrics, output_path):
    """Save ensemble statistics to file."""
    results = {
        "statistics": ensemble_stats,
        "raw_metrics": {k: v.tolist() for k, v in metrics.items()},
        "n_ensemble": len(metrics["corr_p"]),
    }

    torch.save(results, output_path)
    print(f"\nEnsemble statistics saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze ensemble inversion results")
    parser.add_argument(
        "--ensemble-dir", type=str, required=True, help="Directory containing ensemble results"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: same as ensemble-dir)",
    )

    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = args.ensemble_dir

    print("=" * 90)
    print("ENSEMBLE ANALYSIS")
    print("=" * 90)
    print(f"Ensemble directory: {args.ensemble_dir}")
    print(f"Output directory: {args.output_dir}")
    print("=" * 90)

    # Load results
    print("\nLoading ensemble results...")
    results = load_ensemble_results(args.ensemble_dir)

    # Extract metrics
    print("Extracting metrics...")
    metrics = extract_metrics(results)

    # Compute statistics
    print("Computing statistics...")
    ensemble_stats = compute_statistics(metrics)

    # Print summary
    print_statistics_table(ensemble_stats)

    # Create visualizations
    print("\nCreating visualizations...")
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    plot_ensemble_distributions(metrics, ensemble_stats, output_path / "ensemble_distributions.png")

    # Save results
    save_results(ensemble_stats, metrics, output_path / "ensemble_statistics.pt")

    # Summary
    print("\n" + "=" * 90)
    print("ANALYSIS COMPLETE")
    print("=" * 90)
    print(f'\nKey findings from {stats["corr_p"]["n"]} ensemble members:')
    print(f'  P-wave correlation: {stats["corr_p"]["mean"]:.4f} ± {stats["corr_p"]["std"]:.4f}')
    print(
        f'  Variance recovery:  {stats["var_ratio_p"]["mean"]:.1f}% ± {stats["var_ratio_p"]["std"]:.1f}%'
    )

    # Assess robustness
    if stats["corr_p"]["std"] < 0.05:
        print("\n✓ Low variability in correlation → ROBUST finding")
    else:
        print("\n⚠ High variability in correlation → Less confident in conclusions")

    if stats["var_ratio_p"]["std"] < stats["var_ratio_p"]["mean"] * 0.3:
        print("✓ Low variability in variance ratio → ROBUST finding")
    else:
        print("⚠ High variability in variance ratio → Less confident in conclusions")

    print("=" * 90)


if __name__ == "__main__":
    main()
