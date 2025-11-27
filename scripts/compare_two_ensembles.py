#!/usr/bin/env python3
"""
Compare two ensembles statistically (e.g., baseline vs enhanced).

Performs statistical significance tests and effect size calculations
to determine if differences between methods are meaningful.

Usage:
    python scripts/compare_two_ensembles.py \
        --ensemble1 artifacts/ensemble_baseline \
        --ensemble2 artifacts/ensemble_enhanced \
        --label1 "Baseline" \
        --label2 "Enhanced"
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

    result_files = sorted(ensemble_path.glob("results_seed*.pt"))

    if len(result_files) == 0:
        raise FileNotFoundError(f"No results files found in {ensemble_dir}")

    results = []
    for result_file in result_files:
        try:
            data = torch.load(result_file, map_location="cpu", weights_only=False)
            results.append(data)
        except Exception as e:
            print(f"Warning: Failed to load {result_file}: {e}")

    return results


def extract_metric_values(results, metric_key):
    """Extract specific metric from all results."""
    values = []

    for result in results:
        m = result["metrics"]

        if metric_key in ["corr_p", "corr_s", "rmse_p", "rmse_s", "ssim_p", "ssim_s"]:
            value = m.get(metric_key, np.nan)
        elif metric_key in ["var_ratio_p", "var_ratio_s"]:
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


def perform_statistical_tests(values1, values2, label1, label2, metric_name):
    """Perform statistical tests between two ensembles."""
    # Remove NaN values
    values1 = values1[~np.isnan(values1)]
    values2 = values2[~np.isnan(values2)]

    if len(values1) == 0 or len(values2) == 0:
        print(f"  ⚠ Insufficient data for {metric_name}")
        return None

    # Basic statistics
    mean1 = np.mean(values1)
    std1 = np.std(values1, ddof=1)
    mean2 = np.mean(values2)
    std2 = np.std(values2, ddof=1)

    # Two-sample t-test
    t_stat, p_value = stats.ttest_ind(values1, values2)

    # Effect size (Cohen's d)
    pooled_std = np.sqrt((std1**2 + std2**2) / 2)
    cohen_d = (mean2 - mean1) / pooled_std if pooled_std > 0 else 0.0

    # Confidence interval overlap
    ci1 = np.percentile(values1, [2.5, 97.5])
    ci2 = np.percentile(values2, [2.5, 97.5])
    ci_overlap = not (ci1[1] < ci2[0] or ci2[1] < ci1[0])

    return {
        "metric": metric_name,
        "mean1": mean1,
        "std1": std1,
        "mean2": mean2,
        "std2": std2,
        "diff": mean2 - mean1,
        "rel_diff": (mean2 - mean1) / abs(mean1) if abs(mean1) > 1e-10 else float("inf"),
        "t_stat": t_stat,
        "p_value": p_value,
        "cohen_d": cohen_d,
        "ci1": ci1,
        "ci2": ci2,
        "ci_overlap": ci_overlap,
        "n1": len(values1),
        "n2": len(values2),
    }


def interpret_effect_size(cohen_d):
    """Interpret Cohen's d effect size."""
    abs_d = abs(cohen_d)
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"


def print_comparison_table(comparisons, label1, label2):
    """Print formatted comparison table."""
    print("\n" + "=" * 100)
    print(f"ENSEMBLE COMPARISON: {label1} vs {label2}")
    print("=" * 100)
    print(
        f'{"Metric":<25} | {label1:>15} | {label2:>15} | {"Δ":>10} | {"p-value":>8} | {"d":>6} | {"Sig":>5}'
    )
    print("-" * 100)

    for comp in comparisons:
        if comp is None:
            continue

        # Determine significance symbol
        if comp["p_value"] < 0.001:
            sig = "***"
        elif comp["p_value"] < 0.01:
            sig = "**"
        elif comp["p_value"] < 0.05:
            sig = "*"
        else:
            sig = "ns"

        print(
            f'{comp["metric"]:<25} | '
            f'{comp["mean1"]:>7.4f}±{comp["std1"]:>5.4f} | '
            f'{comp["mean2"]:>7.4f}±{comp["std2"]:>5.4f} | '
            f'{comp["diff"]:>+10.4f} | '
            f'{comp["p_value"]:>8.4f} | '
            f'{comp["cohen_d"]:>+6.2f} | '
            f"{sig:>5}"
        )

    print("=" * 100)
    print("Significance: *** p<0.001, ** p<0.01, * p<0.05, ns = not significant")
    print("Effect size d: |d|<0.2 negligible, 0.2-0.5 small, 0.5-0.8 medium, >0.8 large")
    print("=" * 100)


def print_interpretation(comparisons, label1, label2):
    """Print interpretation of results."""
    print("\n" + "=" * 100)
    print("INTERPRETATION")
    print("=" * 100)

    for comp in comparisons:
        if comp is None:
            continue

        print(f'\n{comp["metric"]}:')
        print(f'  {label1}: {comp["mean1"]:.4f} ± {comp["std1"]:.4f}')
        print(f'  {label2}: {comp["mean2"]:.4f} ± {comp["std2"]:.4f}')
        print(f'  Difference: {comp["diff"]:+.4f} ({comp["rel_diff"]:+.1%} relative)')

        # Statistical significance
        if comp["p_value"] < 0.05:
            print(f'  ✓ SIGNIFICANT difference (p={comp["p_value"]:.4f})')
        else:
            print(f'  ✗ NOT significant (p={comp["p_value"]:.4f})')

        # Effect size
        effect = interpret_effect_size(comp["cohen_d"])
        print(f'  Effect size: {effect} (d={comp["cohen_d"]:+.2f})')

        # CI overlap
        if comp["ci_overlap"]:
            print("  95% CIs overlap → difference may not be robust")
        else:
            print("  95% CIs do not overlap → robust difference")

    print("=" * 100)


def plot_comparison(ensemble1_dir, ensemble2_dir, label1, label2, output_path):
    """Create comparison visualization."""
    results1 = load_ensemble_results(ensemble1_dir)
    results2 = load_ensemble_results(ensemble2_dir)

    metrics = [
        ("corr_p", "P-wave Correlation"),
        ("var_ratio_p", "Variance Ratio (%)"),
        ("rmse_p", "RMSE (km/s)"),
        ("ssim_p", "SSIM"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    for idx, (metric_key, metric_label) in enumerate(metrics):
        ax = axes[idx]

        values1 = extract_metric_values(results1, metric_key)
        values2 = extract_metric_values(results2, metric_key)

        # Remove NaN
        values1 = values1[~np.isnan(values1)]
        values2 = values2[~np.isnan(values2)]

        if len(values1) == 0 or len(values2) == 0:
            continue

        # Box plots
        bp = ax.boxplot([values1, values2], labels=[label1, label2], patch_artist=True)

        # Color boxes
        bp["boxes"][0].set_facecolor("lightblue")
        bp["boxes"][1].set_facecolor("lightcoral")

        # Add means
        ax.plot([1, 2], [np.mean(values1), np.mean(values2)], "kD", markersize=8, label="Mean")

        ax.set_ylabel(metric_label, fontsize=10)
        ax.set_title(metric_label, fontsize=10)
        ax.grid(alpha=0.3, axis="y")

        # Show p-value
        t_stat, p_value = stats.ttest_ind(values1, values2)
        sig_text = (
            "***"
            if p_value < 0.001
            else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
        )
        ax.text(
            0.5,
            0.95,
            f"p={p_value:.4f} ({sig_text})",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nComparison plot saved to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Compare two ensembles statistically")
    parser.add_argument("--ensemble1", type=str, required=True, help="First ensemble directory")
    parser.add_argument("--ensemble2", type=str, required=True, help="Second ensemble directory")
    parser.add_argument("--label1", type=str, default="Ensemble 1", help="Label for first ensemble")
    parser.add_argument(
        "--label2", type=str, default="Ensemble 2", help="Label for second ensemble"
    )
    parser.add_argument("--output-path", type=str, default=None, help="Output plot path")

    args = parser.parse_args()

    if args.output_path is None:
        args.output_path = "ensemble_comparison.png"

    print("=" * 100)
    print("ENSEMBLE COMPARISON ANALYSIS")
    print("=" * 100)
    print(f"{args.label1}: {args.ensemble1}")
    print(f"{args.label2}: {args.ensemble2}")
    print("=" * 100)

    # Load ensembles
    print(f"\nLoading {args.label1}...")
    results1 = load_ensemble_results(args.ensemble1)
    print(f"Loaded {len(results1)} members")

    print(f"\nLoading {args.label2}...")
    results2 = load_ensemble_results(args.ensemble2)
    print(f"Loaded {len(results2)} members")

    # Compare key metrics
    metrics = [
        ("corr_p", "P-wave Correlation"),
        ("corr_s", "S-wave Correlation"),
        ("var_ratio_p", "P-wave Variance Ratio (%)"),
        ("var_ratio_s", "S-wave Variance Ratio (%)"),
        ("rmse_p", "P-wave RMSE"),
        ("ssim_p", "P-wave SSIM"),
    ]

    comparisons = []
    for metric_key, metric_label in metrics:
        values1 = extract_metric_values(results1, metric_key)
        values2 = extract_metric_values(results2, metric_key)

        comp = perform_statistical_tests(values1, values2, args.label1, args.label2, metric_label)
        comparisons.append(comp)

    # Print results
    print_comparison_table(comparisons, args.label1, args.label2)
    print_interpretation(comparisons, args.label1, args.label2)

    # Create plot
    print("\nCreating comparison plot...")
    plot_comparison(args.ensemble1, args.ensemble2, args.label1, args.label2, args.output_path)

    print("\n" + "=" * 100)
    print("COMPARISON COMPLETE")
    print("=" * 100)


if __name__ == "__main__":
    main()
