#!/usr/bin/env python3
"""
Quick preview of ensemble results (works with partial ensembles).

Shows preliminary statistics from completed ensemble members without
generating full visualizations. Useful for monitoring progress.

Usage:
    python scripts/preview_ensemble.py --ensemble-dir artifacts/ensemble_baseline
"""

import argparse
from pathlib import Path

import numpy as np
import torch


def load_available_results(ensemble_dir):
    """Load all available results files."""
    ensemble_path = Path(ensemble_dir)

    if not ensemble_path.exists():
        raise FileNotFoundError(f"Ensemble directory not found: {ensemble_dir}")

    result_files = sorted(ensemble_path.glob("results_seed*.pt"))

    if len(result_files) == 0:
        raise FileNotFoundError(f"No results files found in {ensemble_dir}")

    print(f"Found {len(result_files)} completed ensemble members")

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

        metrics["var_ratio_p"].append((pred_std_p / true_std_p) * 100 if true_std_p > 0 else 0)
        metrics["var_ratio_s"].append((pred_std_s / true_std_s) * 100 if true_std_s > 0 else 0)

    # Convert to arrays
    for key in metrics:
        metrics[key] = np.array(metrics[key])

    return metrics


def compute_quick_stats(metrics):
    """Compute quick statistics."""
    stats = {}

    for key, values in metrics.items():
        valid_values = values[~np.isnan(values)]

        if len(valid_values) == 0:
            continue

        stats[key] = {
            "mean": np.mean(valid_values),
            "std": np.std(valid_values, ddof=1) if len(valid_values) > 1 else 0.0,
            "min": np.min(valid_values),
            "max": np.max(valid_values),
            "n": len(valid_values),
        }

    return stats


def print_preview_table(stats, n_total):
    """Print quick preview table."""
    print("\n" + "=" * 80)
    print(f"ENSEMBLE PREVIEW (N={n_total} completed)")
    print("=" * 80)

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
        if key not in stats:
            continue

        s = stats[key]
        print(
            f'{label:<30}: {s["mean"]:>8.4f} ± {s["std"]:>6.4f}   '
            f'[{s["min"]:>7.4f}, {s["max"]:>7.4f}]'
        )

    print("=" * 80)
    print(f"\nNote: Preliminary statistics from {n_total} members")
    print("      Full analysis will be available after all members complete.")
    print("=" * 80)


def assess_variability(stats):
    """Quick assessment of result variability."""
    print("\n" + "-" * 80)
    print("VARIABILITY ASSESSMENT")
    print("-" * 80)

    # Check P-wave correlation variability
    if "corr_p" in stats:
        s = stats["corr_p"]
        if s["std"] < 0.05:
            print("✓ P-wave correlation: LOW variability → Robust finding")
        elif s["std"] < 0.1:
            print("~ P-wave correlation: MODERATE variability → Moderately robust")
        else:
            print("⚠ P-wave correlation: HIGH variability → Less confident")

    # Check variance ratio variability
    if "var_ratio_p" in stats:
        s = stats["var_ratio_p"]
        rel_std = s["std"] / s["mean"] if s["mean"] > 0 else float("inf")
        if rel_std < 0.3:
            print("✓ Variance ratio: LOW relative variability → Robust finding")
        elif rel_std < 0.5:
            print("~ Variance ratio: MODERATE relative variability → Moderately robust")
        else:
            print("⚠ Variance ratio: HIGH relative variability → Less confident")

    print("-" * 80)


def main():
    parser = argparse.ArgumentParser(description="Quick preview of partial ensemble results")
    parser.add_argument(
        "--ensemble-dir", type=str, required=True, help="Directory containing ensemble results"
    )

    args = parser.parse_args()

    print("=" * 80)
    print("ENSEMBLE PREVIEW")
    print("=" * 80)
    print(f"Ensemble directory: {args.ensemble_dir}")
    print("=" * 80)

    # Load results
    print("\nLoading available results...")
    results = load_available_results(args.ensemble_dir)
    n_completed = len(results)

    if n_completed == 0:
        print("No completed results found.")
        return

    # Extract metrics
    print("Extracting metrics...")
    metrics = extract_metrics(results)

    # Compute statistics
    print("Computing statistics...")
    stats = compute_quick_stats(metrics)

    # Print preview
    print_preview_table(stats, n_completed)

    # Assess variability
    if n_completed >= 3:
        assess_variability(stats)
    else:
        print(f"\nNote: Need ≥3 members for variability assessment (current: {n_completed})")

    # Recommendations
    print("\n" + "-" * 80)
    print("RECOMMENDATIONS")
    print("-" * 80)

    if n_completed < 10:
        print(f"Current N={n_completed} is too small for publication.")
        print("Recommendation: Continue to at least N=30-50")
    elif n_completed < 30:
        print(f"Current N={n_completed} is reasonable for preliminary assessment.")
        print("Recommendation: Continue to N=50 for publication quality")
    else:
        print(f"Current N={n_completed} is sufficient for publication.")
        print("Recommendation: Run full analysis with analyze_ensemble.py")

    # Check if any metric shows concerning variability
    if "corr_p" in stats and stats["corr_p"]["std"] > 0.1:
        print("\n⚠ Warning: High variability in correlation suggests:")
        print("  - Results may be sensitive to initialization")
        print("  - Consider larger ensemble (N>50) or different approach")

    print("-" * 80)


if __name__ == "__main__":
    main()
