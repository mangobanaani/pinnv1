#!/usr/bin/env python3
"""
Compare baseline (surface displacement only) vs enhanced (+ travel-time constraints)
checkerboard inversion results.

This script loads results from both methods and generates comparative metrics
and visualizations to quantify the improvement from travel-time constraints.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch


def load_results(filepath, method_name):
    """Load results file and extract metrics."""
    try:
        data = torch.load(filepath, map_location="cpu", weights_only=False)

        if "metrics" in data:
            # Standard results format
            metrics = data["metrics"]
            c_P_true = np.array(metrics["c_P_true"])
            c_P_inv = np.array(metrics["c_P_inv"])
            c_S_true = np.array(metrics["c_S_true"])
            c_S_inv = np.array(metrics["c_S_inv"])
        else:
            # Checkpoint format - need to extract differently
            print(f"Warning: {method_name} uses checkpoint format, not results format")
            return None

        results = {
            "method": method_name,
            "c_P_true": c_P_true,
            "c_P_inv": c_P_inv,
            "c_S_true": c_S_true,
            "c_S_inv": c_S_inv,
            "corr_p": metrics.get("corr_p", np.nan),
            "corr_s": metrics.get("corr_s", np.nan),
            "rmse_p": metrics.get("rmse_p", np.nan),
            "rmse_s": metrics.get("rmse_s", np.nan),
            "ssim_p": metrics.get("ssim_p", np.nan),
            "ssim_s": metrics.get("ssim_s", np.nan),
            "metadata": data.get("metadata", {}),
            "hyperparameters": data.get("hyperparameters", {}),
        }

        # Compute variance statistics
        results["true_p_std"] = c_P_true.std()
        results["inv_p_std"] = c_P_inv.std()
        results["true_s_std"] = c_S_true.std()
        results["inv_s_std"] = c_S_inv.std()
        results["var_ratio_p"] = (results["inv_p_std"] / results["true_p_std"]) * 100
        results["var_ratio_s"] = (results["inv_s_std"] / results["true_s_std"]) * 100

        return results

    except Exception as e:
        print(f"Error loading {method_name} from {filepath}: {e}")
        return None


def print_comparison(baseline, enhanced):
    """Print side-by-side comparison of metrics."""
    print("=" * 90)
    print("BASELINE vs ENHANCED METHOD COMPARISON")
    print("=" * 90)
    print(f'Baseline: {baseline["method"]}')
    print(f'Enhanced: {enhanced["method"]}')
    print("=" * 90)

    print("\nP-WAVE VELOCITY COMPARISON:")
    print("-" * 90)
    print(f'{"Metric":<25} {"Baseline":>15} {"Enhanced":>15} {"Improvement":>20}')
    print("-" * 90)

    metrics_p = [
        ("Correlation", "corr_p", "higher is better"),
        ("RMSE (km/s)", "rmse_p", "lower is better"),
        ("SSIM", "ssim_p", "higher is better"),
        ("Std dev (km/s)", "inv_p_std", "closer to truth"),
        ("Variance ratio (%)", "var_ratio_p", "higher is better"),
    ]

    for label, key, direction in metrics_p:
        base_val = baseline[key]
        enh_val = enhanced[key]

        if "lower" in direction:
            improvement = ((base_val - enh_val) / base_val) * 100
            imp_str = f"{improvement:+.1f}% (better)" if improvement > 0 else f"{improvement:+.1f}%"
        elif "higher" in direction:
            if base_val != 0:
                improvement = ((enh_val - base_val) / abs(base_val)) * 100
            else:
                improvement = float("inf") if enh_val > 0 else 0
            imp_str = f"{improvement:+.1f}% (better)" if improvement > 0 else f"{improvement:+.1f}%"
        else:  # closer to truth
            true_std = baseline["true_p_std"]
            base_err = abs(base_val - true_std)
            enh_err = abs(enh_val - true_std)
            improvement = ((base_err - enh_err) / base_err) * 100
            imp_str = f"{improvement:+.1f}% closer"

        print(f"{label:<25} {base_val:>15.4f} {enh_val:>15.4f} {imp_str:>20}")

    print("\nS-WAVE VELOCITY COMPARISON:")
    print("-" * 90)
    print(f'{"Metric":<25} {"Baseline":>15} {"Enhanced":>15} {"Improvement":>20}')
    print("-" * 90)

    metrics_s = [
        ("Correlation", "corr_s", "higher is better"),
        ("RMSE (km/s)", "rmse_s", "lower is better"),
        ("SSIM", "ssim_s", "higher is better"),
        ("Std dev (km/s)", "inv_s_std", "closer to truth"),
        ("Variance ratio (%)", "var_ratio_s", "higher is better"),
    ]

    for label, key, direction in metrics_s:
        base_val = baseline[key]
        enh_val = enhanced[key]

        if "lower" in direction:
            improvement = ((base_val - enh_val) / base_val) * 100
            imp_str = f"{improvement:+.1f}% (better)" if improvement > 0 else f"{improvement:+.1f}%"
        elif "higher" in direction:
            if base_val != 0:
                improvement = ((enh_val - base_val) / abs(base_val)) * 100
            else:
                improvement = float("inf") if enh_val > 0 else 0
            imp_str = f"{improvement:+.1f}% (better)" if improvement > 0 else f"{improvement:+.1f}%"
        else:  # closer to truth
            true_std = baseline["true_s_std"]
            base_err = abs(base_val - true_std)
            enh_err = abs(enh_val - true_std)
            improvement = ((base_err - enh_err) / base_err) * 100
            imp_str = f"{improvement:+.1f}% closer"

        print(f"{label:<25} {base_val:>15.4f} {enh_val:>15.4f} {imp_str:>20}")

    print("=" * 90)

    # Key assessment
    print("\nKEY ASSESSMENT:")

    # Check if correlation improved significantly
    if enhanced["corr_p"] > baseline["corr_p"] + 0.1:
        print(
            f'✓ P-wave correlation improved from {baseline["corr_p"]:.3f} to {enhanced["corr_p"]:.3f}'
        )
    else:
        print(
            f'✗ P-wave correlation shows minimal change ({baseline["corr_p"]:.3f} → {enhanced["corr_p"]:.3f})'
        )

    # Check if variance recovery improved
    if enhanced["var_ratio_p"] > baseline["var_ratio_p"] * 2:
        print(
            f'✓ P-wave variance recovery doubled: {baseline["var_ratio_p"]:.1f}% → {enhanced["var_ratio_p"]:.1f}%'
        )
    elif enhanced["var_ratio_p"] > baseline["var_ratio_p"] * 1.5:
        print(
            f'~ P-wave variance recovery improved 50%: {baseline["var_ratio_p"]:.1f}% → {enhanced["var_ratio_p"]:.1f}%'
        )
    else:
        print(
            f'✗ P-wave variance recovery shows minimal change ({baseline["var_ratio_p"]:.1f}% → {enhanced["var_ratio_p"]:.1f}%)'
        )

    # Overall conclusion
    print("\nOVERALL:")
    if enhanced["corr_p"] > 0.5 and enhanced["var_ratio_p"] > 30:
        print("SUCCESS: Travel-time constraints significantly improve heterogeneity resolution!")
        print("Recommendation: Proceed to Phase 2 with multi-modal integration.")
    elif enhanced["corr_p"] > 0.3 or enhanced["var_ratio_p"] > 15:
        print("PARTIAL SUCCESS: Some improvement observed.")
        print("Recommendation: Try stronger travel-time weight (λ_tt) or explore other data types.")
    else:
        print("LIMITED SUCCESS: Travel-time constraints alone insufficient.")
        print("Recommendation: Multi-modal integration (boreholes, dispersion) likely required.")

    print("=" * 90)


def plot_comparison(baseline, enhanced, output_path):
    """Create comparison visualization."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))

    # Ground truth
    im0 = axes[0, 0].imshow(baseline["c_P_true"], cmap="seismic", vmin=3.2, vmax=4.8)
    axes[0, 0].set_title("Ground Truth (P-wave)", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Baseline\n(Surface only)", fontsize=10, fontweight="bold")
    plt.colorbar(im0, ax=axes[0, 0], label="Velocity (km/s)")

    # Baseline inversion
    im1 = axes[0, 1].imshow(baseline["c_P_inv"], cmap="seismic", vmin=3.2, vmax=4.8)
    axes[0, 1].set_title(f'Baseline Inversion\nCorr={baseline["corr_p"]:.3f}', fontsize=12)
    plt.colorbar(im1, ax=axes[0, 1], label="Velocity (km/s)")

    # Baseline residual
    residual_base = baseline["c_P_inv"] - baseline["c_P_true"]
    im2 = axes[0, 2].imshow(residual_base, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0, 2].set_title(f'Residual\nRMSE={baseline["rmse_p"]:.3f}', fontsize=12)
    plt.colorbar(im2, ax=axes[0, 2], label="Error (km/s)")

    # Ground truth (repeat for alignment)
    im3 = axes[1, 0].imshow(enhanced["c_P_true"], cmap="seismic", vmin=3.2, vmax=4.8)
    axes[1, 0].set_title("Ground Truth (P-wave)", fontsize=12, fontweight="bold")
    axes[1, 0].set_ylabel("Enhanced\n(+ Travel times)", fontsize=10, fontweight="bold")
    plt.colorbar(im3, ax=axes[1, 0], label="Velocity (km/s)")

    # Enhanced inversion
    im4 = axes[1, 1].imshow(enhanced["c_P_inv"], cmap="seismic", vmin=3.2, vmax=4.8)
    axes[1, 1].set_title(f'Enhanced Inversion\nCorr={enhanced["corr_p"]:.3f}', fontsize=12)
    plt.colorbar(im4, ax=axes[1, 1], label="Velocity (km/s)")

    # Enhanced residual
    residual_enh = enhanced["c_P_inv"] - enhanced["c_P_true"]
    im5 = axes[1, 2].imshow(residual_enh, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1, 2].set_title(f'Residual\nRMSE={enhanced["rmse_p"]:.3f}', fontsize=12)
    plt.colorbar(im5, ax=axes[1, 2], label="Error (km/s)")

    # Comparison: Histogram of velocities
    axes[2, 0].hist(
        baseline["c_P_true"].flatten(), bins=30, alpha=0.5, label="Ground truth", color="black"
    )
    axes[2, 0].hist(
        baseline["c_P_inv"].flatten(), bins=30, alpha=0.5, label="Baseline inv", color="blue"
    )
    axes[2, 0].hist(
        enhanced["c_P_inv"].flatten(), bins=30, alpha=0.5, label="Enhanced inv", color="red"
    )
    axes[2, 0].set_xlabel("P-wave velocity (km/s)")
    axes[2, 0].set_ylabel("Frequency")
    axes[2, 0].legend()
    axes[2, 0].set_title("Velocity Distributions", fontsize=12, fontweight="bold")
    axes[2, 0].grid(alpha=0.3)

    # Comparison: Metrics bar chart
    metrics_labels = ["Correlation", "SSIM", "Var ratio %"]
    baseline_vals = [baseline["corr_p"], baseline["ssim_p"], baseline["var_ratio_p"] / 100]
    enhanced_vals = [enhanced["corr_p"], enhanced["ssim_p"], enhanced["var_ratio_p"] / 100]

    x = np.arange(len(metrics_labels))
    width = 0.35
    axes[2, 1].bar(x - width / 2, baseline_vals, width, label="Baseline", color="blue", alpha=0.7)
    axes[2, 1].bar(x + width / 2, enhanced_vals, width, label="Enhanced", color="red", alpha=0.7)
    axes[2, 1].set_xlabel("Metric")
    axes[2, 1].set_ylabel("Value")
    axes[2, 1].set_title("Performance Metrics", fontsize=12, fontweight="bold")
    axes[2, 1].set_xticks(x)
    axes[2, 1].set_xticklabels(metrics_labels, rotation=15, ha="right")
    axes[2, 1].legend()
    axes[2, 1].grid(alpha=0.3, axis="y")

    # Comparison: Scatter plot
    axes[2, 2].scatter(
        baseline["c_P_true"].flatten(),
        baseline["c_P_inv"].flatten(),
        alpha=0.3,
        s=1,
        label=f'Baseline (r={baseline["corr_p"]:.3f})',
        color="blue",
    )
    axes[2, 2].scatter(
        enhanced["c_P_true"].flatten(),
        enhanced["c_P_inv"].flatten(),
        alpha=0.3,
        s=1,
        label=f'Enhanced (r={enhanced["corr_p"]:.3f})',
        color="red",
    )
    axes[2, 2].plot([3.2, 4.8], [3.2, 4.8], "k--", alpha=0.5, label="Perfect recovery")
    axes[2, 2].set_xlabel("True P-wave velocity (km/s)")
    axes[2, 2].set_ylabel("Inverted P-wave velocity (km/s)")
    axes[2, 2].set_title("True vs Inverted", fontsize=12, fontweight="bold")
    axes[2, 2].legend()
    axes[2, 2].grid(alpha=0.3)
    axes[2, 2].set_aspect("equal")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nVisualization saved to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Compare baseline vs enhanced inversion results")
    parser.add_argument(
        "--baseline",
        type=str,
        default="artifacts/checkerboard_results.pt",
        help="Path to baseline results file",
    )
    parser.add_argument(
        "--enhanced",
        type=str,
        default="artifacts/pinn_enhanced_tt_25km.pt",
        help="Path to enhanced results file (with travel-time constraints)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/baseline_vs_enhanced_comparison.png",
        help="Output path for comparison figure",
    )

    args = parser.parse_args()

    # Load results
    print("Loading results...")
    baseline = load_results(args.baseline, "Baseline (surface displacement only)")
    enhanced = load_results(args.enhanced, "Enhanced (+ travel-time constraints)")

    if baseline is None or enhanced is None:
        print("Error: Could not load one or both result files")
        return

    # Print comparison
    print_comparison(baseline, enhanced)

    # Generate visualization
    print("\nGenerating comparison visualization...")
    plot_comparison(baseline, enhanced, args.output)

    print("\nComparison complete!")


if __name__ == "__main__":
    main()
