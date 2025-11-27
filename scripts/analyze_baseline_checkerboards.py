#!/usr/bin/env python
"""Analyze baseline checkerboard inversion results.

Extracts final metrics from all three block size tests to document
the fundamental limitation before testing P0 enhancement.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch


def analyze_single_result(result_path: Path, block_size: str):
    """Analyze results from one checkerboard test."""

    if not result_path.exists():
        print(f"❌ {block_size}: Results file not found")
        return None

    try:
        results = torch.load(result_path, weights_only=False)
        metrics = results.get("metrics", {})

        print(f"\n{'='*60}")
        print(f"BASELINE RESULTS: {block_size} Blocks")
        print(f"{'='*60}")
        print(f"Correlation (P-wave):     {metrics.get('correlation_P', 0):.4f}")
        print(f"Correlation (S-wave):     {metrics.get('correlation_S', 0):.4f}")
        print(f"RMSE (P-wave):            {metrics.get('rmse_P', 0):.4f} km/s")
        print(f"RMSE (S-wave):            {metrics.get('rmse_S', 0):.4f} km/s")
        print(f"SSIM (P-wave):            {metrics.get('ssim_P', 0):.4f}")
        print(f"SSIM (S-wave):            {metrics.get('ssim_S', 0):.4f}")
        print(f"Recovery % (P-wave):      {metrics.get('recovery_P', 0):.1f}%")
        print(f"Recovery % (S-wave):      {metrics.get('recovery_S', 0):.1f}%")

        # Compute velocity field statistics
        c_P_inv = results["inverted_c_P"]
        c_S_inv = results["inverted_c_S"]
        c_P_true = results["ground_truth_c_P"]
        c_S_true = results["ground_truth_c_S"]

        print("\nInverted Velocity Statistics:")
        print(f"  c_P: {c_P_inv.mean():.3f} ± {c_P_inv.std():.3f} km/s")
        print(f"  c_S: {c_S_inv.mean():.3f} ± {c_S_inv.std():.3f} km/s")

        print("\nGround Truth Statistics:")
        print(f"  c_P: {c_P_true.mean():.3f} ± {c_P_true.std():.3f} km/s")
        print(f"  c_S: {c_S_true.mean():.3f} ± {c_S_true.std():.3f} km/s")

        # Key diagnostic: standard deviation suppression
        suppression_P = c_P_true.std() / max(c_P_inv.std(), 1e-6)
        suppression_S = c_S_true.std() / max(c_S_inv.std(), 1e-6)

        print("\nHeterogeneity Suppression:")
        print(
            f"  σ(c_P): {c_P_true.std():.3f} → {c_P_inv.std():.3f} km/s ({suppression_P:.1f}× suppressed)"
        )
        print(
            f"  σ(c_S): {c_S_true.std():.3f} → {c_S_inv.std():.3f} km/s ({suppression_S:.1f}× suppressed)"
        )

        # Interpretation
        corr_P = metrics.get("correlation_P", 0)
        if corr_P < 0.3:
            print(f"\n⚠️  INTERPRETATION: Method CANNOT resolve {block_size} blocks")
            print(f"    → Converges to effective medium (correlation {corr_P:.3f})")
        elif corr_P < 0.7:
            print(f"\n⚡ INTERPRETATION: Partial resolution of {block_size} blocks")
            print(f"    → Some pattern recovery (correlation {corr_P:.3f})")
        else:
            print(f"\n✓  INTERPRETATION: Good resolution of {block_size} blocks")
            print(f"    → Strong pattern recovery (correlation {corr_P:.3f})")

        return {
            "block_size": block_size,
            "correlation_P": metrics.get("correlation_P", 0),
            "correlation_S": metrics.get("correlation_S", 0),
            "std_true_P": c_P_true.std(),
            "std_inv_P": c_P_inv.std(),
            "suppression_P": suppression_P,
        }

    except Exception as e:
        print(f"❌ {block_size}: Error loading results: {e}")
        return None


def main():
    """Analyze all baseline checkerboard results."""

    artifacts = ROOT / "artifacts"

    print("=" * 70)
    print("BASELINE CHECKERBOARD INVERSION ANALYSIS")
    print("=" * 70)
    print("Method: MLP + TV regularization + decoupled elastic waves")
    print("Configuration: λ_data=1000, λ_TV=1.0, 5000 epochs")
    print("=" * 70)

    tests = [
        ("10km", artifacts / "checkerboard_10km_results.pt"),
        ("25km", artifacts / "checkerboard_25km_results.pt"),
        ("40km", artifacts / "checkerboard_40km_results.pt"),
    ]

    all_results = []
    for block_size, result_path in tests:
        result = analyze_single_result(result_path, block_size)
        if result:
            all_results.append(result)

    # Summary
    if len(all_results) >= 2:
        print(f"\n{'='*70}")
        print("SUMMARY: Resolution vs Block Size")
        print(f"{'='*70}")
        print(f"{'Block Size':<15} {'Correlation':<15} {'σ Suppression':<20}")
        print("-" * 70)
        for r in all_results:
            print(f"{r['block_size']:<15} {r['correlation_P']:<15.3f} {r['suppression_P']:<20.1f}×")

        print(f"\n{'='*70}")
        print("CONCLUSION")
        print(f"{'='*70}")

        max_corr = max(r["correlation_P"] for r in all_results)
        if max_corr < 0.3:
            print("❌ BASELINE METHOD FUNDAMENTALLY LIMITED")
            print("   → All block sizes show near-zero correlation")
            print("   → Method converges to effective medium solution")
            print("   → This validates the paper's Mindanao result (σ=0.03 km/s)")
            print("\n✅ Ready to test P0 enhancement (travel-time constraints)")
        else:
            print(f"✓ Some resolution achieved (max correlation: {max_corr:.3f})")
            print("  → Investigate which configurations work")


if __name__ == "__main__":
    main()
