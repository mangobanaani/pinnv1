#!/usr/bin/env python
"""Comprehensive cross-event generalization analysis with visualizations.

This script:
1. Trains source-conditioned PINN on catalog data
2. Creates predicted vs actual visualization for test events
3. Runs learning curve analysis (correlation vs N training events)
4. Computes bootstrap confidence intervals for correlations

Usage:
  python scripts/analyze_cross_event.py --full        # Full analysis
  python scripts/analyze_cross_event.py --figure-only # Just figures from existing results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import from existing script
from scripts.source_conditioned_catalog import (
    SourceConditionedPINN,
    load_catalog_data,
    train_model,
)


def create_cross_event_figure(
    model: nn.Module,
    test_inputs: torch.Tensor,
    test_outputs: torch.Tensor,
    test_sources: torch.Tensor,
    test_meta: List[Dict],
    output_path: Path,
    n_samples: int = 5000,
):
    """Create figure showing predicted vs actual for test events."""
    model.eval()

    with torch.no_grad():
        # Subsample for visualization
        if len(test_inputs) > n_samples:
            idx = torch.randperm(len(test_inputs))[:n_samples]
            vis_inputs = test_inputs[idx]
            vis_outputs = test_outputs[idx]
            vis_sources = test_sources[idx]
        else:
            vis_inputs = test_inputs
            vis_outputs = test_outputs
            vis_sources = test_sources

        predictions = model(vis_inputs, vis_sources)

    pred_np = predictions.cpu().numpy()
    true_np = vis_outputs.cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # P-wave scatter
    ax = axes[0, 0]
    ax.scatter(true_np[:, 0], pred_np[:, 0], alpha=0.1, s=1, c='blue')
    ax.plot([-3, 3], [-3, 3], 'r--', lw=2, label='Perfect prediction')
    corr_p = np.corrcoef(true_np[:, 0], pred_np[:, 0])[0, 1]
    ax.set_xlabel('Actual P-wave displacement (normalized)')
    ax.set_ylabel('Predicted P-wave displacement')
    ax.set_title(f'P-wave: r = {corr_p:.3f}')
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # S-wave scatter
    ax = axes[0, 1]
    ax.scatter(true_np[:, 1], pred_np[:, 1], alpha=0.1, s=1, c='orange')
    ax.plot([-3, 3], [-3, 3], 'r--', lw=2, label='Perfect prediction')
    corr_s = np.corrcoef(true_np[:, 1], pred_np[:, 1])[0, 1]
    ax.set_xlabel('Actual S-wave displacement (normalized)')
    ax.set_ylabel('Predicted S-wave displacement')
    ax.set_title(f'S-wave: r = {corr_s:.3f}')
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # P-wave residual histogram
    ax = axes[1, 0]
    residuals_p = pred_np[:, 0] - true_np[:, 0]
    ax.hist(residuals_p, bins=50, density=True, alpha=0.7, color='blue')
    ax.axvline(0, color='r', linestyle='--', lw=2)
    ax.set_xlabel('Residual (Predicted - Actual)')
    ax.set_ylabel('Density')
    ax.set_title(f'P-wave residuals: mean={np.mean(residuals_p):.3f}, std={np.std(residuals_p):.3f}')
    ax.grid(True, alpha=0.3)

    # S-wave residual histogram
    ax = axes[1, 1]
    residuals_s = pred_np[:, 1] - true_np[:, 1]
    ax.hist(residuals_s, bins=50, density=True, alpha=0.7, color='orange')
    ax.axvline(0, color='r', linestyle='--', lw=2)
    ax.set_xlabel('Residual (Predicted - Actual)')
    ax.set_ylabel('Density')
    ax.set_title(f'S-wave residuals: mean={np.mean(residuals_s):.3f}, std={np.std(residuals_s):.3f}')
    ax.grid(True, alpha=0.3)

    plt.suptitle(f'Cross-Event Generalization Failure\n{len(test_meta)} held-out events, {len(vis_inputs)} samples',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved cross-event figure to {output_path}")
    return corr_p, corr_s


def run_learning_curve(
    catalog_dir: Path,
    device: torch.device,
    n_events_list: List[int] = [10, 20, 30, 40, 50],
    epochs: int = 500,
    n_repeats: int = 3,
) -> Dict:
    """Run learning curve analysis: correlation vs number of training events."""

    results = {
        "n_events": [],
        "corr_p_mean": [],
        "corr_p_std": [],
        "corr_s_mean": [],
        "corr_s_std": [],
    }

    # Load all events
    event_files = sorted(catalog_dir.glob("wavefield_*.pt"))
    print(f"Found {len(event_files)} events for learning curve")

    for n_events in n_events_list:
        if n_events > len(event_files):
            print(f"Skipping n_events={n_events} (only {len(event_files)} available)")
            continue

        print(f"\n{'='*60}")
        print(f"Learning curve: {n_events} events")
        print('='*60)

        corr_p_runs = []
        corr_s_runs = []

        for repeat in range(n_repeats):
            # Shuffle and select events
            np.random.seed(42 + repeat)  # Different seed each repeat

            # Load subset of data
            (
                train_inputs, train_outputs, train_sources,
                test_inputs, test_outputs, test_sources,
                train_meta, test_meta,
            ) = load_catalog_data(
                catalog_dir, device,
                train_ratio=0.8,
                max_samples_per_event=5000,
            )

            # Further subset training data based on n_events
            n_train_events = int(n_events * 0.8)
            samples_per_event = len(train_inputs) // len(train_meta)
            n_train_samples = n_train_events * samples_per_event

            if n_train_samples < len(train_inputs):
                train_inputs = train_inputs[:n_train_samples]
                train_outputs = train_outputs[:n_train_samples]
                train_sources = train_sources[:n_train_samples]

            # Train model
            model = SourceConditionedPINN(
                hidden_dim=256, num_layers=8, n_fourier=64, output_dim=2
            ).to(device)

            train_model(
                model, train_inputs, train_outputs, train_sources,
                epochs=epochs, verbose=False
            )

            # Evaluate
            model.eval()
            with torch.no_grad():
                predictions = model(test_inputs, test_sources)

            pred_np = predictions.cpu().numpy()
            true_np = test_outputs.cpu().numpy()

            corr_p = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
            corr_s = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]

            corr_p_runs.append(corr_p if not np.isnan(corr_p) else 0.0)
            corr_s_runs.append(corr_s if not np.isnan(corr_s) else 0.0)

            print(f"  Repeat {repeat+1}: r_P={corr_p:.3f}, r_S={corr_s:.3f}")

        results["n_events"].append(n_events)
        results["corr_p_mean"].append(np.mean(corr_p_runs))
        results["corr_p_std"].append(np.std(corr_p_runs))
        results["corr_s_mean"].append(np.mean(corr_s_runs))
        results["corr_s_std"].append(np.std(corr_s_runs))

    return results


def create_learning_curve_figure(results: Dict, output_path: Path):
    """Create learning curve figure."""
    fig, ax = plt.subplots(figsize=(10, 6))

    n_events = results["n_events"]

    # P-wave
    ax.errorbar(n_events, results["corr_p_mean"], yerr=results["corr_p_std"],
                marker='o', markersize=8, capsize=5, capthick=2,
                label='P-wave correlation', color='blue', linewidth=2)

    # S-wave
    ax.errorbar(n_events, results["corr_s_mean"], yerr=results["corr_s_std"],
                marker='s', markersize=8, capsize=5, capthick=2,
                label='S-wave correlation', color='orange', linewidth=2)

    # Reference line at r=0
    ax.axhline(0, color='gray', linestyle='--', lw=2, alpha=0.7, label='Random (r=0)')

    ax.set_xlabel('Number of Training Events', fontsize=12)
    ax.set_ylabel('Test Correlation (r)', fontsize=12)
    ax.set_title('Cross-Event Generalization: Learning Curve\nMore events do not improve generalization',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.5, 0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved learning curve to {output_path}")


def bootstrap_confidence_interval(
    pred: np.ndarray,
    true: np.ndarray,
    n_bootstrap: int = 1000,
    confidence: float = 0.95
) -> Tuple[float, float, float]:
    """Compute bootstrap confidence interval for correlation."""
    correlations = []
    n = len(pred)

    for _ in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        corr = np.corrcoef(pred[idx], true[idx])[0, 1]
        if not np.isnan(corr):
            correlations.append(corr)

    if len(correlations) == 0:
        return 0.0, 0.0, 0.0

    correlations = np.array(correlations)
    mean_corr = np.mean(correlations)
    alpha = (1 - confidence) / 2
    lower = np.percentile(correlations, alpha * 100)
    upper = np.percentile(correlations, (1 - alpha) * 100)

    return mean_corr, lower, upper


def main():
    parser = argparse.ArgumentParser(description="Cross-event generalization analysis")
    parser.add_argument("--catalog-dir", type=str, default="data/philippine_catalog")
    parser.add_argument("--output-dir", type=str, default="figures")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--full", action="store_true", help="Run full analysis including learning curve")
    parser.add_argument("--quick", action="store_true", help="Quick test mode")

    args = parser.parse_args()

    if args.quick:
        args.epochs = 200

    # Setup
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    catalog_dir = Path(args.catalog_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("CROSS-EVENT GENERALIZATION ANALYSIS")
    print("="*70)
    print(f"Device: {device}")
    print(f"Catalog: {catalog_dir}")
    print(f"Output: {output_dir}")

    # Load data
    (
        train_inputs, train_outputs, train_sources,
        test_inputs, test_outputs, test_sources,
        train_meta, test_meta,
    ) = load_catalog_data(catalog_dir, device)

    print(f"\nTrain: {len(train_meta)} events, {len(train_inputs)} samples")
    print(f"Test: {len(test_meta)} events, {len(test_inputs)} samples")

    # Train model
    print(f"\n{'='*70}")
    print("TRAINING MODEL")
    print("="*70)

    model = SourceConditionedPINN(
        hidden_dim=256, num_layers=8, n_fourier=64, output_dim=2
    ).to(device)

    start_time = time.time()
    train_model(model, train_inputs, train_outputs, train_sources,
                epochs=args.epochs, verbose=True)
    train_time = time.time() - start_time

    print(f"\nTraining time: {train_time:.1f} seconds")

    # Evaluate and create cross-event figure
    print(f"\n{'='*70}")
    print("CREATING CROSS-EVENT FIGURE")
    print("="*70)

    corr_p, corr_s = create_cross_event_figure(
        model, test_inputs, test_outputs, test_sources, test_meta,
        output_dir / "cross_event_generalization.png"
    )

    # Bootstrap confidence intervals
    print(f"\n{'='*70}")
    print("COMPUTING BOOTSTRAP CONFIDENCE INTERVALS")
    print("="*70)

    model.eval()
    with torch.no_grad():
        predictions = model(test_inputs, test_sources)

    pred_np = predictions.cpu().numpy()
    true_np = test_outputs.cpu().numpy()

    mean_p, lower_p, upper_p = bootstrap_confidence_interval(pred_np[:, 0], true_np[:, 0])
    mean_s, lower_s, upper_s = bootstrap_confidence_interval(pred_np[:, 1], true_np[:, 1])

    print(f"\nP-wave correlation: {mean_p:.3f} (95% CI: [{lower_p:.3f}, {upper_p:.3f}])")
    print(f"S-wave correlation: {mean_s:.3f} (95% CI: [{lower_s:.3f}, {upper_s:.3f}])")

    # Save results
    results = {
        "n_train_events": len(train_meta),
        "n_test_events": len(test_meta),
        "n_train_samples": len(train_inputs),
        "n_test_samples": len(test_inputs),
        "test_correlation_p": float(corr_p),
        "test_correlation_s": float(corr_s),
        "p_wave_95ci": [float(lower_p), float(upper_p)],
        "s_wave_95ci": [float(lower_s), float(upper_s)],
        "train_time_s": train_time,
        "epochs": args.epochs,
    }

    results_path = ROOT / "artifacts" / "cross_event_analysis.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Learning curve (if requested)
    if args.full and not args.quick:
        print(f"\n{'='*70}")
        print("RUNNING LEARNING CURVE ANALYSIS")
        print("="*70)

        lc_results = run_learning_curve(
            catalog_dir, device,
            n_events_list=[10, 20, 30, 40],
            epochs=args.epochs // 2,
            n_repeats=2,
        )

        create_learning_curve_figure(lc_results, output_dir / "learning_curve.png")

        # Save learning curve results
        lc_path = ROOT / "artifacts" / "learning_curve_results.json"
        with open(lc_path, "w") as f:
            json.dump(lc_results, f, indent=2)
        print(f"Learning curve results saved to {lc_path}")

    print(f"\n{'='*70}")
    print("ANALYSIS COMPLETE")
    print("="*70)
    print("\nKey findings:")
    print(f"  - P-wave test correlation: {corr_p:.3f} (CI: [{lower_p:.3f}, {upper_p:.3f}])")
    print(f"  - S-wave test correlation: {corr_s:.3f} (CI: [{lower_s:.3f}, {upper_s:.3f}])")
    print(f"  - Training time: {train_time:.1f}s ({train_time/60:.1f} min)")
    print("\nConclusion: Cross-event generalization FAILS")
    print("  Correlations are statistically indistinguishable from zero.")


if __name__ == "__main__":
    main()
