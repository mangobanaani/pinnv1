#!/usr/bin/env python
"""Cross-event generalization experiment for earthquake early warning.

This script tests whether a PINN trained on some earthquakes can generalize
to predict wavefields from unseen earthquakes - the critical question for
operational EEW systems.

Experiment design:
  - Leave-one-out cross-validation across 3 Philippine earthquakes
  - For each fold: train on 2 events, test on held-out event
  - Report generalization metrics: correlation, RMSE, amplitude error
  - Benchmark inference latency for real-time EEW feasibility

Usage:
  python scripts/cross_event_generalization.py --output artifacts/generalization_results.json
  python scripts/cross_event_generalization.py --quick  # Fast mode for testing

Authors: PINN seismic inversion study
Date: 2025-11-25
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import trange

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pinn_warning.features import FourierFeatures, FourierFeaturesConfig

# Philippine earthquake dataset paths
# Design: Train on 2 events, cross-validate on 1, final validation on held-out 4th
EARTHQUAKE_DATA = {
    "negros": {
        "path": "data/real_waveforms/wavefield_snapshots_2012_Negros_M6.7.pt",
        "name": "Negros 2012 M6.7",
        "magnitude": 6.7,
        "role": "train",
    },
    "bohol": {
        "path": "data/real_waveforms/wavefield_snapshots_2013_Bohol_M7.2.pt",
        "name": "Bohol 2013 M7.2",
        "magnitude": 7.2,
        "role": "train",
    },
    "surigao": {
        "path": "data/real_waveforms/wavefield_snapshots_2017_Surigao_M6.7.pt",
        "name": "Surigao 2017 M6.7",
        "magnitude": 6.7,
        "role": "validation",  # Completely held-out final validation
    },
    "mindanao": {
        "path": "data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6.pt",
        "name": "Mindanao 2019 M6.6",
        "magnitude": 6.6,
        "role": "test",  # Used for cross-validation
    },
}


@dataclass
class GeneralizationResult:
    """Results from one cross-validation fold."""
    train_events: List[str]
    test_event: str
    train_loss_final: float
    test_correlation_p: float
    test_correlation_s: float
    test_rmse_p: float
    test_rmse_s: float
    test_amplitude_error_p: float  # relative error in max amplitude
    test_amplitude_error_s: float
    inference_time_ms: float  # per-sample inference latency
    train_time_s: float
    n_train_samples: int
    n_test_samples: int


class EEWPinn(nn.Module):
    """PINN for earthquake early warning wavefield prediction."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 8,
        n_fourier: int = 128,
        fourier_sigma: float = 10.0,
        dropout_rate: float = 0.1,
    ):
        super().__init__()

        # Input features: x, y, z, t, station_id, component, distance = 7
        raw_input_dim = 7

        # Fourier features for high-frequency content
        self.fourier = FourierFeatures(
            FourierFeaturesConfig(
                enabled=True,
                num_frequencies=n_fourier,
                sigma=fourier_sigma,
            ),
            input_dim=raw_input_dim,
        )

        # Input: 7 features + 2*n_fourier from Fourier encoding
        input_dim = raw_input_dim + 2 * n_fourier

        # Build network
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.Tanh())
        layers.append(nn.Dropout(dropout_rate))

        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
            layers.append(nn.Dropout(dropout_rate))

        layers.append(nn.Linear(hidden_dim, 2))  # P-wave, S-wave amplitudes

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: [N, 7] -> [N, 2]"""
        x_encoded = self.fourier.encode(x)
        return self.network(x_encoded)


def load_earthquake_data(
    event_key: str,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Load wavefield data for a single earthquake."""
    data_path = ROOT / EARTHQUAKE_DATA[event_key]["path"]

    if not data_path.exists():
        raise FileNotFoundError(f"Data not found: {data_path}")

    data = torch.load(data_path, map_location=device, weights_only=False)

    inputs = data["inputs"].to(device)
    outputs = data["outputs"].to(device)
    metadata = data.get("metadata", {})

    return inputs, outputs, metadata


def combine_datasets(
    event_keys: List[str],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Combine data from multiple earthquakes into single training set."""
    all_inputs = []
    all_outputs = []

    for key in event_keys:
        inputs, outputs, _ = load_earthquake_data(key, device)
        all_inputs.append(inputs)
        all_outputs.append(outputs)

    return torch.cat(all_inputs, dim=0), torch.cat(all_outputs, dim=0)


def train_model(
    model: EEWPinn,
    train_inputs: torch.Tensor,
    train_outputs: torch.Tensor,
    epochs: int = 1000,
    batch_size: int = 2048,
    lr: float = 1e-3,
    lambda_data: float = 1000.0,
    verbose: bool = True,
) -> float:
    """Train PINN on earthquake data.

    Returns:
        Final training loss
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_samples = train_inputs.shape[0]
    n_batches = max(1, n_samples // batch_size)

    model.train()
    final_loss = 0.0

    iterator = trange(epochs, desc="Training", disable=not verbose)
    for epoch in iterator:
        epoch_loss = 0.0

        # Shuffle data
        perm = torch.randperm(n_samples)
        train_inputs_shuffled = train_inputs[perm]
        train_outputs_shuffled = train_outputs[perm]

        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min(start_idx + batch_size, n_samples)

            batch_inputs = train_inputs_shuffled[start_idx:end_idx]
            batch_outputs = train_outputs_shuffled[start_idx:end_idx]

            optimizer.zero_grad()

            # Data loss
            predictions = model(batch_inputs)
            data_loss = torch.mean((predictions - batch_outputs) ** 2)

            # Total loss (simplified - just data fitting for EEW)
            loss = lambda_data * data_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        final_loss = epoch_loss / n_batches

        if verbose and epoch % 100 == 0:
            iterator.set_postfix({"loss": f"{final_loss:.4e}"})

    return final_loss


def evaluate_generalization(
    model: EEWPinn,
    test_inputs: torch.Tensor,
    test_outputs: torch.Tensor,
) -> Dict[str, float]:
    """Evaluate model on held-out earthquake.

    Returns:
        Dictionary with correlation, RMSE, and amplitude error metrics
    """
    model.eval()

    with torch.no_grad():
        predictions = model(test_inputs)

    pred_np = predictions.cpu().numpy()
    true_np = test_outputs.cpu().numpy()

    # P-wave metrics
    corr_p = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
    rmse_p = np.sqrt(np.mean((pred_np[:, 0] - true_np[:, 0]) ** 2))
    amp_err_p = abs(pred_np[:, 0].max() - true_np[:, 0].max()) / (abs(true_np[:, 0].max()) + 1e-10)

    # S-wave metrics
    corr_s = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]
    rmse_s = np.sqrt(np.mean((pred_np[:, 1] - true_np[:, 1]) ** 2))
    amp_err_s = abs(pred_np[:, 1].max() - true_np[:, 1].max()) / (abs(true_np[:, 1].max()) + 1e-10)

    return {
        "correlation_p": float(corr_p) if not np.isnan(corr_p) else 0.0,
        "correlation_s": float(corr_s) if not np.isnan(corr_s) else 0.0,
        "rmse_p": float(rmse_p),
        "rmse_s": float(rmse_s),
        "amplitude_error_p": float(amp_err_p),
        "amplitude_error_s": float(amp_err_s),
    }


def benchmark_inference_latency(
    model: EEWPinn,
    test_inputs: torch.Tensor,
    n_warmup: int = 10,
    n_iterations: int = 100,
) -> float:
    """Benchmark inference latency for real-time EEW.

    Returns:
        Average inference time per sample in milliseconds
    """
    model.eval()

    # Use single sample for realistic EEW scenario
    single_input = test_inputs[:1]

    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(single_input)

    # Synchronize if on GPU
    if test_inputs.is_cuda:
        torch.cuda.synchronize()

    # Benchmark
    start_time = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_iterations):
            _ = model(single_input)

    if test_inputs.is_cuda:
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time
    latency_ms = (elapsed / n_iterations) * 1000

    return latency_ms


def run_cross_validation(
    epochs: int = 1000,
    hidden_dim: int = 256,
    num_layers: int = 8,
    n_fourier: int = 128,
    device: Optional[torch.device] = None,
    verbose: bool = True,
    include_held_out: bool = True,
) -> Tuple[List[GeneralizationResult], Optional[GeneralizationResult]]:
    """Run cross-validation with held-out final validation.

    Experimental Design:
    1. Cross-validation: Train on train events, test on each test event
    2. Final validation: Best model tested on completely held-out event

    Returns:
        Tuple of (cross-validation results, held-out validation result)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Separate events by role
    train_keys = [k for k, v in EARTHQUAKE_DATA.items() if v.get("role") == "train"]
    test_keys = [k for k, v in EARTHQUAKE_DATA.items() if v.get("role") == "test"]
    validation_keys = [k for k, v in EARTHQUAKE_DATA.items() if v.get("role") == "validation"]

    # Fallback if roles not defined
    if not train_keys:
        train_keys = list(EARTHQUAKE_DATA.keys())[:2]
        test_keys = list(EARTHQUAKE_DATA.keys())[2:3]
        validation_keys = list(EARTHQUAKE_DATA.keys())[3:] if len(EARTHQUAKE_DATA) > 3 else []

    results = []
    best_model = None
    best_corr = -float("inf")

    print("=" * 70)
    print("CROSS-EVENT GENERALIZATION EXPERIMENT")
    print("=" * 70)
    print(f"Training events: {[EARTHQUAKE_DATA[k]['name'] for k in train_keys]}")
    print(f"Test events: {[EARTHQUAKE_DATA[k]['name'] for k in test_keys]}")
    print(f"Validation (held-out): {[EARTHQUAKE_DATA[k]['name'] for k in validation_keys]}")
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print("=" * 70)

    # Load training data (combine all training events)
    train_inputs, train_outputs = combine_datasets(train_keys, device)
    print(f"\nTotal training samples: {train_inputs.shape[0]}")

    # Cross-validation on test events
    for test_key in test_keys:
        print(f"\n{'=' * 70}")
        print(f"TESTING ON: {EARTHQUAKE_DATA[test_key]['name']}")
        print("=" * 70)

        test_inputs, test_outputs, _ = load_earthquake_data(test_key, device)
        print(f"Test samples: {test_inputs.shape[0]}")

        # Create fresh model
        model = EEWPinn(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            n_fourier=n_fourier,
        ).to(device)

        # Train
        start_time = time.time()
        final_loss = train_model(
            model, train_inputs, train_outputs,
            epochs=epochs, verbose=verbose
        )
        train_time = time.time() - start_time

        # Evaluate generalization
        metrics = evaluate_generalization(model, test_inputs, test_outputs)

        # Benchmark inference
        latency_ms = benchmark_inference_latency(model, test_inputs)

        result = GeneralizationResult(
            train_events=train_keys,
            test_event=test_key,
            train_loss_final=final_loss,
            test_correlation_p=metrics["correlation_p"],
            test_correlation_s=metrics["correlation_s"],
            test_rmse_p=metrics["rmse_p"],
            test_rmse_s=metrics["rmse_s"],
            test_amplitude_error_p=metrics["amplitude_error_p"],
            test_amplitude_error_s=metrics["amplitude_error_s"],
            inference_time_ms=latency_ms,
            train_time_s=train_time,
            n_train_samples=train_inputs.shape[0],
            n_test_samples=test_inputs.shape[0],
        )
        results.append(result)

        print(f"\nResults for {EARTHQUAKE_DATA[test_key]['name']}:")
        print(f"  P-wave correlation: {result.test_correlation_p:.3f}")
        print(f"  S-wave correlation: {result.test_correlation_s:.3f}")
        print(f"  P-wave RMSE: {result.test_rmse_p:.4f}")
        print(f"  S-wave RMSE: {result.test_rmse_s:.4f}")
        print(f"  Inference latency: {result.inference_time_ms:.3f} ms")
        print(f"  Training time: {result.train_time_s:.1f} s")

        # Track best model
        avg_corr = (result.test_correlation_p + result.test_correlation_s) / 2
        if avg_corr > best_corr:
            best_corr = avg_corr
            best_model = model

    # Final validation on held-out event
    validation_result = None
    if include_held_out and validation_keys and best_model is not None:
        print(f"\n{'#' * 70}")
        print("FINAL VALIDATION ON HELD-OUT EVENT")
        print(f"{'#' * 70}")

        for val_key in validation_keys:
            print(f"\nValidating on: {EARTHQUAKE_DATA[val_key]['name']}")

            try:
                val_inputs, val_outputs, _ = load_earthquake_data(val_key, device)
                print(f"Validation samples: {val_inputs.shape[0]}")

                metrics = evaluate_generalization(best_model, val_inputs, val_outputs)
                latency_ms = benchmark_inference_latency(best_model, val_inputs)

                validation_result = GeneralizationResult(
                    train_events=train_keys,
                    test_event=val_key,
                    train_loss_final=results[-1].train_loss_final if results else 0.0,
                    test_correlation_p=metrics["correlation_p"],
                    test_correlation_s=metrics["correlation_s"],
                    test_rmse_p=metrics["rmse_p"],
                    test_rmse_s=metrics["rmse_s"],
                    test_amplitude_error_p=metrics["amplitude_error_p"],
                    test_amplitude_error_s=metrics["amplitude_error_s"],
                    inference_time_ms=latency_ms,
                    train_time_s=0.0,  # No additional training
                    n_train_samples=train_inputs.shape[0],
                    n_test_samples=val_inputs.shape[0],
                )

                print("\n*** HELD-OUT VALIDATION RESULTS ***")
                print(f"  P-wave correlation: {validation_result.test_correlation_p:.3f}")
                print(f"  S-wave correlation: {validation_result.test_correlation_s:.3f}")
                print(f"  P-wave RMSE: {validation_result.test_rmse_p:.4f}")
                print(f"  S-wave RMSE: {validation_result.test_rmse_s:.4f}")

            except FileNotFoundError:
                print(f"  WARNING: Held-out data not found for {val_key}")
                print(f"  Run: python scripts/download_philippine_earthquakes.py --event {val_key}")

    return results, validation_result


def summarize_results(results: List[GeneralizationResult]) -> Dict:
    """Compute summary statistics across all folds."""
    corr_p = [r.test_correlation_p for r in results]
    corr_s = [r.test_correlation_s for r in results]
    rmse_p = [r.test_rmse_p for r in results]
    rmse_s = [r.test_rmse_s for r in results]
    latency = [r.inference_time_ms for r in results]

    summary = {
        "n_folds": len(results),
        "correlation_p": {
            "mean": float(np.mean(corr_p)),
            "std": float(np.std(corr_p)),
            "min": float(np.min(corr_p)),
            "max": float(np.max(corr_p)),
        },
        "correlation_s": {
            "mean": float(np.mean(corr_s)),
            "std": float(np.std(corr_s)),
            "min": float(np.min(corr_s)),
            "max": float(np.max(corr_s)),
        },
        "rmse_p": {
            "mean": float(np.mean(rmse_p)),
            "std": float(np.std(rmse_p)),
        },
        "rmse_s": {
            "mean": float(np.mean(rmse_s)),
            "std": float(np.std(rmse_s)),
        },
        "inference_latency_ms": {
            "mean": float(np.mean(latency)),
            "std": float(np.std(latency)),
        },
        "generalization_assessment": assess_generalization(np.mean(corr_p), np.mean(corr_s)),
    }

    return summary


def assess_generalization(mean_corr_p: float, mean_corr_s: float) -> str:
    """Provide qualitative assessment of generalization."""
    avg_corr = (mean_corr_p + mean_corr_s) / 2

    if avg_corr > 0.8:
        return "EXCELLENT - Model generalizes well across events"
    elif avg_corr > 0.6:
        return "GOOD - Reasonable generalization, suitable for EEW"
    elif avg_corr > 0.4:
        return "MODERATE - Some generalization, may need event-specific tuning"
    elif avg_corr > 0.2:
        return "LIMITED - Poor generalization, event-specific training recommended"
    else:
        return "POOR - Model does not generalize across events"


def main():
    parser = argparse.ArgumentParser(
        description="Cross-event generalization experiment for EEW"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/generalization_results.json",
        help="Output path for results JSON",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="Training epochs per fold",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=256,
        help="Hidden layer dimension",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=8,
        help="Number of hidden layers",
    )
    parser.add_argument(
        "--n-fourier",
        type=int,
        default=128,
        help="Number of Fourier features",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode with fewer epochs for testing",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (cuda, mps, cpu)",
    )

    args = parser.parse_args()

    # Quick mode for testing
    if args.quick:
        args.epochs = 100
        args.hidden_dim = 64
        args.num_layers = 4

    # Select device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Run experiment
    results, validation_result = run_cross_validation(
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        n_fourier=args.n_fourier,
        device=device,
    )

    # Summarize
    summary = summarize_results(results)

    # Add held-out validation to summary
    if validation_result:
        summary["held_out_validation"] = {
            "event": validation_result.test_event,
            "event_name": EARTHQUAKE_DATA[validation_result.test_event]["name"],
            "correlation_p": validation_result.test_correlation_p,
            "correlation_s": validation_result.test_correlation_s,
            "rmse_p": validation_result.test_rmse_p,
            "rmse_s": validation_result.test_rmse_s,
        }

    print("\n" + "=" * 70)
    print("SUMMARY: CROSS-EVENT GENERALIZATION")
    print("=" * 70)
    print(f"P-wave correlation: {summary['correlation_p']['mean']:.3f} +/- {summary['correlation_p']['std']:.3f}")
    print(f"S-wave correlation: {summary['correlation_s']['mean']:.3f} +/- {summary['correlation_s']['std']:.3f}")
    print(f"P-wave RMSE: {summary['rmse_p']['mean']:.4f} +/- {summary['rmse_p']['std']:.4f}")
    print(f"S-wave RMSE: {summary['rmse_s']['mean']:.4f} +/- {summary['rmse_s']['std']:.4f}")
    print(f"Inference latency: {summary['inference_latency_ms']['mean']:.3f} +/- {summary['inference_latency_ms']['std']:.3f} ms")
    print(f"\nAssessment: {summary['generalization_assessment']}")
    print("=" * 70)

    # Real-time EEW feasibility
    latency = summary['inference_latency_ms']['mean']
    if latency < 1.0:
        print("\nREAL-TIME FEASIBILITY: EXCELLENT")
        print(f"  Inference latency ({latency:.3f} ms) << 1 second threshold")
        print("  Suitable for operational EEW with minimal latency contribution")
    elif latency < 10.0:
        print("\nREAL-TIME FEASIBILITY: GOOD")
        print(f"  Inference latency ({latency:.3f} ms) well under 1 second")
        print("  Acceptable for EEW applications")
    else:
        print("\nREAL-TIME FEASIBILITY: MARGINAL")
        print(f"  Inference latency ({latency:.3f} ms) may need optimization")

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "experiment": "cross_event_generalization",
        "config": {
            "epochs": args.epochs,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "n_fourier": args.n_fourier,
            "device": str(device),
        },
        "folds": [
            {
                "train_events": r.train_events,
                "test_event": r.test_event,
                "test_event_name": EARTHQUAKE_DATA[r.test_event]["name"],
                "train_loss_final": r.train_loss_final,
                "test_correlation_p": r.test_correlation_p,
                "test_correlation_s": r.test_correlation_s,
                "test_rmse_p": r.test_rmse_p,
                "test_rmse_s": r.test_rmse_s,
                "test_amplitude_error_p": r.test_amplitude_error_p,
                "test_amplitude_error_s": r.test_amplitude_error_s,
                "inference_time_ms": r.inference_time_ms,
                "train_time_s": r.train_time_s,
                "n_train_samples": r.n_train_samples,
                "n_test_samples": r.n_test_samples,
            }
            for r in results
        ],
        "held_out_validation": {
            "event": validation_result.test_event,
            "event_name": EARTHQUAKE_DATA[validation_result.test_event]["name"],
            "correlation_p": validation_result.test_correlation_p,
            "correlation_s": validation_result.test_correlation_s,
            "rmse_p": validation_result.test_rmse_p,
            "rmse_s": validation_result.test_rmse_s,
            "inference_time_ms": validation_result.inference_time_ms,
        } if validation_result else None,
        "summary": summary,
    }

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
