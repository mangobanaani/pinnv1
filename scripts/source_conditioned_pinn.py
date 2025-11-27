#!/usr/bin/env python
"""Source-Conditioned PINN for Earthquake Early Warning.

This script tests whether conditioning the PINN on earthquake source parameters
(location, depth, magnitude) improves cross-event generalization.

Hypothesis: Standard PINNs fail to generalize because they learn event-specific
patterns without understanding source variations. By explicitly conditioning on
source parameters, the network can learn: "given THIS source, predict wavefield"
rather than memorizing specific earthquake waveforms.

Architecture:
  Standard PINN:  f(x, y, t) → u
  Source-cond:    f(x, y, t, src_x, src_y, src_depth, magnitude) → u

Usage:
  python scripts/source_conditioned_pinn.py --output artifacts/source_conditioned_results.json
  python scripts/source_conditioned_pinn.py --quick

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


# Philippine earthquake catalog with source parameters
EARTHQUAKES = {
    "negros": {
        "path": "data/real_waveforms/wavefield_snapshots_2012_Negros_M6.7.pt",
        "name": "Negros 2012 M6.7",
        "latitude": 9.89,
        "longitude": 123.09,
        "depth_km": 10.0,
        "magnitude": 6.7,
        "role": "train",
    },
    "bohol": {
        "path": "data/real_waveforms/wavefield_snapshots_2013_Bohol_M7.2.pt",
        "name": "Bohol 2013 M7.2",
        "latitude": 9.86,
        "longitude": 124.04,
        "depth_km": 12.0,
        "magnitude": 7.2,
        "role": "train",
    },
    "mindanao": {
        "path": "data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6.pt",
        "name": "Mindanao 2019 M6.6",
        "latitude": 6.51,
        "longitude": 125.03,
        "depth_km": 14.0,
        "magnitude": 6.6,
        "role": "test",
    },
}

# Reference point for coordinate normalization (center of Philippines)
REF_LAT = 9.0
REF_LON = 124.0


@dataclass
class SourceConditionedResult:
    """Results from source-conditioned experiment."""
    model_type: str  # "standard" or "source_conditioned"
    train_events: List[str]
    test_event: str
    test_correlation_p: float
    test_correlation_s: float
    test_rmse_p: float
    test_rmse_s: float
    inference_time_ms: float
    train_time_s: float


class FourierEmbedding(nn.Module):
    """Fourier feature embedding for high-frequency learning."""

    def __init__(self, input_dim: int, n_frequencies: int = 64, sigma: float = 10.0):
        super().__init__()
        self.n_frequencies = n_frequencies
        # Random Fourier features
        B = torch.randn(input_dim, n_frequencies) * sigma
        self.register_buffer("B", B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input with Fourier features."""
        # x: [N, input_dim]
        proj = x @ self.B  # [N, n_frequencies]
        return torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)


class StandardPINN(nn.Module):
    """Standard PINN without source conditioning.

    Input: (x, y, z, t, station_id, component, distance) - 7 features
    Output: (u_P, u_S) - 2 wave amplitudes
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 8,
        n_fourier: int = 64,
    ):
        super().__init__()

        input_dim = 7
        self.fourier = FourierEmbedding(input_dim, n_fourier)
        encoded_dim = input_dim + 2 * n_fourier

        layers = []
        layers.append(nn.Linear(encoded_dim, hidden_dim))
        layers.append(nn.Tanh())

        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(hidden_dim, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, source_params: torch.Tensor = None) -> torch.Tensor:
        """Forward pass. source_params ignored for standard PINN."""
        x_enc = self.fourier(x)
        return self.network(x_enc)


class SourceConditionedPINN(nn.Module):
    """Source-Conditioned PINN for cross-event generalization.

    Input: (x, y, z, t, station_id, component, distance) + (src_lat, src_lon, src_depth, magnitude)
    Output: (u_P, u_S) - 2 wave amplitudes

    The key insight is that by conditioning on source parameters, the network
    can learn to predict wavefields for ANY source configuration, not just
    memorize specific earthquake patterns.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 8,
        n_fourier: int = 64,
    ):
        super().__init__()

        # Station features: 7, Source features: 4 (lat, lon, depth, mag)
        station_dim = 7
        source_dim = 4
        total_input_dim = station_dim + source_dim  # 11

        self.fourier = FourierEmbedding(total_input_dim, n_fourier)
        encoded_dim = total_input_dim + 2 * n_fourier

        layers = []
        layers.append(nn.Linear(encoded_dim, hidden_dim))
        layers.append(nn.Tanh())

        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(hidden_dim, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, source_params: torch.Tensor) -> torch.Tensor:
        """Forward pass with source conditioning.

        Args:
            x: Station features [N, 7]
            source_params: Source parameters [N, 4] or [1, 4] (broadcast)
        """
        # Broadcast source params if needed
        if source_params.shape[0] == 1 and x.shape[0] > 1:
            source_params = source_params.expand(x.shape[0], -1)

        # Concatenate station and source features
        combined = torch.cat([x, source_params], dim=-1)
        x_enc = self.fourier(combined)
        return self.network(x_enc)


def normalize_source_params(lat: float, lon: float, depth: float, mag: float) -> torch.Tensor:
    """Normalize source parameters to ~[-1, 1] range."""
    # Normalize relative to reference point and typical scales
    norm_lat = (lat - REF_LAT) / 5.0  # ~5 degree range
    norm_lon = (lon - REF_LON) / 5.0
    norm_depth = (depth - 15.0) / 15.0  # Typical depth ~0-30 km
    norm_mag = (mag - 6.5) / 1.0  # Typical mag 5.5-7.5

    return torch.tensor([[norm_lat, norm_lon, norm_depth, norm_mag]], dtype=torch.float32)


def load_earthquake_data(
    event_key: str,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load wavefield data and source parameters for earthquake."""
    event = EARTHQUAKES[event_key]
    data_path = ROOT / event["path"]

    if not data_path.exists():
        raise FileNotFoundError(f"Data not found: {data_path}")

    data = torch.load(data_path, map_location=device, weights_only=False)

    inputs = data["inputs"].to(device)
    outputs = data["outputs"].to(device)

    # Get normalized source parameters
    source_params = normalize_source_params(
        event["latitude"],
        event["longitude"],
        event["depth_km"],
        event["magnitude"],
    ).to(device)

    return inputs, outputs, source_params


def combine_datasets_with_sources(
    event_keys: List[str],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine data from multiple earthquakes with source parameters."""
    all_inputs = []
    all_outputs = []
    all_sources = []

    for key in event_keys:
        inputs, outputs, source_params = load_earthquake_data(key, device)
        # Expand source params to match number of samples
        source_expanded = source_params.expand(inputs.shape[0], -1)

        all_inputs.append(inputs)
        all_outputs.append(outputs)
        all_sources.append(source_expanded)

    return (
        torch.cat(all_inputs, dim=0),
        torch.cat(all_outputs, dim=0),
        torch.cat(all_sources, dim=0),
    )


def train_model(
    model: nn.Module,
    train_inputs: torch.Tensor,
    train_outputs: torch.Tensor,
    train_sources: torch.Tensor,
    epochs: int = 1000,
    batch_size: int = 2048,
    lr: float = 1e-3,
    use_source: bool = True,
    verbose: bool = True,
) -> float:
    """Train PINN model."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_samples = train_inputs.shape[0]
    n_batches = max(1, n_samples // batch_size)

    model.train()
    final_loss = 0.0

    iterator = trange(epochs, desc="Training", disable=not verbose)
    for epoch in iterator:
        epoch_loss = 0.0

        # Shuffle
        perm = torch.randperm(n_samples)

        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min(start_idx + batch_size, n_samples)

            batch_idx = perm[start_idx:end_idx]
            batch_inputs = train_inputs[batch_idx]
            batch_outputs = train_outputs[batch_idx]
            batch_sources = train_sources[batch_idx] if use_source else None

            optimizer.zero_grad()

            predictions = model(batch_inputs, batch_sources)
            loss = torch.mean((predictions - batch_outputs) ** 2)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        final_loss = epoch_loss / n_batches

        if verbose and epoch % 100 == 0:
            iterator.set_postfix({"loss": f"{final_loss:.4e}"})

    return final_loss


def evaluate_model(
    model: nn.Module,
    test_inputs: torch.Tensor,
    test_outputs: torch.Tensor,
    test_sources: torch.Tensor,
    use_source: bool = True,
) -> Dict[str, float]:
    """Evaluate model on test data."""
    model.eval()

    with torch.no_grad():
        predictions = model(test_inputs, test_sources if use_source else None)

    pred_np = predictions.cpu().numpy()
    true_np = test_outputs.cpu().numpy()

    # Correlations
    corr_p = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
    corr_s = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]

    # RMSE
    rmse_p = np.sqrt(np.mean((pred_np[:, 0] - true_np[:, 0]) ** 2))
    rmse_s = np.sqrt(np.mean((pred_np[:, 1] - true_np[:, 1]) ** 2))

    return {
        "correlation_p": float(corr_p) if not np.isnan(corr_p) else 0.0,
        "correlation_s": float(corr_s) if not np.isnan(corr_s) else 0.0,
        "rmse_p": float(rmse_p),
        "rmse_s": float(rmse_s),
    }


def benchmark_inference(
    model: nn.Module,
    test_inputs: torch.Tensor,
    test_sources: torch.Tensor,
    use_source: bool = True,
    n_iterations: int = 100,
) -> float:
    """Benchmark inference latency."""
    model.eval()
    single_input = test_inputs[:1]
    single_source = test_sources[:1] if use_source else None

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(single_input, single_source)

    # Benchmark
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_iterations):
            _ = model(single_input, single_source)
    elapsed = time.perf_counter() - start

    return (elapsed / n_iterations) * 1000  # ms


def run_comparison_experiment(
    epochs: int = 1000,
    hidden_dim: int = 256,
    num_layers: int = 8,
    n_fourier: int = 64,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Tuple[SourceConditionedResult, SourceConditionedResult]:
    """Compare standard vs source-conditioned PINN."""

    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    print("=" * 70)
    print("SOURCE-CONDITIONED PINN EXPERIMENT")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print("=" * 70)

    # Get train/test split
    train_keys = [k for k, v in EARTHQUAKES.items() if v["role"] == "train"]
    test_keys = [k for k, v in EARTHQUAKES.items() if v["role"] == "test"]

    print(f"\nTraining events: {[EARTHQUAKES[k]['name'] for k in train_keys]}")
    print(f"Test event: {[EARTHQUAKES[k]['name'] for k in test_keys]}")

    # Load data
    train_inputs, train_outputs, train_sources = combine_datasets_with_sources(train_keys, device)

    test_key = test_keys[0]
    test_inputs, test_outputs, test_sources = load_earthquake_data(test_key, device)

    print(f"\nTraining samples: {train_inputs.shape[0]}")
    print(f"Test samples: {test_inputs.shape[0]}")
    print("\nSource parameters (normalized):")
    for key in train_keys + test_keys:
        eq = EARTHQUAKES[key]
        src = normalize_source_params(eq["latitude"], eq["longitude"], eq["depth_km"], eq["magnitude"])
        print(f"  {eq['name']}: {src.numpy().flatten()}")

    results = []

    # === Experiment 1: Standard PINN ===
    print(f"\n{'=' * 70}")
    print("EXPERIMENT 1: Standard PINN (no source conditioning)")
    print("=" * 70)

    model_std = StandardPINN(hidden_dim, num_layers, n_fourier).to(device)

    start_time = time.time()
    train_model(
        model_std, train_inputs, train_outputs, train_sources,
        epochs=epochs, use_source=False, verbose=verbose
    )
    train_time_std = time.time() - start_time

    metrics_std = evaluate_model(model_std, test_inputs, test_outputs, test_sources, use_source=False)
    latency_std = benchmark_inference(model_std, test_inputs, test_sources, use_source=False)

    result_std = SourceConditionedResult(
        model_type="standard",
        train_events=train_keys,
        test_event=test_key,
        test_correlation_p=metrics_std["correlation_p"],
        test_correlation_s=metrics_std["correlation_s"],
        test_rmse_p=metrics_std["rmse_p"],
        test_rmse_s=metrics_std["rmse_s"],
        inference_time_ms=latency_std,
        train_time_s=train_time_std,
    )

    print("\nStandard PINN Results:")
    print(f"  P-wave correlation: {result_std.test_correlation_p:.3f}")
    print(f"  S-wave correlation: {result_std.test_correlation_s:.3f}")
    print(f"  Inference latency: {result_std.inference_time_ms:.3f} ms")

    # === Experiment 2: Source-Conditioned PINN ===
    print(f"\n{'=' * 70}")
    print("EXPERIMENT 2: Source-Conditioned PINN")
    print("=" * 70)

    model_src = SourceConditionedPINN(hidden_dim, num_layers, n_fourier).to(device)

    start_time = time.time()
    train_model(
        model_src, train_inputs, train_outputs, train_sources,
        epochs=epochs, use_source=True, verbose=verbose
    )
    train_time_src = time.time() - start_time

    metrics_src = evaluate_model(model_src, test_inputs, test_outputs, test_sources, use_source=True)
    latency_src = benchmark_inference(model_src, test_inputs, test_sources, use_source=True)

    result_src = SourceConditionedResult(
        model_type="source_conditioned",
        train_events=train_keys,
        test_event=test_key,
        test_correlation_p=metrics_src["correlation_p"],
        test_correlation_s=metrics_src["correlation_s"],
        test_rmse_p=metrics_src["rmse_p"],
        test_rmse_s=metrics_src["rmse_s"],
        inference_time_ms=latency_src,
        train_time_s=train_time_src,
    )

    print("\nSource-Conditioned PINN Results:")
    print(f"  P-wave correlation: {result_src.test_correlation_p:.3f}")
    print(f"  S-wave correlation: {result_src.test_correlation_s:.3f}")
    print(f"  Inference latency: {result_src.inference_time_ms:.3f} ms")

    # === Comparison ===
    print(f"\n{'=' * 70}")
    print("COMPARISON: Standard vs Source-Conditioned")
    print("=" * 70)
    print(f"{'Metric':<25} {'Standard':<15} {'Source-Cond':<15} {'Improvement':<15}")
    print("-" * 70)

    p_improve = result_src.test_correlation_p - result_std.test_correlation_p
    s_improve = result_src.test_correlation_s - result_std.test_correlation_s

    print(f"{'P-wave correlation':<25} {result_std.test_correlation_p:<15.3f} {result_src.test_correlation_p:<15.3f} {p_improve:+.3f}")
    print(f"{'S-wave correlation':<25} {result_std.test_correlation_s:<15.3f} {result_src.test_correlation_s:<15.3f} {s_improve:+.3f}")
    print(f"{'Inference (ms)':<25} {result_std.inference_time_ms:<15.3f} {result_src.inference_time_ms:<15.3f}")

    if p_improve > 0.1 or s_improve > 0.1:
        print("\n✓ Source conditioning IMPROVES generalization!")
    elif p_improve < -0.1 or s_improve < -0.1:
        print("\n✗ Source conditioning does not help (or hurts)")
    else:
        print("\n~ Source conditioning has minimal effect")

    return result_std, result_src


def main():
    parser = argparse.ArgumentParser(
        description="Compare standard vs source-conditioned PINN"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/source_conditioned_results.json",
        help="Output path for results",
    )
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--n-fourier", type=int, default=64)
    parser.add_argument("--quick", action="store_true", help="Quick test mode")
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    if args.quick:
        args.epochs = 200
        args.hidden_dim = 64
        args.num_layers = 4

    # Device selection
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Run experiment
    result_std, result_src = run_comparison_experiment(
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        n_fourier=args.n_fourier,
        device=device,
    )

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "experiment": "source_conditioned_comparison",
        "config": {
            "epochs": args.epochs,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "n_fourier": args.n_fourier,
        },
        "standard_pinn": {
            "test_correlation_p": result_std.test_correlation_p,
            "test_correlation_s": result_std.test_correlation_s,
            "test_rmse_p": result_std.test_rmse_p,
            "test_rmse_s": result_std.test_rmse_s,
            "inference_time_ms": result_std.inference_time_ms,
            "train_time_s": result_std.train_time_s,
        },
        "source_conditioned_pinn": {
            "test_correlation_p": result_src.test_correlation_p,
            "test_correlation_s": result_src.test_correlation_s,
            "test_rmse_p": result_src.test_rmse_p,
            "test_rmse_s": result_src.test_rmse_s,
            "inference_time_ms": result_src.inference_time_ms,
            "train_time_s": result_src.train_time_s,
        },
        "improvement": {
            "correlation_p": result_src.test_correlation_p - result_std.test_correlation_p,
            "correlation_s": result_src.test_correlation_s - result_std.test_correlation_s,
        },
    }

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
