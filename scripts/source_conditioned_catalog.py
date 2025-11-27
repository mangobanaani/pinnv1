#!/usr/bin/env python
"""Source-Conditioned PINN trained on diverse Philippine earthquake catalog.

This script trains a source-conditioned PINN on ~50 earthquakes to test whether
diverse training data enables generalization across events.

Hypothesis: Source-conditioning failed with 2 training events because the network
couldn't learn source-wavefield relationships from such limited diversity.
With 40+ training events spanning diverse sources (location, depth, magnitude),
the network should learn general physics: f(station, source) → wavefield.

Usage:
  python scripts/source_conditioned_catalog.py --output artifacts/catalog_results.json
  python scripts/source_conditioned_catalog.py --quick  # Fast test mode

Authors: PINN seismic inversion study
Date: 2025-11-25
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import trange

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# Reference point for coordinate normalization
REF_LAT = 12.0  # Center of Philippines
REF_LON = 122.0


@dataclass
class CatalogResults:
    """Results from catalog-trained source-conditioned PINN."""
    n_train_events: int
    n_test_events: int
    n_train_samples: int
    n_test_samples: int
    test_correlation_p: float  # P-wave correlation
    test_correlation_s: float  # S-wave correlation
    test_rmse_p: float  # P-wave RMSE
    test_rmse_s: float  # S-wave RMSE
    inference_time_ms: float
    train_time_s: float
    source_diversity: Dict[str, float]


class FourierEmbedding(nn.Module):
    """Fourier feature embedding."""

    def __init__(self, input_dim: int, n_frequencies: int = 64, sigma: float = 10.0):
        super().__init__()
        self.n_frequencies = n_frequencies
        B = torch.randn(input_dim, n_frequencies) * sigma
        self.register_buffer("B", B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = x @ self.B
        return torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)


class SourceConditionedPINN(nn.Module):
    """Source-Conditioned PINN for cross-event generalization.

    Input: (x, y, z, t, station_id, component, distance) + (src_lat, src_lon, src_depth, magnitude)
    Output: u - single displacement output

    Architecture based on literature recommendations:
    - 8+ layers for complex wavefields
    - Tapered design: wider early layers (512→256→128)
    - Adaptive tanh activation
    - Fourier features for high-frequency content
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 8,
        n_fourier: int = 128,
        tapered: bool = True,
        output_dim: int = 1,  # Single output for displacement
    ):
        super().__init__()

        station_dim = 7
        source_dim = 4
        total_input_dim = station_dim + source_dim

        self.fourier = FourierEmbedding(total_input_dim, n_fourier)
        encoded_dim = total_input_dim + 2 * n_fourier

        # Tapered architecture: wide early, narrow late (literature optimal)
        if tapered:
            layer_dims = [512, 512, 256, 256, 128, 128, 64, 64][:num_layers-1]
        else:
            layer_dims = [hidden_dim] * (num_layers - 1)

        layers = []
        prev_dim = encoded_dim

        for dim in layer_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.Tanh())
            prev_dim = dim

        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, source_params: torch.Tensor) -> torch.Tensor:
        if source_params.shape[0] == 1 and x.shape[0] > 1:
            source_params = source_params.expand(x.shape[0], -1)
        combined = torch.cat([x, source_params], dim=-1)
        x_enc = self.fourier(combined)
        return self.network(x_enc)


def normalize_source_params(lat: float, lon: float, depth: float, mag: float) -> torch.Tensor:
    """Normalize source parameters to ~[-1, 1] range."""
    norm_lat = (lat - REF_LAT) / 8.0  # Philippines spans ~16 degrees
    norm_lon = (lon - REF_LON) / 6.0  # ~12 degrees
    norm_depth = (depth - 100.0) / 300.0  # 0-600 km range
    norm_mag = (mag - 6.0) / 1.0  # M5.5-7.5 range
    return torch.tensor([[norm_lat, norm_lon, norm_depth, norm_mag]], dtype=torch.float32)


def load_catalog_data(
    catalog_dir: Path,
    device: torch.device,
    train_ratio: float = 0.8,
    max_samples_per_event: int = 5000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[Dict], List[Dict]]:
    """Load and split catalog data into train/test.

    Returns:
        train_inputs, train_outputs, train_sources,
        test_inputs, test_outputs, test_sources,
        train_events_meta, test_events_meta
    """
    catalog_path = catalog_dir / "catalog.json"
    if not catalog_path.exists():
        raise FileNotFoundError(f"Catalog not found: {catalog_path}")

    with open(catalog_path) as f:
        catalog = json.load(f)

    # Find all downloaded files
    event_files = sorted(catalog_dir.glob("wavefield_*.pt"))
    print(f"Found {len(event_files)} downloaded event files")

    if len(event_files) < 5:
        raise ValueError(f"Need at least 5 events, found {len(event_files)}")

    # Load all events
    all_events = []
    for event_file in event_files:
        try:
            data = torch.load(event_file, map_location=device, weights_only=False)
            event_info = data.get("event", {})

            # Subsample if needed
            inputs = data["inputs"]
            outputs = data["outputs"]

            # Use both P-wave (col 0) and S-wave (col 1) outputs
            if outputs.shape[1] > 2:
                outputs = outputs[:, 0:2]  # Keep P and S wave columns

            if len(inputs) > max_samples_per_event:
                indices = torch.randperm(len(inputs))[:max_samples_per_event]
                inputs = inputs[indices]
                outputs = outputs[indices]

            # Get source parameters
            source = normalize_source_params(
                event_info.get("latitude", 12.0),
                event_info.get("longitude", 122.0),
                event_info.get("depth_km", 20.0),
                event_info.get("magnitude", 6.0),
            ).to(device)

            all_events.append({
                "file": event_file.name,
                "inputs": inputs.to(device),
                "outputs": outputs.to(device),
                "source": source,
                "event_info": event_info,
                "n_samples": len(inputs),
            })

        except Exception as e:
            print(f"  Failed to load {event_file.name}: {e}")

    # === CRITICAL: Normalize outputs across all events ===
    # Compute global statistics from all data
    all_outputs_list = [e["outputs"] for e in all_events]
    all_outputs_cat = torch.cat(all_outputs_list, dim=0)

    output_mean = all_outputs_cat.mean(dim=0, keepdim=True)
    output_std = all_outputs_cat.std(dim=0, keepdim=True)
    output_std = torch.clamp(output_std, min=1e-8)  # Prevent division by zero

    print("\nOutput normalization:")
    print(f"  Raw output range: [{all_outputs_cat.min():.2e}, {all_outputs_cat.max():.2e}]")
    print(f"  Raw output std: {all_outputs_cat.std():.2e}")
    print(f"  Normalizing with mean={output_mean.squeeze().tolist()}, std={output_std.squeeze().tolist()}")

    # Normalize all outputs
    for event in all_events:
        event["outputs"] = (event["outputs"] - output_mean) / output_std

    # Also normalize inputs (standardize)
    all_inputs_list = [e["inputs"] for e in all_events]
    all_inputs_cat = torch.cat(all_inputs_list, dim=0)

    input_mean = all_inputs_cat.mean(dim=0, keepdim=True)
    input_std = all_inputs_cat.std(dim=0, keepdim=True)
    input_std = torch.clamp(input_std, min=1e-8)

    print("\nInput normalization:")
    print(f"  Raw input range: [{all_inputs_cat.min():.2f}, {all_inputs_cat.max():.2f}]")
    print("  Normalizing inputs to ~N(0,1)")

    for event in all_events:
        event["inputs"] = (event["inputs"] - input_mean) / input_std

    # Verify normalization
    test_out = torch.cat([e["outputs"] for e in all_events], dim=0)
    print(f"\nNormalized output range: [{test_out.min():.2f}, {test_out.max():.2f}]")
    print(f"Normalized output std: {test_out.std():.2f}")

    print(f"\nSuccessfully loaded {len(all_events)} events")

    # Split into train/test
    n_train = int(len(all_events) * train_ratio)
    n_test = len(all_events) - n_train

    # Shuffle events
    np.random.shuffle(all_events)

    train_events = all_events[:n_train]
    test_events = all_events[n_train:]

    print(f"Train events: {n_train}, Test events: {n_test}")

    # Combine data
    train_inputs = torch.cat([e["inputs"] for e in train_events], dim=0)
    train_outputs = torch.cat([e["outputs"] for e in train_events], dim=0)
    train_sources = torch.cat([
        e["source"].expand(e["n_samples"], -1) for e in train_events
    ], dim=0)

    test_inputs = torch.cat([e["inputs"] for e in test_events], dim=0)
    test_outputs = torch.cat([e["outputs"] for e in test_events], dim=0)
    test_sources = torch.cat([
        e["source"].expand(e["n_samples"], -1) for e in test_events
    ], dim=0)

    train_meta = [e["event_info"] for e in train_events]
    test_meta = [e["event_info"] for e in test_events]

    return (
        train_inputs, train_outputs, train_sources,
        test_inputs, test_outputs, test_sources,
        train_meta, test_meta,
    )


def compute_source_diversity(events: List[Dict]) -> Dict[str, float]:
    """Compute diversity metrics for source parameters."""
    lats = [e.get("latitude", 12.0) for e in events]
    lons = [e.get("longitude", 122.0) for e in events]
    depths = [e.get("depth_km", 20.0) for e in events]
    mags = [e.get("magnitude", 6.0) for e in events]

    return {
        "latitude_range": max(lats) - min(lats),
        "longitude_range": max(lons) - min(lons),
        "depth_range": max(depths) - min(depths),
        "magnitude_range": max(mags) - min(mags),
        "latitude_std": float(np.std(lats)),
        "longitude_std": float(np.std(lons)),
        "depth_std": float(np.std(depths)),
        "magnitude_std": float(np.std(mags)),
    }


def train_model(
    model: nn.Module,
    train_inputs: torch.Tensor,
    train_outputs: torch.Tensor,
    train_sources: torch.Tensor,
    epochs: int = 1000,
    batch_size: int = 2048,
    lr: float = 1e-3,
    verbose: bool = True,
) -> float:
    """Train source-conditioned PINN."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_samples = train_inputs.shape[0]
    n_batches = max(1, n_samples // batch_size)

    model.train()
    final_loss = 0.0

    iterator = trange(epochs, desc="Training", disable=not verbose)
    for epoch in iterator:
        epoch_loss = 0.0
        perm = torch.randperm(n_samples)

        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min(start_idx + batch_size, n_samples)

            batch_idx = perm[start_idx:end_idx]
            batch_inputs = train_inputs[batch_idx]
            batch_outputs = train_outputs[batch_idx]
            batch_sources = train_sources[batch_idx]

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
) -> Dict[str, float]:
    """Evaluate model on test data with separate P and S wave metrics."""
    model.eval()

    with torch.no_grad():
        predictions = model(test_inputs, test_sources)

    pred_np = predictions.cpu().numpy()
    true_np = test_outputs.cpu().numpy()

    # Compute correlations for P-wave and S-wave separately
    results = {}

    if pred_np.shape[1] >= 2:
        # P-wave (column 0)
        p_pred = pred_np[:, 0]
        p_true = true_np[:, 0]
        p_corr = np.corrcoef(p_pred, p_true)[0, 1]
        p_rmse = np.sqrt(np.mean((p_pred - p_true) ** 2))

        # S-wave (column 1)
        s_pred = pred_np[:, 1]
        s_true = true_np[:, 1]
        s_corr = np.corrcoef(s_pred, s_true)[0, 1]
        s_rmse = np.sqrt(np.mean((s_pred - s_true) ** 2))

        results["correlation_p"] = float(p_corr) if not np.isnan(p_corr) else 0.0
        results["correlation_s"] = float(s_corr) if not np.isnan(s_corr) else 0.0
        results["rmse_p"] = float(p_rmse)
        results["rmse_s"] = float(s_rmse)
    else:
        # Single output fallback
        pred_flat = pred_np.flatten()
        true_flat = true_np.flatten()
        corr = np.corrcoef(pred_flat, true_flat)[0, 1]
        rmse = np.sqrt(np.mean((pred_flat - true_flat) ** 2))
        results["correlation"] = float(corr) if not np.isnan(corr) else 0.0
        results["rmse"] = float(rmse)

    return results


def benchmark_inference(
    model: nn.Module,
    test_inputs: torch.Tensor,
    test_sources: torch.Tensor,
    n_iterations: int = 100,
) -> float:
    """Benchmark inference latency."""
    model.eval()
    single_input = test_inputs[:1]
    single_source = test_sources[:1]

    with torch.no_grad():
        for _ in range(10):
            _ = model(single_input, single_source)

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_iterations):
            _ = model(single_input, single_source)
    elapsed = time.perf_counter() - start

    return (elapsed / n_iterations) * 1000


def run_catalog_experiment(
    catalog_dir: str = "data/philippine_catalog",
    epochs: int = 1000,
    hidden_dim: int = 256,
    num_layers: int = 8,
    n_fourier: int = 64,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> CatalogResults:
    """Run source-conditioned experiment on diverse catalog."""

    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    print("=" * 70)
    print("SOURCE-CONDITIONED PINN - DIVERSE CATALOG TRAINING")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print("=" * 70)

    # Load data
    catalog_path = Path(catalog_dir)
    (
        train_inputs, train_outputs, train_sources,
        test_inputs, test_outputs, test_sources,
        train_meta, test_meta,
    ) = load_catalog_data(catalog_path, device)

    print(f"\nTraining samples: {len(train_inputs)}")
    print(f"Test samples: {len(test_inputs)}")

    # Compute source diversity
    source_diversity = compute_source_diversity(train_meta)
    print("\nSource diversity (training):")
    for k, v in source_diversity.items():
        print(f"  {k}: {v:.2f}")

    # Train model
    print(f"\n{'=' * 70}")
    print("TRAINING SOURCE-CONDITIONED PINN")
    print("=" * 70)

    model = SourceConditionedPINN(hidden_dim, num_layers, n_fourier, output_dim=2).to(device)

    start_time = time.time()
    train_model(
        model, train_inputs, train_outputs, train_sources,
        epochs=epochs, verbose=verbose
    )
    train_time = time.time() - start_time

    # Evaluate
    print(f"\n{'=' * 70}")
    print("EVALUATION ON HELD-OUT EVENTS")
    print("=" * 70)

    metrics = evaluate_model(model, test_inputs, test_outputs, test_sources)
    latency = benchmark_inference(model, test_inputs, test_sources)

    print(f"\nTest Events ({len(test_meta)}):")
    for event in test_meta[:5]:
        print(f"  M{event.get('magnitude', '?'):.1f} - {event.get('region', 'Unknown')[:40]}")

    # Get P/S wave metrics
    corr_p = metrics.get("correlation_p", metrics.get("correlation", 0.0))
    corr_s = metrics.get("correlation_s", 0.0)
    rmse_p = metrics.get("rmse_p", metrics.get("rmse", 0.0))
    rmse_s = metrics.get("rmse_s", 0.0)

    print("\nResults:")
    print(f"  P-wave correlation: {corr_p:.3f}")
    print(f"  S-wave correlation: {corr_s:.3f}")
    print(f"  P-wave RMSE: {rmse_p:.4f}")
    print(f"  S-wave RMSE: {rmse_s:.4f}")
    print(f"  Inference latency: {latency:.3f} ms")
    print(f"  Training time: {train_time:.1f} s")

    # Assessment based on average correlation
    avg_corr = (corr_p + corr_s) / 2
    print(f"\n{'=' * 70}")
    if avg_corr > 0.5:
        print("SUCCESS - Source conditioning generalizes with diverse data!")
    elif avg_corr > 0.3:
        print("MODERATE - Some generalization, could improve with more data/epochs")
    else:
        print("POOR - Source conditioning insufficient for cross-event generalization")
    print("=" * 70)

    return CatalogResults(
        n_train_events=len(train_meta),
        n_test_events=len(test_meta),
        n_train_samples=len(train_inputs),
        n_test_samples=len(test_inputs),
        test_correlation_p=corr_p,
        test_correlation_s=corr_s,
        test_rmse_p=rmse_p,
        test_rmse_s=rmse_s,
        inference_time_ms=latency,
        train_time_s=train_time,
        source_diversity=source_diversity,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Source-conditioned PINN trained on diverse catalog"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/catalog_results.json",
        help="Output path for results",
    )
    parser.add_argument(
        "--catalog-dir",
        type=str,
        default="data/philippine_catalog",
        help="Path to catalog directory",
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

    device = None
    if args.device:
        device = torch.device(args.device)

    results = run_catalog_experiment(
        catalog_dir=args.catalog_dir,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        n_fourier=args.n_fourier,
        device=device,
    )

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(asdict(results), f, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
