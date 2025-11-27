#!/usr/bin/env python
"""Architecture sweep for Source-Conditioned PINN latency/capacity trade-off.

Tests different network configurations to find optimal balance between:
- Low inference latency (<1ms for real-time EEW)
- Sufficient capacity to learn source-wavefield relationship
- Good cross-event generalization

Usage:
  python scripts/architecture_sweep.py --catalog-dir data/philippine_catalog
  python scripts/architecture_sweep.py --quick  # Fast test mode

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


REF_LAT = 12.0
REF_LON = 122.0


@dataclass
class ArchitectureConfig:
    """Configuration for a single architecture."""
    name: str
    hidden_dim: int
    num_layers: int
    n_fourier: int
    tapered: bool = False


@dataclass
class ArchitectureResult:
    """Results from architecture evaluation."""
    config: ArchitectureConfig
    n_params: int
    train_time_s: float
    inference_latency_ms: float
    test_correlation_p: float
    test_correlation_s: float
    test_rmse_p: float
    test_rmse_s: float
    final_loss: float


# Architecture configurations to test
ARCHITECTURES = [
    # Tiny models (<10K params) - fastest inference
    ArchitectureConfig("tiny-2x32", hidden_dim=32, num_layers=2, n_fourier=16),
    ArchitectureConfig("tiny-3x32", hidden_dim=32, num_layers=3, n_fourier=32),

    # Small models (10-50K params) - fast inference
    ArchitectureConfig("small-4x64", hidden_dim=64, num_layers=4, n_fourier=32),
    ArchitectureConfig("small-6x64", hidden_dim=64, num_layers=6, n_fourier=64),

    # Medium models (50-200K params) - balanced
    ArchitectureConfig("medium-6x128", hidden_dim=128, num_layers=6, n_fourier=64),
    ArchitectureConfig("medium-8x128", hidden_dim=128, num_layers=8, n_fourier=128),

    # Large models (200K+ params) - maximum capacity
    ArchitectureConfig("large-8x256", hidden_dim=256, num_layers=8, n_fourier=128),
    ArchitectureConfig("large-tapered", hidden_dim=256, num_layers=8, n_fourier=128, tapered=True),

    # Deeper variants - test if depth helps
    ArchitectureConfig("deep-10x128", hidden_dim=128, num_layers=10, n_fourier=64),
    ArchitectureConfig("deep-12x128", hidden_dim=128, num_layers=12, n_fourier=64),
]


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
    """Source-Conditioned PINN with configurable architecture."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 8,
        n_fourier: int = 128,
        tapered: bool = False,
    ):
        super().__init__()

        station_dim = 7
        source_dim = 4
        total_input_dim = station_dim + source_dim

        self.fourier = FourierEmbedding(total_input_dim, n_fourier)
        encoded_dim = total_input_dim + 2 * n_fourier

        # Build layers
        if tapered and num_layers >= 4:
            # Tapered: wide early, narrow late
            ratios = [2.0, 2.0, 1.0, 1.0, 0.5, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25]
            layer_dims = [max(16, int(hidden_dim * ratios[i])) for i in range(num_layers - 1)]
        else:
            layer_dims = [hidden_dim] * (num_layers - 1)

        layers = []
        prev_dim = encoded_dim

        for dim in layer_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.Tanh())
            prev_dim = dim

        layers.append(nn.Linear(prev_dim, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, source_params: torch.Tensor) -> torch.Tensor:
        if source_params.shape[0] == 1 and x.shape[0] > 1:
            source_params = source_params.expand(x.shape[0], -1)
        combined = torch.cat([x, source_params], dim=-1)
        x_enc = self.fourier(combined)
        return self.network(x_enc)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def normalize_source_params(lat: float, lon: float, depth: float, mag: float) -> torch.Tensor:
    """Normalize source parameters."""
    norm_lat = (lat - REF_LAT) / 8.0
    norm_lon = (lon - REF_LON) / 6.0
    norm_depth = (depth - 100.0) / 300.0
    norm_mag = (mag - 6.0) / 1.0
    return torch.tensor([[norm_lat, norm_lon, norm_depth, norm_mag]], dtype=torch.float32)


def load_catalog_data(
    catalog_dir: Path,
    device: torch.device,
    train_ratio: float = 0.8,
    max_samples_per_event: int = 3000,  # Smaller for sweep
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load and split catalog data."""
    catalog_path = catalog_dir / "catalog.json"

    with open(catalog_path) as f:
        catalog = json.load(f)

    event_files = sorted(catalog_dir.glob("wavefield_*.pt"))

    all_events = []
    for event_file in event_files:
        try:
            data = torch.load(event_file, map_location=device, weights_only=False)
            event_info = data.get("event", {})

            inputs = data["inputs"]
            outputs = data["outputs"]

            if len(inputs) > max_samples_per_event:
                indices = torch.randperm(len(inputs))[:max_samples_per_event]
                inputs = inputs[indices]
                outputs = outputs[indices]

            source = normalize_source_params(
                event_info.get("latitude", 12.0),
                event_info.get("longitude", 122.0),
                event_info.get("depth_km", 20.0),
                event_info.get("magnitude", 6.0),
            ).to(device)

            all_events.append({
                "inputs": inputs.to(device),
                "outputs": outputs.to(device),
                "source": source,
                "n_samples": len(inputs),
            })
        except Exception:
            continue

    n_train = int(len(all_events) * train_ratio)
    np.random.shuffle(all_events)

    train_events = all_events[:n_train]
    test_events = all_events[n_train:]

    train_inputs = torch.cat([e["inputs"] for e in train_events], dim=0)
    train_outputs = torch.cat([e["outputs"] for e in train_events], dim=0)
    train_sources = torch.cat([e["source"].expand(e["n_samples"], -1) for e in train_events], dim=0)

    test_inputs = torch.cat([e["inputs"] for e in test_events], dim=0)
    test_outputs = torch.cat([e["outputs"] for e in test_events], dim=0)
    test_sources = torch.cat([e["source"].expand(e["n_samples"], -1) for e in test_events], dim=0)

    return train_inputs, train_outputs, train_sources, test_inputs, test_outputs, test_sources


def train_model(
    model: nn.Module,
    train_inputs: torch.Tensor,
    train_outputs: torch.Tensor,
    train_sources: torch.Tensor,
    epochs: int = 500,
    batch_size: int = 2048,
    lr: float = 1e-3,
) -> float:
    """Train model and return final loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_samples = train_inputs.shape[0]
    n_batches = max(1, n_samples // batch_size)

    model.train()
    final_loss = 0.0

    for epoch in range(epochs):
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

    return final_loss


def evaluate_model(
    model: nn.Module,
    test_inputs: torch.Tensor,
    test_outputs: torch.Tensor,
    test_sources: torch.Tensor,
) -> Dict[str, float]:
    """Evaluate model on test data."""
    model.eval()

    with torch.no_grad():
        predictions = model(test_inputs, test_sources)

    pred_np = predictions.cpu().numpy()
    true_np = test_outputs.cpu().numpy()

    corr_p = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
    corr_s = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]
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
    n_iterations: int = 1000,
) -> float:
    """Benchmark inference latency."""
    model.eval()
    single_input = test_inputs[:1]
    single_source = test_sources[:1]

    # Warmup
    with torch.no_grad():
        for _ in range(100):
            _ = model(single_input, single_source)

    # Benchmark
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_iterations):
            _ = model(single_input, single_source)
    elapsed = time.perf_counter() - start

    return (elapsed / n_iterations) * 1000  # ms


def run_architecture_sweep(
    catalog_dir: str = "data/philippine_catalog",
    epochs: int = 500,
    device: Optional[torch.device] = None,
    architectures: Optional[List[ArchitectureConfig]] = None,
) -> List[ArchitectureResult]:
    """Run sweep across architectures."""

    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    if architectures is None:
        architectures = ARCHITECTURES

    print("=" * 70)
    print("ARCHITECTURE SWEEP: Source-Conditioned PINN")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print(f"Testing {len(architectures)} architectures")
    print("=" * 70)

    # Load data once
    catalog_path = Path(catalog_dir)
    print("\nLoading data...")
    (
        train_inputs, train_outputs, train_sources,
        test_inputs, test_outputs, test_sources,
    ) = load_catalog_data(catalog_path, device)

    print(f"Training samples: {len(train_inputs)}")
    print(f"Test samples: {len(test_inputs)}")

    results = []

    for i, config in enumerate(architectures):
        print(f"\n{'=' * 70}")
        print(f"[{i+1}/{len(architectures)}] Testing: {config.name}")
        print(f"  hidden_dim={config.hidden_dim}, layers={config.num_layers}, fourier={config.n_fourier}")
        print("=" * 70)

        # Create model
        model = SourceConditionedPINN(
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            n_fourier=config.n_fourier,
            tapered=config.tapered,
        ).to(device)

        n_params = count_parameters(model)
        print(f"  Parameters: {n_params:,}")

        # Train
        start_time = time.time()
        final_loss = train_model(
            model, train_inputs, train_outputs, train_sources,
            epochs=epochs
        )
        train_time = time.time() - start_time

        # Evaluate
        metrics = evaluate_model(model, test_inputs, test_outputs, test_sources)
        latency = benchmark_inference(model, test_inputs, test_sources)

        result = ArchitectureResult(
            config=config,
            n_params=n_params,
            train_time_s=train_time,
            inference_latency_ms=latency,
            test_correlation_p=metrics["correlation_p"],
            test_correlation_s=metrics["correlation_s"],
            test_rmse_p=metrics["rmse_p"],
            test_rmse_s=metrics["rmse_s"],
            final_loss=final_loss,
        )
        results.append(result)

        print("\n  Results:")
        print(f"    P-wave correlation: {metrics['correlation_p']:.3f}")
        print(f"    S-wave correlation: {metrics['correlation_s']:.3f}")
        print(f"    Inference latency: {latency:.3f} ms")
        print(f"    Train time: {train_time:.1f} s")

    return results


def print_summary(results: List[ArchitectureResult]):
    """Print summary table."""
    print("\n" + "=" * 90)
    print("ARCHITECTURE SWEEP SUMMARY")
    print("=" * 90)
    print(f"{'Name':<20} {'Params':>10} {'Latency':>10} {'Corr_P':>10} {'Corr_S':>10} {'Train':>10}")
    print("-" * 90)

    for r in results:
        print(f"{r.config.name:<20} {r.n_params:>10,} {r.inference_latency_ms:>9.3f}ms {r.test_correlation_p:>10.3f} {r.test_correlation_s:>10.3f} {r.train_time_s:>9.1f}s")

    # Find best
    best_corr = max(results, key=lambda r: r.test_correlation_s)
    fastest = min(results, key=lambda r: r.inference_latency_ms)
    best_balanced = max(results, key=lambda r: r.test_correlation_s / max(r.inference_latency_ms, 0.1))

    print("\n" + "=" * 90)
    print("RECOMMENDATIONS:")
    print(f"  Best S-wave correlation: {best_corr.config.name} (r={best_corr.test_correlation_s:.3f}, {best_corr.inference_latency_ms:.3f}ms)")
    print(f"  Fastest inference: {fastest.config.name} ({fastest.inference_latency_ms:.3f}ms, r={fastest.test_correlation_s:.3f})")
    print(f"  Best balanced: {best_balanced.config.name} (r={best_balanced.test_correlation_s:.3f}, {best_balanced.inference_latency_ms:.3f}ms)")
    print("=" * 90)


def main():
    parser = argparse.ArgumentParser(description="Architecture sweep for source-conditioned PINN")
    parser.add_argument("--output", type=str, default="artifacts/architecture_sweep_results.json")
    parser.add_argument("--catalog-dir", type=str, default="data/philippine_catalog")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--quick", action="store_true", help="Quick test with fewer architectures")
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    if args.quick:
        architectures = [
            ArchitectureConfig("small-4x64", hidden_dim=64, num_layers=4, n_fourier=32),
            ArchitectureConfig("medium-6x128", hidden_dim=128, num_layers=6, n_fourier=64),
            ArchitectureConfig("large-8x256", hidden_dim=256, num_layers=8, n_fourier=128),
        ]
        args.epochs = 200
    else:
        architectures = None

    device = None
    if args.device:
        device = torch.device(args.device)

    results = run_architecture_sweep(
        catalog_dir=args.catalog_dir,
        epochs=args.epochs,
        device=device,
        architectures=architectures,
    )

    print_summary(results)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "sweep": "architecture_comparison",
        "epochs": args.epochs,
        "results": [
            {
                "name": r.config.name,
                "hidden_dim": r.config.hidden_dim,
                "num_layers": r.config.num_layers,
                "n_fourier": r.config.n_fourier,
                "tapered": r.config.tapered,
                "n_params": r.n_params,
                "train_time_s": r.train_time_s,
                "inference_latency_ms": r.inference_latency_ms,
                "test_correlation_p": r.test_correlation_p,
                "test_correlation_s": r.test_correlation_s,
                "test_rmse_p": r.test_rmse_p,
                "test_rmse_s": r.test_rmse_s,
                "final_loss": r.final_loss,
            }
            for r in results
        ]
    }

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
