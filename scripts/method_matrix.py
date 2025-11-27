#!/usr/bin/env python
"""Systematic matrix experiment: all method combinations.

Dimensions to sweep:
1. Target: waveform, PGA, log_PGA, GMPE_residual
2. Architecture: MLP, ResNet, Fourier
3. Loss: MSE, Huber, Physics (monotonic)
4. Features: basic, GMPE-style, with_azimuth
5. Normalization: raw, standardized, log_targets

Run 1000 epochs per combination, report correlation.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from torch.optim import AdamW
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class ExperimentConfig:
    target: str  # waveform, PGA, log_PGA, GMPE_residual
    architecture: str  # MLP, ResNet, Fourier
    loss_fn: str  # MSE, Huber, Physics
    features: str  # basic, gmpe_style, with_azimuth
    normalization: str  # raw, standardized, log_targets


# =============================================================================
# GMPEs
# =============================================================================

def gmpe_as14(M: np.ndarray, r: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Abrahamson-Silva 2014 simplified."""
    a1, a2, a3, a4, a5, a6 = 0.5, 0.9, -0.03, -1.5, -0.003, 0.002
    r_eff = np.sqrt(r**2 + depth**2)
    ln_pga = a1 + a2*M + a3*M**2 + a4*np.log(np.maximum(r_eff, 1.0)) + a5*r_eff + a6*depth
    return np.exp(ln_pga)


# =============================================================================
# Models
# =============================================================================

class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, output_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class ResNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, output_dim: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            ) for _ in range(3)
        ])
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.input_proj(x)
        for block in self.blocks:
            x = x + 0.1 * block(x)
        return self.output(x)


class FourierNet(nn.Module):
    """Fourier feature network."""
    def __init__(self, input_dim: int, hidden_dim: int = 256, output_dim: int = 2, n_freq: int = 32):
        super().__init__()
        self.n_freq = n_freq
        self.B = nn.Parameter(torch.randn(input_dim, n_freq) * 10.0, requires_grad=False)
        fourier_dim = n_freq * 2
        self.net = nn.Sequential(
            nn.Linear(fourier_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        proj = x @ self.B
        fourier = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return self.net(fourier)


def get_model(arch: str, input_dim: int, output_dim: int) -> nn.Module:
    if arch == "MLP":
        return MLP(input_dim, 256, output_dim)
    elif arch == "ResNet":
        return ResNet(input_dim, 256, output_dim)
    elif arch == "Fourier":
        return FourierNet(input_dim, 256, output_dim)
    else:
        raise ValueError(f"Unknown architecture: {arch}")


# =============================================================================
# Loss Functions
# =============================================================================

def mse_loss(pred, true, r=None):
    return F.mse_loss(pred, true)


def huber_loss(pred, true, r=None):
    return F.huber_loss(pred, true, delta=1.0)


def physics_loss(pred, true, r):
    """Physics-informed: penalize PGA increasing with distance."""
    data_loss = F.huber_loss(pred, true, delta=1.0)

    # Monotonicity constraint per output
    physics_loss = 0.0
    for i in range(pred.shape[1]):
        sort_idx = torch.argsort(r)
        pred_sorted = pred[sort_idx, i]
        diff = pred_sorted[1:] - pred_sorted[:-1]
        physics_loss = physics_loss + F.relu(diff).mean()

    return data_loss + 0.1 * physics_loss


def get_loss_fn(name: str):
    if name == "MSE":
        return mse_loss
    elif name == "Huber":
        return huber_loss
    elif name == "Physics":
        return physics_loss
    else:
        raise ValueError(f"Unknown loss: {name}")


# =============================================================================
# Feature Engineering
# =============================================================================

def extract_features(samples: List[Dict], feature_type: str) -> np.ndarray:
    """Extract features based on type."""
    n = len(samples)

    if feature_type == "basic":
        # r, M, depth
        X = np.zeros((n, 3))
        for i, s in enumerate(samples):
            X[i] = [s["r"] / 100, s["M"], s["depth"] / 100]
        return X

    elif feature_type == "gmpe_style":
        # r, log(r), M, depth, M-6, (M-6)^2, M*log(r), exp(-kr)
        X = np.zeros((n, 8))
        for i, s in enumerate(samples):
            M, r, depth = s["M"], s["r"], s["depth"]
            log_r = np.log10(max(r, 1.0))
            X[i] = [
                r / 100, log_r, M, depth / 100,
                M - 6, (M - 6)**2, M * log_r, np.exp(-0.005 * r)
            ]
        return X

    elif feature_type == "with_azimuth":
        # gmpe_style + azimuth
        X = np.zeros((n, 10))
        for i, s in enumerate(samples):
            M, r, depth = s["M"], s["r"], s["depth"]
            log_r = np.log10(max(r, 1.0))
            az = np.radians(s.get("azimuth", 0))
            X[i] = [
                r / 100, log_r, M, depth / 100,
                M - 6, (M - 6)**2, M * log_r, np.exp(-0.005 * r),
                np.sin(az), np.cos(az)
            ]
        return X

    else:
        raise ValueError(f"Unknown feature type: {feature_type}")


def extract_targets(samples: List[Dict], target_type: str,
                    normalization: str) -> Tuple[np.ndarray, Dict]:
    """Extract targets based on type."""
    n = len(samples)
    stats = {}

    if target_type == "waveform":
        # Use a representative time slice (not full waveform)
        # For simplicity, just use PGA as proxy
        y = np.zeros((n, 2))
        for i, s in enumerate(samples):
            y[i] = [s["pga_P"], s["pga_S"]]

    elif target_type == "PGA":
        y = np.zeros((n, 2))
        for i, s in enumerate(samples):
            y[i] = [s["pga_P"], s["pga_S"]]

    elif target_type == "log_PGA":
        y = np.zeros((n, 2))
        for i, s in enumerate(samples):
            y[i] = [np.log10(s["pga_P"] + 1e-15), np.log10(s["pga_S"] + 1e-15)]

    elif target_type == "GMPE_residual":
        y = np.zeros((n, 2))
        for i, s in enumerate(samples):
            gmpe = gmpe_as14(np.array([s["M"]]), np.array([s["r"]]), np.array([s["depth"]]))[0]
            y[i, 0] = np.log10(s["pga_P"] + 1e-15) - np.log10(gmpe + 1e-15)
            y[i, 1] = np.log10(s["pga_S"] + 1e-15) - np.log10(gmpe + 1e-15)

    else:
        raise ValueError(f"Unknown target type: {target_type}")

    # Normalization
    if normalization == "raw":
        pass
    elif normalization == "standardized":
        stats["mean"] = y.mean(axis=0)
        stats["std"] = y.std(axis=0) + 1e-8
        y = (y - stats["mean"]) / stats["std"]
    elif normalization == "log_targets":
        if target_type not in ["log_PGA", "GMPE_residual"]:
            y = np.log10(np.abs(y) + 1e-15)

    return y, stats


# =============================================================================
# Data Loading
# =============================================================================

def load_and_prepare_data(catalog_dir: Path, n_train: int = 40) -> Tuple[List[Dict], List[Dict]]:
    """Load catalog data and split by event."""
    samples = []
    waveform_files = sorted(catalog_dir.glob("wavefield_*.pt"))

    for wf_path in waveform_files[:50]:
        try:
            data = torch.load(wf_path, weights_only=False)
            event_info = data.get("event", {})
            event_id = event_info.get("id", wf_path.stem)
            M = event_info.get("magnitude", 6.0)
            depth = event_info.get("depth_km", 30.0)

            inputs = data["inputs"].numpy()
            outputs = data["outputs"].numpy()
            stations = data.get("stations", [])

            if len(stations) == 0:
                continue

            n_per_station = len(inputs) // len(stations)

            for i, st in enumerate(stations[:20]):
                start_idx = i * n_per_station
                end_idx = start_idx + n_per_station

                if end_idx > len(outputs):
                    continue

                pga_P = np.abs(outputs[start_idx:end_idx, 0]).max()
                pga_S = np.abs(outputs[start_idx:end_idx, 1]).max()

                if pga_P < 1e-15 or pga_S < 1e-15:
                    continue

                samples.append({
                    "event_id": event_id,
                    "M": M,
                    "r": st["distance_km"],
                    "depth": depth,
                    "azimuth": st.get("azimuth_deg", 0),
                    "pga_P": pga_P,
                    "pga_S": pga_S,
                })
        except Exception as e:
            print(f"Error loading {wf_path}: {e}")

    # Split by event
    event_ids = list(set(s["event_id"] for s in samples))
    train_events = set(event_ids[:n_train])

    train_samples = [s for s in samples if s["event_id"] in train_events]
    test_samples = [s for s in samples if s["event_id"] not in train_events]

    return train_samples, test_samples


# =============================================================================
# Training
# =============================================================================

def train_and_evaluate(
    config: ExperimentConfig,
    train_samples: List[Dict],
    test_samples: List[Dict],
    epochs: int = 1000,
    device: str = "cpu",
) -> Dict:
    """Train model with given config and return results."""

    # Extract features
    X_train = extract_features(train_samples, config.features)
    X_test = extract_features(test_samples, config.features)

    # Extract targets
    y_train, stats = extract_targets(train_samples, config.target, config.normalization)
    y_test, _ = extract_targets(test_samples, config.target, config.normalization)

    # Normalize features
    feat_mean = X_train.mean(axis=0)
    feat_std = X_train.std(axis=0) + 1e-8
    X_train = (X_train - feat_mean) / feat_std
    X_test = (X_test - feat_mean) / feat_std

    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32, device=device)

    # Get distances for physics loss
    r_train = torch.tensor([s["r"] for s in train_samples], dtype=torch.float32, device=device)

    # Model
    input_dim = X_train.shape[1]
    output_dim = y_train.shape[1]
    model = get_model(config.architecture, input_dim, output_dim).to(device)

    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = get_loss_fn(config.loss_fn)

    # Train
    model.train()
    for epoch in range(epochs):
        pred = model(X_train_t)
        loss = loss_fn(pred, y_train_t, r_train)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    # Evaluate
    model.eval()
    with torch.no_grad():
        pred_test = model(X_test_t).cpu().numpy()

    y_test_np = y_test

    # Compute correlations
    try:
        r_P = pearsonr(pred_test[:, 0], y_test_np[:, 0])[0]
    except (ValueError, RuntimeError):
        r_P = 0.0

    try:
        r_S = pearsonr(pred_test[:, 1], y_test_np[:, 1])[0]
    except (ValueError, RuntimeError):
        r_S = 0.0

    if np.isnan(r_P):
        r_P = 0.0
    if np.isnan(r_S):
        r_S = 0.0

    return {
        "config": {
            "target": config.target,
            "architecture": config.architecture,
            "loss_fn": config.loss_fn,
            "features": config.features,
            "normalization": config.normalization,
        },
        "r_P": r_P,
        "r_S": r_S,
        "r_avg": (r_P + r_S) / 2,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-dir", type=str, default="data/philippine_catalog")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--n-train", type=int, default=40)
    parser.add_argument("--output", type=str, default="artifacts/method_matrix_results.json")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load data
    print("\nLoading data...")
    catalog_dir = Path(args.catalog_dir)
    train_samples, test_samples = load_and_prepare_data(catalog_dir, args.n_train)
    print(f"Train: {len(train_samples)} samples, Test: {len(test_samples)} samples")

    # Define search space
    targets = ["PGA", "log_PGA", "GMPE_residual"]
    architectures = ["MLP", "ResNet", "Fourier"]
    loss_fns = ["MSE", "Huber", "Physics"]
    features = ["basic", "gmpe_style", "with_azimuth"]
    normalizations = ["raw", "standardized"]

    # Generate all combinations
    combinations = list(itertools.product(targets, architectures, loss_fns, features, normalizations))
    print(f"\nTotal combinations: {len(combinations)}")
    print(f"Estimated time: {len(combinations) * 10 / 60:.1f} minutes @ ~10s each")

    # Run experiments
    print("\n" + "=" * 70)
    print("METHOD MATRIX EXPERIMENT")
    print("=" * 70)

    results = []

    for i, (target, arch, loss, feat, norm) in enumerate(tqdm(combinations, desc="Running")):
        config = ExperimentConfig(
            target=target,
            architecture=arch,
            loss_fn=loss,
            features=feat,
            normalization=norm,
        )

        try:
            result = train_and_evaluate(
                config, train_samples, test_samples,
                epochs=args.epochs, device=device
            )
            results.append(result)
        except Exception as e:
            print(f"\nError with {config}: {e}")
            results.append({
                "config": config.__dict__,
                "r_P": 0.0,
                "r_S": 0.0,
                "r_avg": 0.0,
                "error": str(e),
            })

    # Sort by average correlation
    results.sort(key=lambda x: x["r_avg"], reverse=True)

    # Print top 10
    print("\n" + "=" * 70)
    print("TOP 10 CONFIGURATIONS")
    print("=" * 70)

    for i, r in enumerate(results[:10]):
        c = r["config"]
        print(f"\n{i+1}. r_avg={r['r_avg']:.3f} (r_P={r['r_P']:.3f}, r_S={r['r_S']:.3f})")
        print(f"   Target: {c['target']}, Arch: {c['architecture']}, Loss: {c['loss_fn']}")
        print(f"   Features: {c['features']}, Norm: {c['normalization']}")

    # Print worst 5
    print("\n" + "=" * 70)
    print("BOTTOM 5 CONFIGURATIONS")
    print("=" * 70)

    for i, r in enumerate(results[-5:]):
        c = r["config"]
        print(f"\n{len(results)-4+i}. r_avg={r['r_avg']:.3f} (r_P={r['r_P']:.3f}, r_S={r['r_S']:.3f})")
        print(f"   Target: {c['target']}, Arch: {c['architecture']}, Loss: {c['loss_fn']}")
        print(f"   Features: {c['features']}, Norm: {c['normalization']}")

    # Analysis by dimension
    print("\n" + "=" * 70)
    print("ANALYSIS BY DIMENSION")
    print("=" * 70)

    # By target
    print("\nBy Target:")
    for t in targets:
        avg = np.mean([r["r_avg"] for r in results if r["config"]["target"] == t])
        print(f"  {t}: {avg:.3f}")

    # By architecture
    print("\nBy Architecture:")
    for a in architectures:
        avg = np.mean([r["r_avg"] for r in results if r["config"]["architecture"] == a])
        print(f"  {a}: {avg:.3f}")

    # By loss
    print("\nBy Loss Function:")
    for loss_fn in loss_fns:
        avg = np.mean([r["r_avg"] for r in results if r["config"]["loss_fn"] == loss_fn])
        print(f"  {loss_fn}: {avg:.3f}")

    # By features
    print("\nBy Features:")
    for f in features:
        avg = np.mean([r["r_avg"] for r in results if r["config"]["features"] == f])
        print(f"  {f}: {avg:.3f}")

    # By normalization
    print("\nBy Normalization:")
    for n in normalizations:
        avg = np.mean([r["r_avg"] for r in results if r["config"]["normalization"] == n])
        print(f"  {n}: {avg:.3f}")

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump({
            "n_train": args.n_train,
            "epochs": args.epochs,
            "n_combinations": len(combinations),
            "results": results,
        }, f, indent=2)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
