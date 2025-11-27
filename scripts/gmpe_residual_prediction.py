#!/usr/bin/env python
"""GMPE-Residual prediction: Neural network predicts residuals from GMPEs.

Key insight from intensity_prediction.py experiments:
- GMPEs achieve r=0.83-0.93 correlation
- Neural networks from scratch achieve r=-0.11 (worse than random)
- Solution: Use GMPE as baseline, predict residuals (what GMPE gets wrong)

This is the standard approach in ground motion modeling literature:
    PGA_predicted = PGA_GMPE + delta(features)

The NN only learns what the GMPE misses:
- Site effects (Vs30, basin depth)
- Path effects (regional Q, directivity)
- Source effects (stress drop, rupture complexity)

Usage:
    python scripts/gmpe_residual_prediction.py --epochs 2000 --n-train 40
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import trange

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# =============================================================================
# GMPE Baselines
# =============================================================================

def gmpe_boore_atkinson_2008(M: np.ndarray, r: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Boore-Atkinson 2008 GMPE (simplified)."""
    c1 = -1.5
    c2 = 0.8
    c3 = -0.05
    c4 = -1.2
    c5 = -0.005
    log_pga = c1 + c2 * (M - 6) + c3 * (M - 6)**2 + c4 * np.log10(np.maximum(r, 1.0)) + c5 * r
    return 10**log_pga


def gmpe_abrahamson_silva_2014(M: np.ndarray, r: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Abrahamson-Silva 2014 NGA-West2 GMPE (simplified)."""
    a1 = 0.5
    a2 = 0.9
    a3 = -0.03
    a4 = -1.5
    a5 = -0.003
    a6 = 0.002
    r_eff = np.sqrt(r**2 + depth**2)
    ln_pga = a1 + a2 * M + a3 * M**2 + a4 * np.log(np.maximum(r_eff, 1.0)) + a5 * r_eff + a6 * depth
    return np.exp(ln_pga)


# =============================================================================
# Residual Network
# =============================================================================

class ResidualPredictor(nn.Module):
    """Neural network for predicting GMPE residuals.

    Input features:
    - Standard GMPE inputs (M, r, depth)
    - Additional features that GMPEs don't capture:
      - Station azimuth (directivity effects)
      - Station component correlations (site effects proxy)
      - Regional features (if available)
    """

    def __init__(
        self,
        input_dim: int = 10,
        hidden_dim: int = 128,
        n_layers: int = 3,
        output_dim: int = 2,  # Residuals for PGA_P, PGA_S
        dropout: float = 0.1,
    ):
        super().__init__()

        layers = [nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(n_layers - 1):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.net = nn.Sequential(*layers)

        # Initialize last layer to zero (start with GMPE prediction)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        n_params = sum(p.numel() for p in self.parameters())
        print(f"  ResidualPredictor params: {n_params:,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# Data Loading
# =============================================================================

def load_catalog_events(catalog_dir: Path, limit: int = 50) -> List[Dict]:
    """Load Philippine catalog events."""
    events = []
    waveform_files = sorted(catalog_dir.glob("wavefield_*.pt"))

    for wf_path in waveform_files[:limit]:
        try:
            data = torch.load(wf_path, weights_only=False)
            event_info = data.get("event", {})

            events.append({
                "event_id": event_info.get("id", wf_path.stem.replace("wavefield_", "")),
                "inputs": data["inputs"],
                "outputs": data["outputs"],
                "stations": data.get("stations", []),
                "magnitude": event_info.get("magnitude", 6.0),
                "depth": event_info.get("depth_km", 30.0),
            })
        except Exception as e:
            print(f"Error loading {wf_path}: {e}")

    return events


def prepare_samples(events: List[Dict]) -> List[Dict]:
    """Extract samples from events with GMPE predictions.

    Data format:
    - inputs: (n_samples, 7) - columns are x_rel, y_rel, z_rel, t_rel, ?, ?, distance_km
    - outputs: (n_samples, 2) - columns are u_P, u_S
    - stations: list of dicts with distance_km, azimuth_deg, etc.
    """
    samples = []

    for evt in events:
        M = evt["magnitude"]
        depth = evt["depth"]
        inputs = evt["inputs"].numpy() if isinstance(evt["inputs"], torch.Tensor) else evt["inputs"]
        outputs = evt["outputs"].numpy() if isinstance(evt["outputs"], torch.Tensor) else evt["outputs"]
        stations = evt["stations"]

        if len(stations) == 0:
            continue

        # Group by station using distance (last column of inputs)
        # Each station has multiple time samples
        unique_distances = []
        for st in stations:
            unique_distances.append(st["distance_km"])

        # For each station, compute PGA
        n_per_station = len(inputs) // len(stations) if len(stations) > 0 else 0

        for i, st in enumerate(stations):
            if i >= 20:  # Max 20 stations per event
                break

            r = st["distance_km"]
            azimuth = st.get("azimuth_deg", 0)

            # Get waveform segment for this station
            start_idx = i * n_per_station
            end_idx = start_idx + n_per_station

            if end_idx > len(outputs):
                continue

            u_P = outputs[start_idx:end_idx, 0]
            u_S = outputs[start_idx:end_idx, 1]

            # Compute PGA
            pga_P = np.abs(u_P).max()
            pga_S = np.abs(u_S).max()

            if pga_P < 1e-15 or pga_S < 1e-15:
                continue

            # GMPE predictions
            gmpe_P = gmpe_abrahamson_silva_2014(np.array([M]), np.array([r]), np.array([depth]))[0]
            gmpe_S = gmpe_abrahamson_silva_2014(np.array([M]), np.array([r]), np.array([depth]))[0]

            # Residuals (in log space for better behavior)
            residual_P = np.log10(pga_P + 1e-15) - np.log10(gmpe_P + 1e-15)
            residual_S = np.log10(pga_S + 1e-15) - np.log10(gmpe_S + 1e-15)

            samples.append({
                "event_id": evt["event_id"],
                "M": M,
                "r": r,
                "depth": depth,
                "azimuth": azimuth,
                "log_r": np.log10(max(r, 1.0)),
                "pga_P": pga_P,
                "pga_S": pga_S,
                "gmpe_P": gmpe_P,
                "gmpe_S": gmpe_S,
                "residual_P": residual_P,
                "residual_S": residual_S,
            })

    return samples


def build_features(samples: List[Dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build feature matrix and targets."""
    n = len(samples)

    # Features: M, r, log(r), depth, M-6, (M-6)^2, M*log(r), exp(-0.005r), azimuth_sin, azimuth_cos
    X = np.zeros((n, 10))
    y_residual = np.zeros((n, 2))  # Residuals
    y_true = np.zeros((n, 2))  # True PGA values

    for i, s in enumerate(samples):
        M = s["M"]
        r = s["r"]
        depth = s["depth"]
        azimuth = s.get("azimuth", 0)
        azimuth_rad = np.radians(azimuth)

        X[i] = [
            M,
            r / 100,  # Normalize
            np.log10(max(r, 1.0)),
            depth / 100,
            M - 6,
            (M - 6)**2,
            M * np.log10(max(r, 1.0)),
            np.exp(-0.005 * r),
            np.sin(azimuth_rad),  # Directivity effects
            np.cos(azimuth_rad),
        ]

        y_residual[i] = [s["residual_P"], s["residual_S"]]
        y_true[i] = [s["pga_P"], s["pga_S"]]

    return X, y_residual, y_true


# =============================================================================
# Training
# =============================================================================

def train_residual_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 2000,
    lr: float = 1e-3,
    device: str = "cpu",
) -> Tuple[ResidualPredictor, Dict]:
    """Train residual prediction model."""

    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32, device=device)

    # Model
    model = ResidualPredictor(input_dim=10, hidden_dim=128, n_layers=3, output_dim=2).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=500, T_mult=2)

    best_test_loss = float("inf")
    best_state = None
    history = {"train_loss": [], "test_loss": []}

    pbar = trange(epochs, desc="Training")
    for epoch in pbar:
        # Train
        model.train()
        pred = model(X_train_t)
        loss = F.huber_loss(pred, y_train_t, delta=1.0)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Eval
        if epoch % 100 == 0:
            model.eval()
            with torch.no_grad():
                test_pred = model(X_test_t)
                test_loss = F.mse_loss(test_pred, y_test_t).item()

            history["train_loss"].append(loss.item())
            history["test_loss"].append(test_loss)

            if test_loss < best_test_loss:
                best_test_loss = test_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            pbar.set_postfix(train=f"{loss.item():.4f}", test=f"{test_loss:.4f}", best=f"{best_test_loss:.4f}")

    # Load best
    if best_state:
        model.load_state_dict(best_state)

    return model, history


def evaluate_model(
    model: ResidualPredictor,
    X_test: np.ndarray,
    y_residual_test: np.ndarray,
    samples_test: List[Dict],
    device: str = "cpu",
) -> Dict:
    """Evaluate model: GMPE + residual vs true."""
    model.eval()

    X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)

    with torch.no_grad():
        residual_pred = model(X_test_t).cpu().numpy()

    # Get GMPE predictions and true values
    gmpe_P = np.array([s["gmpe_P"] for s in samples_test])
    gmpe_S = np.array([s["gmpe_S"] for s in samples_test])
    true_P = np.array([s["pga_P"] for s in samples_test])
    true_S = np.array([s["pga_S"] for s in samples_test])

    # GMPE + residual predictions (in log space, convert back)
    log_gmpe_P = np.log10(gmpe_P + 1e-10)
    log_gmpe_S = np.log10(gmpe_S + 1e-10)

    log_pred_P = log_gmpe_P + residual_pred[:, 0]
    log_pred_S = log_gmpe_S + residual_pred[:, 1]

    pred_P = 10**log_pred_P
    pred_S = 10**log_pred_S

    # Correlations
    r_gmpe_P = pearsonr(gmpe_P, true_P)[0]
    r_gmpe_S = pearsonr(gmpe_S, true_S)[0]
    r_combined_P = pearsonr(pred_P, true_P)[0]
    r_combined_S = pearsonr(pred_S, true_S)[0]

    # RMSE in log space
    rmse_gmpe_P = np.sqrt(np.mean((np.log10(gmpe_P + 1e-10) - np.log10(true_P + 1e-10))**2))
    rmse_gmpe_S = np.sqrt(np.mean((np.log10(gmpe_S + 1e-10) - np.log10(true_S + 1e-10))**2))
    rmse_combined_P = np.sqrt(np.mean((log_pred_P - np.log10(true_P + 1e-10))**2))
    rmse_combined_S = np.sqrt(np.mean((log_pred_S - np.log10(true_S + 1e-10))**2))

    return {
        "gmpe_only": {
            "r_P": r_gmpe_P,
            "r_S": r_gmpe_S,
            "rmse_P": rmse_gmpe_P,
            "rmse_S": rmse_gmpe_S,
        },
        "gmpe_plus_residual": {
            "r_P": r_combined_P,
            "r_S": r_combined_S,
            "rmse_P": rmse_combined_P,
            "rmse_S": rmse_combined_S,
        },
        "improvement": {
            "delta_r_P": r_combined_P - r_gmpe_P,
            "delta_r_S": r_combined_S - r_gmpe_S,
            "delta_rmse_P": rmse_gmpe_P - rmse_combined_P,  # Positive = improvement
            "delta_rmse_S": rmse_gmpe_S - rmse_combined_S,
        }
    }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-dir", type=str, default="data/philippine_catalog")
    parser.add_argument("--n-train", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--output", type=str, default="artifacts/gmpe_residual_results.json")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load data
    print("\n" + "=" * 70)
    print("GMPE-RESIDUAL PREDICTION")
    print("=" * 70)

    catalog_dir = Path(args.catalog_dir)
    events = load_catalog_events(catalog_dir, limit=50)
    print(f"Loaded {len(events)} events")

    # Prepare samples
    samples = prepare_samples(events)
    print(f"Total samples: {len(samples)}")

    # Split by event
    event_ids = list(set(s["event_id"] for s in samples))
    train_events = event_ids[:args.n_train]
    test_events = event_ids[args.n_train:]

    samples_train = [s for s in samples if s["event_id"] in train_events]
    samples_test = [s for s in samples if s["event_id"] in test_events]

    print(f"Train: {len(samples_train)} samples from {len(train_events)} events")
    print(f"Test: {len(samples_test)} samples from {len(test_events)} events")

    if len(samples_test) < 10:
        print("ERROR: Not enough test samples")
        return

    # Build features
    X_train, y_train, _ = build_features(samples_train)
    X_test, y_test, _ = build_features(samples_test)

    # Normalize features
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    # Train model
    print("\n" + "=" * 70)
    print("TRAINING RESIDUAL PREDICTOR")
    print("=" * 70)

    model, history = train_residual_model(
        X_train, y_train, X_test, y_test,
        epochs=args.epochs,
        device=device,
    )

    # Evaluate
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    results = evaluate_model(model, X_test, y_test, samples_test, device)

    print("\nGMPE Only (Abrahamson-Silva 2014):")
    print(f"  PGA_P: r={results['gmpe_only']['r_P']:.3f}, RMSE={results['gmpe_only']['rmse_P']:.3f}")
    print(f"  PGA_S: r={results['gmpe_only']['r_S']:.3f}, RMSE={results['gmpe_only']['rmse_S']:.3f}")

    print("\nGMPE + Neural Residual:")
    print(f"  PGA_P: r={results['gmpe_plus_residual']['r_P']:.3f}, RMSE={results['gmpe_plus_residual']['rmse_P']:.3f}")
    print(f"  PGA_S: r={results['gmpe_plus_residual']['r_S']:.3f}, RMSE={results['gmpe_plus_residual']['rmse_S']:.3f}")

    print("\nImprovement:")
    print(f"  Delta r_P: {results['improvement']['delta_r_P']:+.3f}")
    print(f"  Delta r_S: {results['improvement']['delta_r_S']:+.3f}")
    print(f"  Delta RMSE_P: {results['improvement']['delta_rmse_P']:+.3f} (positive = better)")
    print(f"  Delta RMSE_S: {results['improvement']['delta_rmse_S']:+.3f} (positive = better)")

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump({
            "n_train_events": len(train_events),
            "n_test_events": len(test_events),
            "n_train_samples": len(samples_train),
            "n_test_samples": len(samples_test),
            "epochs": args.epochs,
            "results": results,
        }, f, indent=2)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
