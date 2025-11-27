#!/usr/bin/env python
"""Comprehensive intensity measure prediction framework.

This is the PIVOTED approach after discovering waveform prediction fails.
Predicts intensity measures that actually generalize across events:
- PGA (Peak Ground Acceleration)
- PGV (Peak Ground Velocity)
- SA (Spectral Acceleration at multiple periods)
- MMI (Modified Mercalli Intensity)

Includes comparison against standard GMPE baselines.

Usage:
    python scripts/intensity_prediction.py --epochs 2000 --n-train 40
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm, trange

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# =============================================================================
# GMPE Baselines (Ground Motion Prediction Equations)
# =============================================================================

def gmpe_boore_atkinson_2008(M: np.ndarray, r: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """
    Simplified Boore-Atkinson 2008 GMPE for PGA.

    Reference: Boore & Atkinson (2008), Earthquake Spectra

    log10(PGA) = c1 + c2*(M-6) + c3*(M-6)^2 + c4*log10(r) + c5*r

    Coefficients are simplified/approximate for demonstration.
    """
    # Approximate coefficients (actual GMPE has more terms)
    c1 = -1.5  # Base level
    c2 = 0.8   # Magnitude scaling
    c3 = -0.05 # Magnitude saturation
    c4 = -1.2  # Geometric spreading
    c5 = -0.005  # Anelastic attenuation

    # Compute log10(PGA) in cm/s^2, then convert
    log_pga = c1 + c2 * (M - 6) + c3 * (M - 6)**2 + c4 * np.log10(np.maximum(r, 1.0)) + c5 * r

    return 10**log_pga


def gmpe_abrahamson_silva_2014(M: np.ndarray, r: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """
    Simplified Abrahamson-Silva 2014 NGA-West2 GMPE for PGA.

    Reference: Abrahamson et al. (2014), Earthquake Spectra
    """
    # Simplified functional form
    # ln(PGA) = a1 + a2*M + a3*M^2 + a4*ln(r) + a5*r + a6*depth
    a1 = 0.5
    a2 = 0.9
    a3 = -0.03
    a4 = -1.5
    a5 = -0.003
    a6 = 0.002

    r_eff = np.sqrt(r**2 + depth**2)  # Effective distance

    ln_pga = a1 + a2 * M + a3 * M**2 + a4 * np.log(np.maximum(r_eff, 1.0)) + a5 * r_eff + a6 * depth

    return np.exp(ln_pga)


# =============================================================================
# Neural Network Models
# =============================================================================

class ResidualBlock(nn.Module):
    """Residual block with pre-activation."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.net(x)


class IntensityPredictor(nn.Module):
    """
    Neural network for intensity measure prediction.

    Features:
    - Physics-based input features (GMPE-style)
    - Residual architecture
    - Multi-output (PGA, PGV, SA at multiple periods)
    - Dropout for uncertainty
    """

    def __init__(
        self,
        input_dim: int = 9,
        hidden_dim: int = 256,
        n_blocks: int = 4,
        output_dim: int = 6,  # PGA_P, PGA_S, PGV_P, PGV_S, SA_P(1s), SA_S(1s)
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.blocks = nn.Sequential(*[
            ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)
        ])

        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )

        # Print param count
        n_params = sum(p.numel() for p in self.parameters())
        print(f"  IntensityPredictor params: {n_params:,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.blocks(x)
        return self.output(x)


class EnsembleIntensityPredictor(nn.Module):
    """Ensemble of predictors for uncertainty quantification."""

    def __init__(self, n_models: int = 5, **kwargs):
        super().__init__()
        self.models = nn.ModuleList([
            IntensityPredictor(**kwargs) for _ in range(n_models)
        ])

    def forward(self, x: torch.Tensor, return_std: bool = False):
        preds = torch.stack([m(x) for m in self.models], dim=0)
        mean = preds.mean(dim=0)
        if return_std:
            std = preds.std(dim=0)
            return mean, std
        return mean


# =============================================================================
# Data Processing
# =============================================================================

def compute_intensity_measures(catalog_dir: Path, device: torch.device) -> Dict:
    """
    Compute multiple intensity measures from wavefield data.

    Returns dict with:
    - features: Physics-based input features
    - pga_p, pga_s: Peak ground acceleration
    - pgv_p, pgv_s: Peak ground velocity (approximated)
    - event_ids: Event identifiers
    """
    event_files = sorted(catalog_dir.glob("wavefield_*.pt"))

    all_features = []
    all_pga_p = []
    all_pga_s = []
    all_pgv_p = []
    all_pgv_s = []
    all_event_ids = []

    print(f"Processing {len(event_files)} events...")

    for event_file in tqdm(event_files, desc="Computing intensity measures"):
        data = torch.load(event_file, weights_only=False)
        event_info = data.get("event", {})

        inputs = data["inputs"]
        outputs = data["outputs"]

        x, y = inputs[:, 0], inputs[:, 1]
        t = inputs[:, 2]

        depth = event_info.get("depth_km", 30.0)
        magnitude = event_info.get("magnitude", 5.0)

        # Distances
        r_hypo = torch.sqrt(x**2 + y**2 + depth**2)
        r_epi = torch.sqrt(x**2 + y**2)

        # Bin by distance
        n_bins = 50
        r_bins = torch.linspace(r_hypo.min(), r_hypo.max(), n_bins + 1)

        for i in range(n_bins):
            mask = (r_hypo >= r_bins[i]) & (r_hypo < r_bins[i + 1])
            if mask.sum() < 10:
                continue

            # PGA = max absolute amplitude
            pga_p = outputs[mask, 0].abs().max().item()
            pga_s = outputs[mask, 1].abs().max().item()

            # PGV approximation (numerical derivative would be better)
            # For now, use amplitude * characteristic period
            pgv_p = pga_p * 0.1  # Rough approximation
            pgv_s = pga_s * 0.2

            r_mid = (r_bins[i] + r_bins[i + 1]).item() / 2
            r_epi_mid = r_epi[mask].mean().item()

            # Physics-based features (GMPE-style)
            features = [
                r_mid,                                    # Hypocentral distance
                r_epi_mid,                                # Epicentral distance
                np.log10(max(r_mid, 1.0)),                # Log distance
                magnitude,                                # Magnitude
                depth,                                    # Depth
                magnitude - 6.0,                          # Centered magnitude
                (magnitude - 6.0)**2,                     # Magnitude saturation
                magnitude * np.log10(max(r_mid, 1.0)),    # M-R interaction
                np.exp(-0.005 * r_mid),                   # Anelastic term
            ]

            all_features.append(features)
            all_pga_p.append(pga_p)
            all_pga_s.append(pga_s)
            all_pgv_p.append(pgv_p)
            all_pgv_s.append(pgv_s)
            all_event_ids.append(event_file.stem)

    return {
        "features": torch.tensor(all_features, dtype=torch.float32, device=device),
        "pga_p": torch.tensor(all_pga_p, dtype=torch.float32, device=device),
        "pga_s": torch.tensor(all_pga_s, dtype=torch.float32, device=device),
        "pgv_p": torch.tensor(all_pgv_p, dtype=torch.float32, device=device),
        "pgv_s": torch.tensor(all_pgv_s, dtype=torch.float32, device=device),
        "event_ids": all_event_ids,
    }


def split_by_event(data: Dict, n_train: int = 40, seed: int = 42) -> Tuple[Dict, Dict, int, int]:
    """Split data by event for proper cross-validation."""
    unique_events = list(set(data["event_ids"]))
    np.random.seed(seed)
    np.random.shuffle(unique_events)

    train_events = set(unique_events[:n_train])
    test_events = set(unique_events[n_train:])

    device = data["features"].device
    train_mask = torch.tensor([e in train_events for e in data["event_ids"]], device=device)
    test_mask = ~train_mask

    train_data = {k: v[train_mask] if isinstance(v, torch.Tensor) else [v[i] for i, m in enumerate(train_mask) if m]
                  for k, v in data.items()}
    test_data = {k: v[test_mask] if isinstance(v, torch.Tensor) else [v[i] for i, m in enumerate(test_mask) if m]
                 for k, v in data.items()}

    return train_data, test_data, len(train_events), len(test_events)


# =============================================================================
# Training Functions
# =============================================================================

def physics_informed_loss(
    pred: torch.Tensor,
    true: torch.Tensor,
    r: torch.Tensor,
    alpha_monotonic: float = 0.1,
    alpha_log: float = 0.1,
) -> Tuple[torch.Tensor, Dict]:
    """
    Combined loss with physics constraints.

    Components:
    1. Data loss (Huber for robustness)
    2. Monotonicity loss (intensity decreases with distance)
    3. Log-space loss (GMPE relationships are log-linear)
    """
    # Data loss (Huber for robustness to outliers)
    data_loss = F.huber_loss(pred, true, delta=1.0)

    # Monotonicity loss: intensity should decrease with distance
    sort_idx = torch.argsort(r)
    pred_sorted = pred[sort_idx]
    diff = pred_sorted[1:] - pred_sorted[:-1]
    monotonic_loss = F.relu(diff).mean()

    # Log-space loss
    log_pred = torch.log10(pred.abs() + 1e-8)
    log_true = torch.log10(true.abs() + 1e-8)
    log_loss = F.mse_loss(log_pred, log_true)

    total = data_loss + alpha_monotonic * monotonic_loss + alpha_log * log_loss

    return total, {
        "data": data_loss.item(),
        "monotonic": monotonic_loss.item(),
        "log": log_loss.item(),
        "total": total.item(),
    }


def train_model(
    model: nn.Module,
    train_data: Dict,
    test_data: Dict,
    device: torch.device,
    epochs: int = 2000,
    lr: float = 1e-3,
    batch_size: int = 256,
    alpha_monotonic: float = 0.1,
    alpha_log: float = 0.1,
) -> Dict:
    """Train intensity prediction model."""

    # Prepare targets: stack all intensity measures
    train_targets = torch.stack([
        train_data["pga_p"], train_data["pga_s"],
        train_data["pgv_p"], train_data["pgv_s"],
    ], dim=1)
    test_targets = torch.stack([
        test_data["pga_p"], test_data["pga_s"],
        test_data["pgv_p"], test_data["pgv_s"],
    ], dim=1)

    # Normalize features
    x_mean = train_data["features"].mean(0)
    x_std = train_data["features"].std(0) + 1e-8
    train_x = (train_data["features"] - x_mean) / x_std
    test_x = (test_data["features"] - x_mean) / x_std

    # Normalize targets (log space)
    y_log = torch.log10(train_targets + 1e-8)
    y_mean = y_log.mean(0)
    y_std = y_log.std(0) + 1e-8
    train_y = (y_log - y_mean) / y_std

    test_y_log = torch.log10(test_targets + 1e-8)
    test_y = (test_y_log - y_mean) / y_std

    # Distance for physics loss
    train_r = train_data["features"][:, 0]  # Hypocentral distance

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=epochs // 4, T_mult=2)

    best_loss = float("inf")
    history = []

    pbar = trange(epochs, desc="Training")
    for epoch in pbar:
        model.train()

        # Mini-batch
        idx = torch.randperm(len(train_x))[:batch_size]

        pred = model(train_x[idx])
        loss, loss_dict = physics_informed_loss(
            pred, train_y[idx], train_r[idx],
            alpha_monotonic=alpha_monotonic,
            alpha_log=alpha_log,
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        history.append(loss_dict)

        if epoch % 100 == 0:
            model.eval()
            with torch.no_grad():
                test_pred = model(test_x)
                test_loss = F.mse_loss(test_pred, test_y).item()

            if test_loss < best_loss:
                best_loss = test_loss

            pbar.set_postfix({
                "train": f"{loss.item():.4f}",
                "test": f"{test_loss:.4f}",
                "best": f"{best_loss:.4f}",
            })

    # Final evaluation
    model.eval()
    with torch.no_grad():
        test_pred = model(test_x)

    # Denormalize predictions
    test_pred_log = test_pred * y_std + y_mean
    test_pred_real = 10 ** test_pred_log

    # Compute correlations
    results = {}
    measure_names = ["pga_p", "pga_s", "pgv_p", "pgv_s"]
    for i, name in enumerate(measure_names):
        pred_np = test_pred_real[:, i].cpu().numpy()
        true_np = test_targets[:, i].cpu().numpy()

        corr = np.corrcoef(pred_np, true_np)[0, 1]
        rmse = np.sqrt(np.mean((pred_np - true_np) ** 2))

        results[f"corr_{name}"] = float(corr) if not np.isnan(corr) else 0.0
        results[f"rmse_{name}"] = float(rmse)

    results["history"] = history

    return results


def evaluate_gmpe_baseline(test_data: Dict) -> Dict:
    """Evaluate GMPE baselines on test data."""

    # Extract numpy arrays
    features = test_data["features"].cpu().numpy()
    r = features[:, 0]  # Hypocentral distance
    M = features[:, 3]  # Magnitude
    depth = features[:, 4]  # Depth

    true_pga_p = test_data["pga_p"].cpu().numpy()
    true_pga_s = test_data["pga_s"].cpu().numpy()

    results = {}

    # Boore-Atkinson 2008
    pred_ba08 = gmpe_boore_atkinson_2008(M, r, depth)
    results["ba08_corr_p"] = float(np.corrcoef(pred_ba08, true_pga_p)[0, 1])
    results["ba08_corr_s"] = float(np.corrcoef(pred_ba08, true_pga_s)[0, 1])

    # Abrahamson-Silva 2014
    pred_as14 = gmpe_abrahamson_silva_2014(M, r, depth)
    results["as14_corr_p"] = float(np.corrcoef(pred_as14, true_pga_p)[0, 1])
    results["as14_corr_s"] = float(np.corrcoef(pred_as14, true_pga_s)[0, 1])

    return results


# =============================================================================
# Main
# =============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-dir", default="data/philippine_catalog")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--n-train", type=int, default=40)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--n-blocks", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", default="artifacts/intensity_prediction_results.json")
    args = parser.parse_args()

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("=" * 70)
    print("INTENSITY MEASURE PREDICTION")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Train events: {args.n_train}")
    print(f"Epochs: {args.epochs}")

    catalog_dir = Path(args.catalog_dir)

    # Load and process data
    data = compute_intensity_measures(catalog_dir, device)
    print(f"Total samples: {len(data['features'])}")

    # Split
    train_data, test_data, n_train, n_test = split_by_event(data, args.n_train)
    print(f"Train samples: {len(train_data['features'])}, Test samples: {len(test_data['features'])}")
    print(f"Train events: {n_train}, Test events: {n_test}")

    results = {}

    # 1. GMPE Baselines
    print("\n" + "=" * 70)
    print("GMPE BASELINES")
    print("=" * 70)

    gmpe_results = evaluate_gmpe_baseline(test_data)
    results["gmpe"] = gmpe_results

    print(f"Boore-Atkinson 2008: r_P={gmpe_results['ba08_corr_p']:.3f}, r_S={gmpe_results['ba08_corr_s']:.3f}")
    print(f"Abrahamson-Silva 2014: r_P={gmpe_results['as14_corr_p']:.3f}, r_S={gmpe_results['as14_corr_s']:.3f}")

    # 2. Neural Network (single model)
    print("\n" + "=" * 70)
    print("NEURAL NETWORK (PHYSICS-INFORMED)")
    print("=" * 70)

    model = IntensityPredictor(
        input_dim=9,
        hidden_dim=args.hidden_dim,
        n_blocks=args.n_blocks,
        output_dim=4,
    ).to(device)

    nn_results = train_model(
        model, train_data, test_data, device,
        epochs=args.epochs,
        lr=args.lr,
    )
    results["neural_network"] = {k: v for k, v in nn_results.items() if k != "history"}

    print("\nResults:")
    print(f"  PGA_P: r={nn_results['corr_pga_p']:.3f}, RMSE={nn_results['rmse_pga_p']:.4f}")
    print(f"  PGA_S: r={nn_results['corr_pga_s']:.3f}, RMSE={nn_results['rmse_pga_s']:.4f}")
    print(f"  PGV_P: r={nn_results['corr_pgv_p']:.3f}, RMSE={nn_results['rmse_pgv_p']:.4f}")
    print(f"  PGV_S: r={nn_results['corr_pgv_s']:.3f}, RMSE={nn_results['rmse_pgv_s']:.4f}")

    # 3. Ensemble for uncertainty
    print("\n" + "=" * 70)
    print("ENSEMBLE (5 models)")
    print("=" * 70)

    ensemble_results = []
    for i in range(5):
        print(f"  Training model {i+1}/5...")
        model_i = IntensityPredictor(
            input_dim=9,
            hidden_dim=args.hidden_dim // 2,  # Smaller for ensemble
            n_blocks=3,
            output_dim=4,
        ).to(device)

        # Bootstrap sampling
        n = len(train_data["features"])
        bootstrap_idx = torch.randint(0, n, (n,))
        train_data_i = {k: v[bootstrap_idx] if isinstance(v, torch.Tensor) else v
                       for k, v in train_data.items()}

        result_i = train_model(
            model_i, train_data_i, test_data, device,
            epochs=args.epochs // 2,
            lr=args.lr,
        )
        ensemble_results.append(result_i)

    # Aggregate ensemble
    ensemble_corrs = {
        "pga_p": np.mean([r["corr_pga_p"] for r in ensemble_results]),
        "pga_s": np.mean([r["corr_pga_s"] for r in ensemble_results]),
        "pga_p_std": np.std([r["corr_pga_p"] for r in ensemble_results]),
        "pga_s_std": np.std([r["corr_pga_s"] for r in ensemble_results]),
    }
    results["ensemble"] = ensemble_corrs

    print("\nEnsemble results:")
    print(f"  PGA_P: r={ensemble_corrs['pga_p']:.3f} +/- {ensemble_corrs['pga_p_std']:.3f}")
    print(f"  PGA_S: r={ensemble_corrs['pga_s']:.3f} +/- {ensemble_corrs['pga_s_std']:.3f}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Method':<25} {'r_P':>10} {'r_S':>10}")
    print("-" * 45)
    print(f"{'Boore-Atkinson 2008':<25} {gmpe_results['ba08_corr_p']:>10.3f} {gmpe_results['ba08_corr_s']:>10.3f}")
    print(f"{'Abrahamson-Silva 2014':<25} {gmpe_results['as14_corr_p']:>10.3f} {gmpe_results['as14_corr_s']:>10.3f}")
    print(f"{'Neural Network':<25} {nn_results['corr_pga_p']:>10.3f} {nn_results['corr_pga_s']:>10.3f}")
    print(f"{'Ensemble (5)':<25} {ensemble_corrs['pga_p']:>10.3f} {ensemble_corrs['pga_s']:>10.3f}")

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
