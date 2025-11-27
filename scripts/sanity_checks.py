#!/usr/bin/env python
"""Sanity checks and alternative formulations for seismic prediction.

This script tests:
1. Within-event generalization (hold out samples from same event)
2. Same-station cross-event (does station-specific model transfer?)
3. PGA prediction instead of waveform
4. P/S ratio prediction (ratio might transfer)
5. Classification: will amplitude exceed threshold?

Usage:
    python scripts/sanity_checks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm, trange

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class SimpleMLP(nn.Module):
    """Simple MLP for various prediction tasks."""

    def __init__(self, input_dim: int, hidden_dim: int = 512, output_dim: int = 2, num_layers: int = 6):
        super().__init__()
        # ~2.5M params with hidden_dim=512, num_layers=6
        # 512*512 * 5 layers = 1.3M + input/output layers
        layers = [nn.Linear(input_dim, hidden_dim), nn.GELU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

        # Print param count
        n_params = sum(p.numel() for p in self.parameters())
        print(f"  Model params: {n_params:,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_single_event(event_file: Path, device: torch.device) -> Dict:
    """Load a single event's data."""
    data = torch.load(event_file, weights_only=False)
    event_info = data.get("event", {})

    inputs = data["inputs"]
    outputs = data["outputs"]

    # Compute derived features
    x, y = inputs[:, 0], inputs[:, 1]
    depth = event_info.get("depth_km", 30.0)
    r = torch.sqrt(x**2 + y**2 + depth**2)
    t = inputs[:, 2]
    magnitude = event_info.get("magnitude", 5.0)

    features = torch.stack([
        r, t,
        torch.full_like(r, magnitude),
        torch.full_like(r, depth),
    ], dim=1)

    return {
        "features": features.to(device),
        "outputs": outputs.to(device),
        "event_info": event_info,
        "x": x.to(device),
        "y": y.to(device),
        "r": r.to(device),
        "t": t.to(device),
    }


def test_within_event_generalization(
    catalog_dir: Path,
    device: torch.device,
    n_events: int = 5,
    epochs: int = 500,
) -> Dict:
    """
    Test 1: Within-event generalization.

    For each event:
    - Train on 80% of spatial points
    - Test on remaining 20%
    - If this fails, even single-event fitting doesn't work
    """
    print("\n" + "=" * 70)
    print("TEST 1: WITHIN-EVENT GENERALIZATION")
    print("=" * 70)
    print("Can we predict held-out samples from the SAME event?")

    event_files = sorted(catalog_dir.glob("wavefield_*.pt"))[:n_events]
    results = []

    for event_file in tqdm(event_files, desc="Testing events"):
        data = load_single_event(event_file, device)

        # Split 80/20 within event
        n = len(data["features"])
        idx = torch.randperm(n)
        train_idx = idx[:int(0.8 * n)]
        test_idx = idx[int(0.8 * n):]

        train_x = data["features"][train_idx]
        train_y = data["outputs"][train_idx]
        test_x = data["features"][test_idx]
        test_y = data["outputs"][test_idx]

        # Normalize
        x_mean, x_std = train_x.mean(0), train_x.std(0) + 1e-8
        y_mean, y_std = train_y.mean(0), train_y.std(0) + 1e-8

        train_x = (train_x - x_mean) / x_std
        test_x = (test_x - x_mean) / x_std
        train_y = (train_y - y_mean) / y_std
        test_y = (test_y - y_mean) / y_std

        # Train simple model
        model = SimpleMLP(input_dim=4, output_dim=2).to(device)
        optimizer = AdamW(model.parameters(), lr=1e-3)

        for _ in range(epochs):
            model.train()
            idx = torch.randperm(len(train_x))[:1024]
            pred = model(train_x[idx])
            loss = F.mse_loss(pred, train_y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Evaluate
        model.eval()
        with torch.no_grad():
            pred = model(test_x)

        pred_np = pred.cpu().numpy()
        true_np = test_y.cpu().numpy()

        corr_p = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
        corr_s = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]

        results.append({
            "event": event_file.stem,
            "corr_p": float(corr_p) if not np.isnan(corr_p) else 0.0,
            "corr_s": float(corr_s) if not np.isnan(corr_s) else 0.0,
        })

    avg_p = np.mean([r["corr_p"] for r in results])
    avg_s = np.mean([r["corr_s"] for r in results])

    print("\nWithin-event generalization results:")
    for r in results:
        print(f"  {r['event']}: r_P={r['corr_p']:.3f}, r_S={r['corr_s']:.3f}")
    print(f"\nAverage: r_P={avg_p:.3f}, r_S={avg_s:.3f}")

    return {
        "test": "within_event",
        "results": results,
        "avg_corr_p": avg_p,
        "avg_corr_s": avg_s,
    }


def test_pga_prediction(
    catalog_dir: Path,
    device: torch.device,
    epochs: int = 500,
) -> Dict:
    """
    Test 2: PGA (Peak Ground Acceleration) prediction.

    Instead of predicting waveform at each (x, y, t), predict:
    - Max amplitude at each (x, y) location
    - This is what EEW actually needs
    """
    print("\n" + "=" * 70)
    print("TEST 2: PGA PREDICTION (Peak Ground Acceleration)")
    print("=" * 70)
    print("Predict peak amplitude instead of full waveform")

    event_files = sorted(catalog_dir.glob("wavefield_*.pt"))

    # Compute PGA for each event at each spatial location
    all_features = []
    all_pga = []
    all_event_ids = []

    for event_file in tqdm(event_files, desc="Computing PGA"):
        data = torch.load(event_file, weights_only=False)
        event_info = data.get("event", {})

        inputs = data["inputs"]
        outputs = data["outputs"]

        # Get unique spatial locations
        x, y = inputs[:, 0], inputs[:, 1]
        t = inputs[:, 2]

        # Group by (x, y) and compute max
        # Simplified: bin the spatial domain
        depth = event_info.get("depth_km", 30.0)
        r = torch.sqrt(x**2 + y**2 + depth**2)
        magnitude = event_info.get("magnitude", 5.0)

        # For each unique r, find max amplitude
        r_bins = torch.linspace(r.min(), r.max(), 50)
        for i in range(len(r_bins) - 1):
            mask = (r >= r_bins[i]) & (r < r_bins[i + 1])
            if mask.sum() > 0:
                # PGA = max absolute amplitude in this distance bin
                pga_p = outputs[mask, 0].abs().max()
                pga_s = outputs[mask, 1].abs().max()

                r_mid = (r_bins[i] + r_bins[i + 1]) / 2

                all_features.append([r_mid.item(), magnitude, depth])
                all_pga.append([pga_p.item(), pga_s.item()])
                all_event_ids.append(event_file.stem)

    # Convert to tensors
    all_features = torch.tensor(all_features, dtype=torch.float32, device=device)
    all_pga = torch.tensor(all_pga, dtype=torch.float32, device=device)

    # Split by event
    unique_events = list(set(all_event_ids))
    np.random.seed(42)
    np.random.shuffle(unique_events)

    n_train = int(0.8 * len(unique_events))
    train_events = set(unique_events[:n_train])

    train_mask = torch.tensor([e in train_events for e in all_event_ids])
    test_mask = ~train_mask

    train_x, train_y = all_features[train_mask], all_pga[train_mask]
    test_x, test_y = all_features[test_mask], all_pga[test_mask]

    # Normalize
    x_mean, x_std = train_x.mean(0), train_x.std(0) + 1e-8
    y_mean, y_std = train_y.mean(0), train_y.std(0) + 1e-8

    train_x = (train_x - x_mean) / x_std
    test_x = (test_x - x_mean) / x_std
    train_y = (train_y - y_mean) / y_std
    test_y = (test_y - y_mean) / y_std

    # Train
    model = SimpleMLP(input_dim=3, output_dim=2).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3)

    pbar = trange(epochs, desc="Training PGA model")
    for _ in pbar:
        model.train()
        idx = torch.randperm(len(train_x))[:1024]
        pred = model(train_x[idx])
        loss = F.mse_loss(pred, train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    # Evaluate
    model.eval()
    with torch.no_grad():
        pred = model(test_x)

    pred_np = pred.cpu().numpy()
    true_np = test_y.cpu().numpy()

    corr_p = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
    corr_s = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]

    print("\nPGA prediction results:")
    print(f"  Train events: {n_train}, Test events: {len(unique_events) - n_train}")
    print(f"  Train samples: {train_mask.sum()}, Test samples: {test_mask.sum()}")
    print(f"  P-wave PGA correlation: r = {corr_p:.4f}")
    print(f"  S-wave PGA correlation: r = {corr_s:.4f}")

    return {
        "test": "pga_prediction",
        "corr_p": float(corr_p) if not np.isnan(corr_p) else 0.0,
        "corr_s": float(corr_s) if not np.isnan(corr_s) else 0.0,
        "n_train_events": n_train,
        "n_test_events": len(unique_events) - n_train,
    }


def test_ps_ratio(
    catalog_dir: Path,
    device: torch.device,
    epochs: int = 500,
) -> Dict:
    """
    Test 3: P/S amplitude ratio prediction.

    The ratio between P and S amplitudes might be more transferable
    since it's less sensitive to absolute path effects.
    """
    print("\n" + "=" * 70)
    print("TEST 3: P/S RATIO PREDICTION")
    print("=" * 70)
    print("Predict ratio of P to S amplitude (more transferable?)")

    event_files = sorted(catalog_dir.glob("wavefield_*.pt"))

    all_features = []
    all_ratios = []
    all_event_ids = []

    for event_file in tqdm(event_files, desc="Computing P/S ratios"):
        data = load_single_event(event_file, device)

        # Only use points where both P and S have significant amplitude
        p_amp = data["outputs"][:, 0].abs()
        s_amp = data["outputs"][:, 1].abs()

        # Use relative thresholds
        p_thresh = p_amp.quantile(0.1)
        s_thresh = s_amp.quantile(0.1)

        # Avoid division by zero - use higher threshold
        valid = (s_amp > s_thresh) & (p_amp > p_thresh) & (s_amp > 1e-12) & (p_amp > 1e-12)
        if valid.sum() < 100:
            continue

        ratio = torch.log10((p_amp[valid] + 1e-12) / (s_amp[valid] + 1e-12))  # Log ratio

        all_features.append(data["features"][valid].cpu())  # Move to CPU to avoid device issues
        all_ratios.append(ratio.cpu())
        all_event_ids.extend([event_file.stem] * valid.sum().item())

    # Check if we have data
    if len(all_features) == 0:
        print("No valid P/S ratio data found!")
        return {"test": "ps_ratio", "correlation": 0.0, "error": "no_data"}

    # Concatenate
    all_features = torch.cat(all_features, dim=0).to(device)
    all_ratios = torch.cat(all_ratios, dim=0).unsqueeze(1).to(device)

    # Split by event
    unique_events = list(set(all_event_ids))
    np.random.seed(42)
    np.random.shuffle(unique_events)

    n_train = int(0.8 * len(unique_events))
    train_events = set(unique_events[:n_train])

    train_mask = torch.tensor([e in train_events for e in all_event_ids], device=device)
    test_mask = ~train_mask

    train_x, train_y = all_features[train_mask], all_ratios[train_mask]
    test_x, test_y = all_features[test_mask], all_ratios[test_mask]

    # Normalize
    x_mean, x_std = train_x.mean(0), train_x.std(0) + 1e-8
    y_mean, y_std = train_y.mean(0), train_y.std(0) + 1e-8

    train_x = (train_x - x_mean) / x_std
    test_x = (test_x - x_mean) / x_std
    train_y = (train_y - y_mean) / y_std
    test_y = (test_y - y_mean) / y_std

    # Train
    model = SimpleMLP(input_dim=4, output_dim=1).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3)

    pbar = trange(epochs, desc="Training P/S ratio model")
    for _ in pbar:
        model.train()
        idx = torch.randperm(len(train_x))[:1024]
        pred = model(train_x[idx])
        loss = F.mse_loss(pred, train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    # Evaluate
    model.eval()
    with torch.no_grad():
        pred = model(test_x)

    pred_np = pred.cpu().numpy().flatten()
    true_np = test_y.cpu().numpy().flatten()

    corr = np.corrcoef(pred_np, true_np)[0, 1]

    print("\nP/S ratio prediction results:")
    print(f"  Train events: {n_train}, Test events: {len(unique_events) - n_train}")
    print(f"  Correlation: r = {corr:.4f}")

    return {
        "test": "ps_ratio",
        "correlation": float(corr) if not np.isnan(corr) else 0.0,
    }


def test_classification(
    catalog_dir: Path,
    device: torch.device,
    threshold_percentile: float = 75,
    epochs: int = 500,
) -> Dict:
    """
    Test 4: Classification instead of regression.

    Predict: will amplitude exceed threshold?
    This is closer to what EEW needs (warning vs no warning).
    """
    print("\n" + "=" * 70)
    print("TEST 4: CLASSIFICATION (Amplitude > Threshold?)")
    print("=" * 70)
    print(f"Predict if amplitude exceeds {threshold_percentile}th percentile")

    event_files = sorted(catalog_dir.glob("wavefield_*.pt"))

    all_features = []
    all_outputs = []
    all_event_ids = []

    for event_file in tqdm(event_files, desc="Loading events"):
        data = load_single_event(event_file, device)
        n = len(data["features"])
        all_features.append(data["features"])
        all_outputs.append(data["outputs"])
        all_event_ids.extend([event_file.stem] * n)

    all_features = torch.cat(all_features, dim=0)
    all_outputs = torch.cat(all_outputs, dim=0)

    # Compute thresholds from absolute values
    abs_p = all_outputs[:, 0].abs()
    abs_s = all_outputs[:, 1].abs()

    thresh_p = torch.quantile(abs_p, threshold_percentile / 100)
    thresh_s = torch.quantile(abs_s, threshold_percentile / 100)

    # Create binary labels
    labels_p = (abs_p > thresh_p).float()
    labels_s = (abs_s > thresh_s).float()
    all_labels = torch.stack([labels_p, labels_s], dim=1)

    # Split by event
    unique_events = list(set(all_event_ids))
    np.random.seed(42)
    np.random.shuffle(unique_events)

    n_train = int(0.8 * len(unique_events))
    train_events = set(unique_events[:n_train])

    train_mask = torch.tensor([e in train_events for e in all_event_ids], device=device)
    test_mask = ~train_mask

    train_x, train_y = all_features[train_mask], all_labels[train_mask]
    test_x, test_y = all_features[test_mask], all_labels[test_mask]

    # Normalize features
    x_mean, x_std = train_x.mean(0), train_x.std(0) + 1e-8
    train_x = (train_x - x_mean) / x_std
    test_x = (test_x - x_mean) / x_std

    # Train classifier
    model = SimpleMLP(input_dim=4, output_dim=2).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3)

    pbar = trange(epochs, desc="Training classifier")
    for _ in pbar:
        model.train()
        idx = torch.randperm(len(train_x))[:2048]
        logits = model(train_x[idx])
        loss = F.binary_cross_entropy_with_logits(logits, train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    # Evaluate
    model.eval()
    with torch.no_grad():
        logits = model(test_x)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

    # Metrics
    acc_p = ((preds[:, 0] == test_y[:, 0]).float().mean()).item()
    acc_s = ((preds[:, 1] == test_y[:, 1]).float().mean()).item()

    # Baseline (always predict majority class)
    baseline_p = max(test_y[:, 0].mean().item(), 1 - test_y[:, 0].mean().item())
    baseline_s = max(test_y[:, 1].mean().item(), 1 - test_y[:, 1].mean().item())

    print("\nClassification results:")
    print(f"  P-wave accuracy: {acc_p:.3f} (baseline: {baseline_p:.3f})")
    print(f"  S-wave accuracy: {acc_s:.3f} (baseline: {baseline_s:.3f})")
    print(f"  Improvement over baseline: P={acc_p - baseline_p:+.3f}, S={acc_s - baseline_s:+.3f}")

    return {
        "test": "classification",
        "accuracy_p": acc_p,
        "accuracy_s": acc_s,
        "baseline_p": baseline_p,
        "baseline_s": baseline_s,
    }


def test_overfit_single_event(
    catalog_dir: Path,
    device: torch.device,
    epochs: int = 2000,
) -> Dict:
    """
    Test 5: Can we perfectly overfit a single event?

    If we can't even memorize one event's data, something is wrong
    with the model architecture or data.
    """
    print("\n" + "=" * 70)
    print("TEST 5: OVERFIT SINGLE EVENT")
    print("=" * 70)
    print("Can we memorize one event's wavefield?")

    event_file = sorted(catalog_dir.glob("wavefield_*.pt"))[0]
    data = load_single_event(event_file, device)

    features = data["features"][:5000]  # Limit size
    outputs = data["outputs"][:5000]

    # Normalize
    x_mean, x_std = features.mean(0), features.std(0) + 1e-8
    y_mean, y_std = outputs.mean(0), outputs.std(0) + 1e-8

    features = (features - x_mean) / x_std
    outputs = (outputs - y_mean) / y_std

    # Larger model for memorization (~2.5M params)
    hidden = 512
    model = nn.Sequential(
        nn.Linear(4, hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, 2),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Overfit model params: {n_params:,}")

    optimizer = AdamW(model.parameters(), lr=1e-3)

    pbar = trange(epochs, desc="Overfitting")
    for _ in pbar:
        model.train()
        pred = model(features)
        loss = F.mse_loss(pred, outputs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    # Final evaluation
    model.eval()
    with torch.no_grad():
        pred = model(features)

    pred_np = pred.cpu().numpy()
    true_np = outputs.cpu().numpy()

    corr_p = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
    corr_s = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]
    mse = F.mse_loss(pred, outputs).item()

    print(f"\nOverfit results for {event_file.stem}:")
    print(f"  Final MSE: {mse:.6f}")
    print(f"  P-wave correlation: r = {corr_p:.4f}")
    print(f"  S-wave correlation: r = {corr_s:.4f}")

    return {
        "test": "overfit_single",
        "event": event_file.stem,
        "final_mse": mse,
        "corr_p": float(corr_p),
        "corr_s": float(corr_s),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-dir", default="data/philippine_catalog")
    parser.add_argument("--epochs", type=int, default=500)
    args = parser.parse_args()

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("=" * 70)
    print("SANITY CHECKS AND ALTERNATIVE FORMULATIONS")
    print("=" * 70)
    print(f"Device: {device}")

    catalog_dir = Path(args.catalog_dir)
    results = {}

    # Test 1: Within-event generalization
    results["within_event"] = test_within_event_generalization(
        catalog_dir, device, n_events=5, epochs=args.epochs
    )

    # Test 2: PGA prediction
    results["pga"] = test_pga_prediction(catalog_dir, device, epochs=args.epochs)

    # Test 3: P/S ratio
    results["ps_ratio"] = test_ps_ratio(catalog_dir, device, epochs=args.epochs)

    # Test 4: Classification
    results["classification"] = test_classification(
        catalog_dir, device, threshold_percentile=75, epochs=args.epochs
    )

    # Test 5: Overfit check
    results["overfit"] = test_overfit_single_event(
        catalog_dir, device, epochs=1000
    )

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print("\n1. Within-event generalization:")
    print(f"   Avg r_P = {results['within_event']['avg_corr_p']:.3f}")
    print(f"   Avg r_S = {results['within_event']['avg_corr_s']:.3f}")

    print("\n2. PGA (cross-event):")
    print(f"   r_P = {results['pga']['corr_p']:.3f}")
    print(f"   r_S = {results['pga']['corr_s']:.3f}")

    print("\n3. P/S ratio (cross-event):")
    print(f"   r = {results['ps_ratio']['correlation']:.3f}")

    print("\n4. Classification (cross-event):")
    print(f"   P accuracy: {results['classification']['accuracy_p']:.3f} (baseline: {results['classification']['baseline_p']:.3f})")
    print(f"   S accuracy: {results['classification']['accuracy_s']:.3f} (baseline: {results['classification']['baseline_s']:.3f})")

    print("\n5. Overfit single event:")
    print(f"   r_P = {results['overfit']['corr_p']:.3f}")
    print(f"   r_S = {results['overfit']['corr_s']:.3f}")

    # Save results
    output_path = ROOT / "artifacts" / "sanity_check_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
