#!/usr/bin/env python
"""Advanced PGA (Peak Ground Acceleration) prediction methods.

Tests multiple approaches for cross-event PGA generalization:
1. Vanilla MLP
2. Physics-informed (GMPE-inspired loss)
3. Log-domain prediction
4. Ensemble methods
5. Feature engineering (physics-based)
6. Gradient penalty for smoothness
7. Uncertainty quantification

Usage:
    python scripts/pga_advanced.py --epochs 1000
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
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm, trange

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class PGAModel(nn.Module):
    """MLP for PGA prediction with various enhancements."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        output_dim: int = 2,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

        n_params = sum(p.numel() for p in self.parameters())
        print(f"  Model params: {n_params:,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EnsembleModel(nn.Module):
    """Ensemble of models for uncertainty estimation."""

    def __init__(self, input_dim: int, n_models: int = 5):
        super().__init__()
        self.models = nn.ModuleList([
            PGAModel(input_dim, hidden_dim=128, num_layers=3, dropout=0.1)
            for _ in range(n_models)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        preds = torch.stack([m(x) for m in self.models], dim=0)
        mean = preds.mean(dim=0)
        std = preds.std(dim=0)
        return mean, std


def compute_pga_features(catalog_dir: Path, device: torch.device) -> Dict:
    """Compute PGA and physics-based features for all events."""
    event_files = sorted(catalog_dir.glob("wavefield_*.pt"))

    all_features = []
    all_pga = []
    all_log_pga = []
    all_event_ids = []

    print(f"Processing {len(event_files)} events...")

    for event_file in tqdm(event_files, desc="Computing PGA"):
        data = torch.load(event_file, weights_only=False)
        event_info = data.get("event", {})

        inputs = data["inputs"]
        outputs = data["outputs"]

        x, y = inputs[:, 0], inputs[:, 1]
        depth = event_info.get("depth_km", 30.0)
        magnitude = event_info.get("magnitude", 5.0)

        # Hypocentral distance
        r_hypo = torch.sqrt(x**2 + y**2 + depth**2)
        # Epicentral distance
        r_epi = torch.sqrt(x**2 + y**2)

        # Bin by distance and compute PGA
        r_bins = torch.linspace(r_hypo.min(), r_hypo.max(), 50)

        for i in range(len(r_bins) - 1):
            mask = (r_hypo >= r_bins[i]) & (r_hypo < r_bins[i + 1])
            if mask.sum() < 10:
                continue

            # PGA = max absolute amplitude
            pga_p = outputs[mask, 0].abs().max()
            pga_s = outputs[mask, 1].abs().max()

            r_mid = (r_bins[i] + r_bins[i + 1]) / 2
            r_epi_mid = r_epi[mask].mean()

            # Physics-based features (GMPE-inspired)
            # 1. Basic: r, M, depth
            # 2. Log distance (geometric spreading)
            # 3. Magnitude-distance interaction
            # 4. Depth correction
            # 5. Near-field saturation term

            features = [
                r_mid.item(),                           # Hypocentral distance
                r_epi_mid.item(),                       # Epicentral distance
                magnitude,                               # Magnitude
                depth,                                   # Depth
                np.log10(max(r_mid.item(), 1.0)),       # Log distance
                magnitude * np.log10(max(r_mid.item(), 1.0)),  # M-R interaction
                np.exp(-0.01 * r_mid.item()),           # Near-field term
                depth / max(r_mid.item(), 1.0),         # Depth/distance ratio
                10 ** (0.5 * magnitude),                # Moment proxy
            ]

            all_features.append(features)
            all_pga.append([pga_p.item(), pga_s.item()])
            all_log_pga.append([
                np.log10(max(pga_p.item(), 1e-10)),
                np.log10(max(pga_s.item(), 1e-10)),
            ])
            all_event_ids.append(event_file.stem)

    return {
        "features": torch.tensor(all_features, dtype=torch.float32, device=device),
        "pga": torch.tensor(all_pga, dtype=torch.float32, device=device),
        "log_pga": torch.tensor(all_log_pga, dtype=torch.float32, device=device),
        "event_ids": all_event_ids,
    }


def split_by_event(
    data: Dict,
    n_train: int = 40,
    seed: int = 42,
) -> Tuple[Dict, Dict]:
    """Split data by event (not by sample)."""
    unique_events = list(set(data["event_ids"]))
    np.random.seed(seed)
    np.random.shuffle(unique_events)

    train_events = set(unique_events[:n_train])
    test_events = set(unique_events[n_train:])

    train_mask = torch.tensor([e in train_events for e in data["event_ids"]])
    test_mask = torch.tensor([e in test_events for e in data["event_ids"]])

    train_data = {
        "features": data["features"][train_mask],
        "pga": data["pga"][train_mask],
        "log_pga": data["log_pga"][train_mask],
    }
    test_data = {
        "features": data["features"][test_mask],
        "pga": data["pga"][test_mask],
        "log_pga": data["log_pga"][test_mask],
    }

    return train_data, test_data, len(train_events), len(test_events)


def normalize(train: torch.Tensor, test: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize using training statistics."""
    mean = train.mean(0)
    std = train.std(0) + 1e-8
    return (train - mean) / std, (test - mean) / std, mean, std


def evaluate(pred: torch.Tensor, true: torch.Tensor) -> Dict:
    """Compute evaluation metrics."""
    pred_np = pred.cpu().numpy()
    true_np = true.cpu().numpy()

    results = {}
    for i, name in enumerate(["P", "S"]):
        corr = np.corrcoef(pred_np[:, i], true_np[:, i])[0, 1]
        mse = np.mean((pred_np[:, i] - true_np[:, i]) ** 2)
        mae = np.mean(np.abs(pred_np[:, i] - true_np[:, i]))
        results[f"corr_{name}"] = float(corr) if not np.isnan(corr) else 0.0
        results[f"mse_{name}"] = float(mse)
        results[f"mae_{name}"] = float(mae)

    return results


def train_vanilla(
    train_data: Dict,
    test_data: Dict,
    device: torch.device,
    epochs: int = 1000,
) -> Dict:
    """Method 1: Vanilla MLP."""
    print("\n" + "=" * 70)
    print("METHOD 1: VANILLA MLP")
    print("=" * 70)

    # Normalize
    train_x, test_x, _, _ = normalize(train_data["features"], test_data["features"])
    train_y, test_y, _, _ = normalize(train_data["pga"], test_data["pga"])

    model = PGAModel(input_dim=train_x.shape[1], hidden_dim=256, num_layers=4).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    pbar = trange(epochs, desc="Training")
    for _ in pbar:
        model.train()
        idx = torch.randperm(len(train_x))[:512]
        pred = model(train_x[idx])
        loss = F.mse_loss(pred, train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    model.eval()
    with torch.no_grad():
        pred = model(test_x)

    results = evaluate(pred, test_y)
    print(f"Results: r_P={results['corr_P']:.4f}, r_S={results['corr_S']:.4f}")
    return {"method": "vanilla", **results}


def train_log_domain(
    train_data: Dict,
    test_data: Dict,
    device: torch.device,
    epochs: int = 1000,
) -> Dict:
    """Method 2: Predict in log domain (like GMPEs)."""
    print("\n" + "=" * 70)
    print("METHOD 2: LOG-DOMAIN PREDICTION")
    print("=" * 70)

    train_x, test_x, _, _ = normalize(train_data["features"], test_data["features"])
    train_y, test_y, y_mean, y_std = normalize(train_data["log_pga"], test_data["log_pga"])

    model = PGAModel(input_dim=train_x.shape[1], hidden_dim=256, num_layers=4).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    pbar = trange(epochs, desc="Training")
    for _ in pbar:
        model.train()
        idx = torch.randperm(len(train_x))[:512]
        pred = model(train_x[idx])
        loss = F.mse_loss(pred, train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    model.eval()
    with torch.no_grad():
        pred = model(test_x)

    results = evaluate(pred, test_y)
    print(f"Results (log): r_P={results['corr_P']:.4f}, r_S={results['corr_S']:.4f}")
    return {"method": "log_domain", **results}


def train_physics_loss(
    train_data: Dict,
    test_data: Dict,
    device: torch.device,
    epochs: int = 1000,
) -> Dict:
    """Method 3: Physics-informed loss (GMPE structure)."""
    print("\n" + "=" * 70)
    print("METHOD 3: PHYSICS-INFORMED LOSS")
    print("=" * 70)

    train_x, test_x, _, _ = normalize(train_data["features"], test_data["features"])
    train_y, test_y, _, _ = normalize(train_data["log_pga"], test_data["log_pga"])

    # Raw features for physics loss
    raw_train_x = train_data["features"]
    raw_test_x = test_data["features"]

    model = PGAModel(input_dim=train_x.shape[1], hidden_dim=256, num_layers=4).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    pbar = trange(epochs, desc="Training")
    for epoch in pbar:
        model.train()
        idx = torch.randperm(len(train_x))[:512]
        pred = model(train_x[idx])

        # Data loss
        data_loss = F.mse_loss(pred, train_y[idx])

        # Physics loss: PGA should decrease with distance
        # d(log_PGA)/d(log_R) should be negative (geometric spreading)
        r = raw_train_x[idx, 0]  # Distance
        # Sort by distance and check monotonicity
        sort_idx = torch.argsort(r)
        pred_sorted = pred[sort_idx]
        # Penalty for increasing PGA with distance
        diff = pred_sorted[1:] - pred_sorted[:-1]
        physics_loss = F.relu(diff).mean()  # Penalize increases

        # Combined loss
        alpha = min(0.1, epoch / epochs * 0.2)  # Ramp up physics loss
        loss = data_loss + alpha * physics_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "phys": f"{physics_loss.item():.4f}"})

    model.eval()
    with torch.no_grad():
        pred = model(test_x)

    results = evaluate(pred, test_y)
    print(f"Results: r_P={results['corr_P']:.4f}, r_S={results['corr_S']:.4f}")
    return {"method": "physics_loss", **results}


def train_ensemble(
    train_data: Dict,
    test_data: Dict,
    device: torch.device,
    epochs: int = 1000,
    n_models: int = 5,
) -> Dict:
    """Method 4: Ensemble with uncertainty."""
    print("\n" + "=" * 70)
    print("METHOD 4: ENSEMBLE (5 models)")
    print("=" * 70)

    train_x, test_x, _, _ = normalize(train_data["features"], test_data["features"])
    train_y, test_y, _, _ = normalize(train_data["pga"], test_data["pga"])

    models = []
    for i in range(n_models):
        print(f"  Training model {i+1}/{n_models}")
        model = PGAModel(input_dim=train_x.shape[1], hidden_dim=128, num_layers=3).to(device)
        optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        # Bootstrap sampling
        bootstrap_idx = torch.randint(0, len(train_x), (len(train_x),))

        for _ in range(epochs):
            model.train()
            idx = bootstrap_idx[torch.randperm(len(bootstrap_idx))[:512]]
            pred = model(train_x[idx])
            loss = F.mse_loss(pred, train_y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        models.append(model)

    # Evaluate ensemble
    all_preds = []
    for model in models:
        model.eval()
        with torch.no_grad():
            all_preds.append(model(test_x))

    preds = torch.stack(all_preds, dim=0)
    mean_pred = preds.mean(dim=0)
    std_pred = preds.std(dim=0)

    results = evaluate(mean_pred, test_y)
    results["uncertainty_P"] = float(std_pred[:, 0].mean())
    results["uncertainty_S"] = float(std_pred[:, 1].mean())

    print(f"Results: r_P={results['corr_P']:.4f}, r_S={results['corr_S']:.4f}")
    print(f"Uncertainty: P={results['uncertainty_P']:.4f}, S={results['uncertainty_S']:.4f}")
    return {"method": "ensemble", **results}


def train_gradient_penalty(
    train_data: Dict,
    test_data: Dict,
    device: torch.device,
    epochs: int = 1000,
) -> Dict:
    """Method 5: Gradient penalty for smoothness."""
    print("\n" + "=" * 70)
    print("METHOD 5: GRADIENT PENALTY (smoothness)")
    print("=" * 70)

    train_x, test_x, _, _ = normalize(train_data["features"], test_data["features"])
    train_y, test_y, _, _ = normalize(train_data["pga"], test_data["pga"])

    model = PGAModel(input_dim=train_x.shape[1], hidden_dim=256, num_layers=4).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    pbar = trange(epochs, desc="Training")
    for _ in pbar:
        model.train()
        idx = torch.randperm(len(train_x))[:512]
        x = train_x[idx].requires_grad_(True)
        pred = model(x)

        # Data loss
        data_loss = F.mse_loss(pred, train_y[idx])

        # Gradient penalty: encourage smooth predictions
        grad = torch.autograd.grad(
            outputs=pred.sum(),
            inputs=x,
            create_graph=True,
        )[0]
        grad_penalty = (grad ** 2).mean()

        loss = data_loss + 0.01 * grad_penalty

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "grad": f"{grad_penalty.item():.4f}"})

    model.eval()
    with torch.no_grad():
        pred = model(test_x)

    results = evaluate(pred, test_y)
    print(f"Results: r_P={results['corr_P']:.4f}, r_S={results['corr_S']:.4f}")
    return {"method": "gradient_penalty", **results}


def train_residual_network(
    train_data: Dict,
    test_data: Dict,
    device: torch.device,
    epochs: int = 1000,
) -> Dict:
    """Method 6: Residual network architecture."""
    print("\n" + "=" * 70)
    print("METHOD 6: RESIDUAL NETWORK")
    print("=" * 70)

    train_x, test_x, _, _ = normalize(train_data["features"], test_data["features"])
    train_y, test_y, _, _ = normalize(train_data["pga"], test_data["pga"])

    class ResBlock(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )

        def forward(self, x):
            return x + 0.1 * self.net(x)

    class ResNet(nn.Module):
        def __init__(self, input_dim, hidden_dim=256, n_blocks=6):
            super().__init__()
            self.input = nn.Linear(input_dim, hidden_dim)
            self.blocks = nn.Sequential(*[ResBlock(hidden_dim) for _ in range(n_blocks)])
            self.output = nn.Linear(hidden_dim, 2)
            n_params = sum(p.numel() for p in self.parameters())
            print(f"  Model params: {n_params:,}")

        def forward(self, x):
            x = F.gelu(self.input(x))
            x = self.blocks(x)
            return self.output(x)

    model = ResNet(train_x.shape[1]).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    pbar = trange(epochs, desc="Training")
    for _ in pbar:
        model.train()
        idx = torch.randperm(len(train_x))[:512]
        pred = model(train_x[idx])
        loss = F.mse_loss(pred, train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    model.eval()
    with torch.no_grad():
        pred = model(test_x)

    results = evaluate(pred, test_y)
    print(f"Results: r_P={results['corr_P']:.4f}, r_S={results['corr_S']:.4f}")
    return {"method": "residual", **results}


def train_huber_loss(
    train_data: Dict,
    test_data: Dict,
    device: torch.device,
    epochs: int = 1000,
) -> Dict:
    """Method 7: Huber loss (robust to outliers)."""
    print("\n" + "=" * 70)
    print("METHOD 7: HUBER LOSS (robust)")
    print("=" * 70)

    train_x, test_x, _, _ = normalize(train_data["features"], test_data["features"])
    train_y, test_y, _, _ = normalize(train_data["pga"], test_data["pga"])

    model = PGAModel(input_dim=train_x.shape[1], hidden_dim=256, num_layers=4).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    pbar = trange(epochs, desc="Training")
    for _ in pbar:
        model.train()
        idx = torch.randperm(len(train_x))[:512]
        pred = model(train_x[idx])
        loss = F.huber_loss(pred, train_y[idx], delta=1.0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    model.eval()
    with torch.no_grad():
        pred = model(test_x)

    results = evaluate(pred, test_y)
    print(f"Results: r_P={results['corr_P']:.4f}, r_S={results['corr_S']:.4f}")
    return {"method": "huber", **results}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-dir", default="data/philippine_catalog")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--n-train", type=int, default=40)
    args = parser.parse_args()

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("=" * 70)
    print("ADVANCED PGA PREDICTION METHODS")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Train events: {args.n_train}, Test events: 50 - {args.n_train}")

    catalog_dir = Path(args.catalog_dir)

    # Compute features
    data = compute_pga_features(catalog_dir, device)
    print(f"Total samples: {len(data['features'])}")

    # Split
    train_data, test_data, n_train, n_test = split_by_event(
        data, n_train=args.n_train
    )
    print(f"Train samples: {len(train_data['features'])}, Test samples: {len(test_data['features'])}")
    print(f"Train events: {n_train}, Test events: {n_test}")

    results = {}

    # Run all methods
    results["vanilla"] = train_vanilla(train_data, test_data, device, args.epochs)
    results["log_domain"] = train_log_domain(train_data, test_data, device, args.epochs)
    results["physics_loss"] = train_physics_loss(train_data, test_data, device, args.epochs)
    results["ensemble"] = train_ensemble(train_data, test_data, device, args.epochs // 2, n_models=5)
    results["gradient_penalty"] = train_gradient_penalty(train_data, test_data, device, args.epochs)
    results["residual"] = train_residual_network(train_data, test_data, device, args.epochs)
    results["huber"] = train_huber_loss(train_data, test_data, device, args.epochs)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Method':<20} {'r_P':>10} {'r_S':>10} {'MSE_P':>10} {'MSE_S':>10}")
    print("-" * 60)

    for name, r in results.items():
        print(f"{name:<20} {r['corr_P']:>10.4f} {r['corr_S']:>10.4f} {r['mse_P']:>10.4f} {r['mse_S']:>10.4f}")

    # Find best
    best_p = max(results.items(), key=lambda x: x[1]["corr_P"])
    best_s = max(results.items(), key=lambda x: x[1]["corr_S"])
    print(f"\nBest P-wave: {best_p[0]} (r={best_p[1]['corr_P']:.4f})")
    print(f"Best S-wave: {best_s[0]} (r={best_s[1]['corr_S']:.4f})")

    # Save
    output_path = ROOT / "artifacts" / "pga_advanced_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
