#!/usr/bin/env python
"""Innovative approaches to make PINNs transferable across earthquakes.

Key insight: The model must learn PHYSICS (distance-dependent attenuation)
rather than EVENT-SPECIFIC patterns.

Approaches tested:
1. Distance-only model: Only r, t as inputs - forces generalization
2. Relative coordinates: Source-relative (r, theta, phi, t)
3. Physics-informed features: Travel time residual, geometric spreading
4. Amplitude normalization: Divide by expected 1/r decay
5. Domain-invariant: Adversarial training to remove event identity
6. Magnitude-conditioned: Learn magnitude-amplitude scaling

Usage:
  python scripts/transferable_pinn.py --method distance_only --quick
  python scripts/transferable_pinn.py --all  # Run all methods
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Constants
VP_MEAN = 6.0  # km/s typical P-wave velocity
VS_MEAN = 3.5  # km/s typical S-wave velocity


class FourierEmbedding(nn.Module):
    """Fourier feature embedding for better high-frequency learning."""

    def __init__(self, input_dim: int, n_frequencies: int = 64, scale: float = 1.0):
        super().__init__()
        self.n_frequencies = n_frequencies
        # Random Fourier features
        B = torch.randn(input_dim, n_frequencies) * scale
        self.register_buffer('B', B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = 2 * np.pi * x @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class DistanceOnlyPINN(nn.Module):
    """Model that only uses distance and time - maximum transferability.

    Input: (r, t, magnitude) - just 3 features
    Forces model to learn universal distance-time-magnitude relationship.
    """

    def __init__(self, hidden_dim: int = 256, num_layers: int = 6, n_fourier: int = 64):
        super().__init__()

        # Fourier embedding for (r, t)
        self.fourier = FourierEmbedding(2, n_fourier, scale=1.0)

        # Input: fourier(r,t) + magnitude
        input_dim = 2 * n_fourier + 1

        layers = [nn.Linear(input_dim, hidden_dim), nn.GELU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, 2))  # P and S wave

        self.net = nn.Sequential(*layers)

        # Learnable attenuation parameters
        self.log_q_p = nn.Parameter(torch.tensor(np.log(100.0), dtype=torch.float32))  # Q factor P
        self.log_q_s = nn.Parameter(torch.tensor(np.log(50.0), dtype=torch.float32))  # Q factor S

    def forward(self, r: torch.Tensor, t: torch.Tensor, mag: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            r: Epicentral distance (km) [N]
            t: Time since origin (s) [N]
            mag: Magnitude [N]
        """
        # Normalize inputs
        r_norm = r / 100.0  # Scale to ~1
        t_norm = t / 30.0   # Scale to ~1

        # Fourier embedding of (r, t)
        rt = torch.stack([r_norm, t_norm], dim=-1)
        rt_fourier = self.fourier(rt)

        # Concatenate with magnitude
        x = torch.cat([rt_fourier, mag.unsqueeze(-1) / 5.0], dim=-1)

        # Network prediction (raw amplitude pattern)
        raw = self.net(x)

        # Apply physics-based geometric spreading
        # Amplitude ~ 1/r * exp(-pi*f*r/(Q*v))
        r_safe = torch.clamp(r, min=1.0)
        geometric = 1.0 / r_safe

        # Magnitude scaling: 10^(1.5*M) / 10^(1.5*4) = 10^(1.5*(M-4))
        mag_scale = torch.pow(10.0, 0.5 * (mag - 4.0))

        # Combine
        return raw * geometric.unsqueeze(-1) * mag_scale.unsqueeze(-1)


class RelativeCoordPINN(nn.Module):
    """Model using source-relative spherical coordinates.

    Input: (r, theta, phi, t, depth, magnitude)
    Where r is distance, theta/phi are angles from source.
    """

    def __init__(self, hidden_dim: int = 256, num_layers: int = 6, n_fourier: int = 64):
        super().__init__()

        # Fourier for (r, theta, phi, t)
        self.fourier_space = FourierEmbedding(4, n_fourier, scale=1.0)

        input_dim = 2 * n_fourier + 2  # + depth + magnitude

        layers = [nn.Linear(input_dim, hidden_dim), nn.GELU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, 2))

        self.net = nn.Sequential(*layers)

    def forward(self, r: torch.Tensor, theta: torch.Tensor, phi: torch.Tensor,
                t: torch.Tensor, depth: torch.Tensor, mag: torch.Tensor) -> torch.Tensor:
        # Normalize
        r_norm = r / 100.0
        t_norm = t / 30.0
        depth_norm = depth / 50.0
        mag_norm = mag / 5.0

        # Fourier embedding
        space_time = torch.stack([r_norm, theta / np.pi, phi / np.pi, t_norm], dim=-1)
        fourier = self.fourier_space(space_time)

        x = torch.cat([fourier, depth_norm.unsqueeze(-1), mag_norm.unsqueeze(-1)], dim=-1)

        raw = self.net(x)

        # Geometric spreading
        r_safe = torch.clamp(r, min=1.0)
        geometric = 1.0 / r_safe
        mag_scale = torch.pow(10.0, 0.5 * (mag - 4.0))

        return raw * geometric.unsqueeze(-1) * mag_scale.unsqueeze(-1)


class PhysicsFeaturePINN(nn.Module):
    """Model with physics-informed feature engineering.

    Pre-computed features:
    - Travel time residual: t - r/v
    - Geometric spreading: 1/r
    - Expected P/S amplitude ratio
    - Magnitude scaling
    """

    def __init__(self, hidden_dim: int = 256, num_layers: int = 6, n_fourier: int = 64):
        super().__init__()

        # Learnable velocities
        self.log_vp = nn.Parameter(torch.tensor(np.log(6.0), dtype=torch.float32))
        self.log_vs = nn.Parameter(torch.tensor(np.log(3.5), dtype=torch.float32))

        # Input features: (r, t_residual_p, t_residual_s, depth, mag, geometric)
        self.fourier = FourierEmbedding(6, n_fourier, scale=1.0)

        input_dim = 2 * n_fourier

        layers = [nn.Linear(input_dim, hidden_dim), nn.GELU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, 2))

        self.net = nn.Sequential(*layers)

    @property
    def vp(self):
        return torch.exp(self.log_vp)

    @property
    def vs(self):
        return torch.exp(self.log_vs)

    def forward(self, r: torch.Tensor, t: torch.Tensor, depth: torch.Tensor,
                mag: torch.Tensor) -> torch.Tensor:
        # Compute physics features
        r_safe = torch.clamp(r, min=1.0)

        # Travel times
        t_p = r_safe / self.vp
        t_s = r_safe / self.vs

        # Residuals (phase information)
        t_res_p = t - t_p
        t_res_s = t - t_s

        # Geometric spreading
        geometric = 1.0 / r_safe

        # Build feature vector
        features = torch.stack([
            r / 100.0,
            t_res_p / 10.0,
            t_res_s / 10.0,
            depth / 50.0,
            mag / 5.0,
            geometric,
        ], dim=-1)

        fourier = self.fourier(features)
        raw = self.net(fourier)

        # Apply magnitude scaling
        mag_scale = torch.pow(10.0, 0.5 * (mag - 4.0))

        return raw * geometric.unsqueeze(-1) * mag_scale.unsqueeze(-1)


class DomainInvariantPINN(nn.Module):
    """Model with adversarial training to remove event-specific information.

    Uses gradient reversal to make encoder event-invariant.
    """

    def __init__(self, hidden_dim: int = 256, num_layers: int = 6, n_fourier: int = 64,
                 n_events: int = 50):
        super().__init__()

        self.fourier = FourierEmbedding(4, n_fourier, scale=1.0)  # (r, t, depth, mag)

        input_dim = 2 * n_fourier

        # Encoder (shared)
        encoder_layers = [nn.Linear(input_dim, hidden_dim), nn.GELU()]
        for _ in range(num_layers // 2):
            encoder_layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        self.encoder = nn.Sequential(*encoder_layers)

        # Predictor head
        predictor_layers = []
        for _ in range(num_layers // 2):
            predictor_layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        predictor_layers.append(nn.Linear(hidden_dim, 2))
        self.predictor = nn.Sequential(*predictor_layers)

        # Event discriminator (adversarial)
        self.discriminator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_events)
        )

    def forward(self, r: torch.Tensor, t: torch.Tensor, depth: torch.Tensor,
                mag: torch.Tensor, return_features: bool = False):
        r_safe = torch.clamp(r, min=1.0)

        features = torch.stack([
            r / 100.0,
            t / 30.0,
            depth / 50.0,
            mag / 5.0,
        ], dim=-1)

        fourier = self.fourier(features)
        encoded = self.encoder(fourier)

        # Prediction
        raw = self.predictor(encoded)

        # Geometric + magnitude scaling
        geometric = 1.0 / r_safe
        mag_scale = torch.pow(10.0, 0.5 * (mag - 4.0))
        output = raw * geometric.unsqueeze(-1) * mag_scale.unsqueeze(-1)

        if return_features:
            return output, encoded
        return output

    def discriminate(self, features: torch.Tensor) -> torch.Tensor:
        """Predict event ID from features."""
        return self.discriminator(features)


class GradientReversal(torch.autograd.Function):
    """Gradient reversal layer for adversarial training."""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


def load_data_for_transfer(
    catalog_dir: Path,
    device: torch.device,
    max_samples_per_event: int = 5000,
) -> Tuple[Dict, Dict, List[Dict], List[Dict]]:
    """Load data with physics-relevant features extracted."""

    event_files = sorted(catalog_dir.glob("wavefield_*.pt"))
    print(f"Found {len(event_files)} events")

    all_data = []
    all_meta = []

    for event_file in tqdm(event_files, desc="Loading events"):
        # Load data with event info embedded
        data = torch.load(event_file, weights_only=False)

        # Extract key fields
        inputs = data["inputs"]  # (x, y, z, t, ?, ?, dist)
        outputs = data["outputs"]  # (p_wave, s_wave)
        event_info = data.get("event", {})

        # Get event metadata
        event_id = event_info.get("id", event_file.stem)
        source_depth = event_info.get("depth_km", 30.0)
        magnitude = event_info.get("magnitude", 5.0)

        # Subsample if too many
        n_samples = min(inputs.shape[0], max_samples_per_event)
        if inputs.shape[0] > max_samples_per_event:
            idx = torch.randperm(inputs.shape[0])[:max_samples_per_event]
            inputs = inputs[idx]
            outputs = outputs[idx]

        # Extract features
        # Inputs: (x, y, z, t, ?, ?, dist)
        r = inputs[:, 6]  # Epicentral distance (km)
        t = inputs[:, 3]  # Time (s)

        # Compute angles from Cartesian
        theta = torch.atan2(inputs[:, 1], inputs[:, 0])  # Azimuth
        phi = torch.atan2(inputs[:, 2], torch.sqrt(inputs[:, 0]**2 + inputs[:, 1]**2))  # Elevation

        sample_data = {
            "r": r,
            "t": t,
            "theta": theta,
            "phi": phi,
            "depth": torch.full((n_samples,), source_depth, dtype=torch.float32),
            "mag": torch.full((n_samples,), magnitude, dtype=torch.float32),
            "outputs": outputs[:, :2] if outputs.shape[1] >= 2 else outputs,
            "event_id": event_id,
        }

        all_data.append(sample_data)
        all_meta.append({
            "event_id": event_id,
            "magnitude": magnitude,
            "depth": source_depth,
            "n_samples": n_samples,
        })

    # Split train/test by events
    n_events = len(all_data)
    n_train = int(0.8 * n_events)

    np.random.seed(42)
    perm = np.random.permutation(n_events)
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]

    # Combine train data
    train_data = {
        "r": torch.cat([all_data[i]["r"] for i in train_idx]),
        "t": torch.cat([all_data[i]["t"] for i in train_idx]),
        "theta": torch.cat([all_data[i]["theta"] for i in train_idx]),
        "phi": torch.cat([all_data[i]["phi"] for i in train_idx]),
        "depth": torch.cat([all_data[i]["depth"] for i in train_idx]),
        "mag": torch.cat([all_data[i]["mag"] for i in train_idx]),
        "outputs": torch.cat([all_data[i]["outputs"] for i in train_idx]),
        "event_idx": torch.cat([torch.full((all_data[i]["r"].shape[0],), idx, dtype=torch.long)
                                for idx, i in enumerate(train_idx)]),
    }

    test_data = {
        "r": torch.cat([all_data[i]["r"] for i in test_idx]),
        "t": torch.cat([all_data[i]["t"] for i in test_idx]),
        "theta": torch.cat([all_data[i]["theta"] for i in test_idx]),
        "phi": torch.cat([all_data[i]["phi"] for i in test_idx]),
        "depth": torch.cat([all_data[i]["depth"] for i in test_idx]),
        "mag": torch.cat([all_data[i]["mag"] for i in test_idx]),
        "outputs": torch.cat([all_data[i]["outputs"] for i in test_idx]),
    }

    # Move to device
    for k in train_data:
        train_data[k] = train_data[k].to(device)
    for k in test_data:
        test_data[k] = test_data[k].to(device)

    # Normalize outputs
    out_mean = train_data["outputs"].mean(dim=0, keepdim=True)
    out_std = train_data["outputs"].std(dim=0, keepdim=True) + 1e-8

    train_data["outputs"] = (train_data["outputs"] - out_mean) / out_std
    test_data["outputs"] = (test_data["outputs"] - out_mean) / out_std

    train_meta = [all_meta[i] for i in train_idx]
    test_meta = [all_meta[i] for i in test_idx]

    print(f"Train: {len(train_meta)} events, {len(train_data['r'])} samples")
    print(f"Test: {len(test_meta)} events, {len(test_data['r'])} samples")

    return train_data, test_data, train_meta, test_meta


def train_distance_only(
    train_data: Dict,
    test_data: Dict,
    device: torch.device,
    epochs: int = 200,
    batch_size: int = 2048,
) -> Tuple[nn.Module, Dict]:
    """Train distance-only model."""

    model = DistanceOnlyPINN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    n_samples = len(train_data["r"])
    n_batches = max(1, n_samples // batch_size)

    history = {"loss": [], "test_corr_p": [], "test_corr_s": []}

    for epoch in tqdm(range(epochs), desc="Distance-only"):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        epoch_loss = 0.0

        for batch in range(n_batches):
            idx = perm[batch * batch_size:(batch + 1) * batch_size]

            r = train_data["r"][idx]
            t = train_data["t"][idx]
            mag = train_data["mag"][idx]
            targets = train_data["outputs"][idx]

            optimizer.zero_grad()
            predictions = model(r, t, mag)
            loss = F.mse_loss(predictions, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        history["loss"].append(epoch_loss / n_batches)

        # Evaluate every 50 epochs
        if (epoch + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(test_data["r"], test_data["t"], test_data["mag"])
                pred_np = pred.cpu().numpy()
                true_np = test_data["outputs"].cpu().numpy()

                corr_p = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
                corr_s = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]

                history["test_corr_p"].append(float(corr_p) if not np.isnan(corr_p) else 0.0)
                history["test_corr_s"].append(float(corr_s) if not np.isnan(corr_s) else 0.0)

                tqdm.write(f"  Epoch {epoch+1}: r_P={corr_p:.4f}, r_S={corr_s:.4f}")

    return model, history


def train_physics_features(
    train_data: Dict,
    test_data: Dict,
    device: torch.device,
    epochs: int = 200,
    batch_size: int = 2048,
) -> Tuple[nn.Module, Dict]:
    """Train physics-feature model."""

    model = PhysicsFeaturePINN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    n_samples = len(train_data["r"])
    n_batches = max(1, n_samples // batch_size)

    history = {"loss": [], "test_corr_p": [], "test_corr_s": [], "vp": [], "vs": []}

    for epoch in tqdm(range(epochs), desc="Physics-features"):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        epoch_loss = 0.0

        for batch in range(n_batches):
            idx = perm[batch * batch_size:(batch + 1) * batch_size]

            r = train_data["r"][idx]
            t = train_data["t"][idx]
            depth = train_data["depth"][idx]
            mag = train_data["mag"][idx]
            targets = train_data["outputs"][idx]

            optimizer.zero_grad()
            predictions = model(r, t, depth, mag)
            loss = F.mse_loss(predictions, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        history["loss"].append(epoch_loss / n_batches)
        history["vp"].append(model.vp.item())
        history["vs"].append(model.vs.item())

        if (epoch + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(test_data["r"], test_data["t"], test_data["depth"], test_data["mag"])
                pred_np = pred.cpu().numpy()
                true_np = test_data["outputs"].cpu().numpy()

                corr_p = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
                corr_s = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]

                history["test_corr_p"].append(float(corr_p) if not np.isnan(corr_p) else 0.0)
                history["test_corr_s"].append(float(corr_s) if not np.isnan(corr_s) else 0.0)

                tqdm.write(f"  Epoch {epoch+1}: r_P={corr_p:.4f}, r_S={corr_s:.4f}, vp={model.vp.item():.2f}, vs={model.vs.item():.2f}")

    return model, history


def train_domain_invariant(
    train_data: Dict,
    test_data: Dict,
    device: torch.device,
    epochs: int = 200,
    batch_size: int = 2048,
    lambda_adv: float = 0.1,
) -> Tuple[nn.Module, Dict]:
    """Train domain-invariant model with adversarial loss."""

    n_events = int(train_data["event_idx"].max().item()) + 1
    model = DomainInvariantPINN(n_events=n_events).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    n_samples = len(train_data["r"])
    n_batches = max(1, n_samples // batch_size)

    history = {"loss": [], "adv_loss": [], "test_corr_p": [], "test_corr_s": []}

    for epoch in tqdm(range(epochs), desc="Domain-invariant"):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        epoch_loss = 0.0
        epoch_adv_loss = 0.0

        # Ramp up adversarial weight
        alpha = min(1.0, epoch / (epochs // 2)) * lambda_adv

        for batch in range(n_batches):
            idx = perm[batch * batch_size:(batch + 1) * batch_size]

            r = train_data["r"][idx]
            t = train_data["t"][idx]
            depth = train_data["depth"][idx]
            mag = train_data["mag"][idx]
            targets = train_data["outputs"][idx]
            event_ids = train_data["event_idx"][idx]

            optimizer.zero_grad()

            # Forward with features
            predictions, features = model(r, t, depth, mag, return_features=True)

            # Prediction loss
            pred_loss = F.mse_loss(predictions, targets)

            # Adversarial loss (with gradient reversal)
            reversed_features = GradientReversal.apply(features, alpha)
            event_logits = model.discriminate(reversed_features)
            adv_loss = F.cross_entropy(event_logits, event_ids)

            # Total loss
            loss = pred_loss + alpha * adv_loss
            loss.backward()
            optimizer.step()

            epoch_loss += pred_loss.item()
            epoch_adv_loss += adv_loss.item()

        scheduler.step()
        history["loss"].append(epoch_loss / n_batches)
        history["adv_loss"].append(epoch_adv_loss / n_batches)

        if (epoch + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(test_data["r"], test_data["t"], test_data["depth"], test_data["mag"])
                pred_np = pred.cpu().numpy()
                true_np = test_data["outputs"].cpu().numpy()

                corr_p = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
                corr_s = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]

                history["test_corr_p"].append(float(corr_p) if not np.isnan(corr_p) else 0.0)
                history["test_corr_s"].append(float(corr_s) if not np.isnan(corr_s) else 0.0)

                tqdm.write(f"  Epoch {epoch+1}: r_P={corr_p:.4f}, r_S={corr_s:.4f}, adv={epoch_adv_loss/n_batches:.4f}")

    return model, history


def evaluate_model(model: nn.Module, test_data: Dict, model_type: str) -> Dict:
    """Evaluate model on test data."""
    model.eval()

    with torch.no_grad():
        if model_type == "distance_only":
            pred = model(test_data["r"], test_data["t"], test_data["mag"])
        elif model_type == "physics_features":
            pred = model(test_data["r"], test_data["t"], test_data["depth"], test_data["mag"])
        elif model_type == "domain_invariant":
            pred = model(test_data["r"], test_data["t"], test_data["depth"], test_data["mag"])
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        pred_np = pred.cpu().numpy()
        true_np = test_data["outputs"].cpu().numpy()

        corr_p = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
        corr_s = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]

        mse_p = np.mean((pred_np[:, 0] - true_np[:, 0])**2)
        mse_s = np.mean((pred_np[:, 1] - true_np[:, 1])**2)

    return {
        "corr_p": float(corr_p) if not np.isnan(corr_p) else 0.0,
        "corr_s": float(corr_s) if not np.isnan(corr_s) else 0.0,
        "mse_p": float(mse_p),
        "mse_s": float(mse_s),
    }


def main():
    parser = argparse.ArgumentParser(description="Transferable PINN experiments")
    parser.add_argument("--catalog-dir", type=str, default="data/philippine_catalog")
    parser.add_argument("--method", type=str, choices=["distance_only", "physics_features", "domain_invariant", "all"],
                        default="all")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--quick", action="store_true", help="Quick test with fewer epochs")

    args = parser.parse_args()

    if args.quick:
        args.epochs = 100

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("=" * 70)
    print("TRANSFERABLE PINN EXPERIMENTS")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")

    # Load data
    catalog_dir = Path(args.catalog_dir)
    train_data, test_data, train_meta, test_meta = load_data_for_transfer(catalog_dir, device)

    results = {}

    methods = ["distance_only", "physics_features", "domain_invariant"] if args.method == "all" else [args.method]

    for method in methods:
        print(f"\n{'='*70}")
        print(f"METHOD: {method.upper()}")
        print("="*70)

        start_time = time.time()

        if method == "distance_only":
            model, history = train_distance_only(train_data, test_data, device, epochs=args.epochs)
        elif method == "physics_features":
            model, history = train_physics_features(train_data, test_data, device, epochs=args.epochs)
        elif method == "domain_invariant":
            model, history = train_domain_invariant(train_data, test_data, device, epochs=args.epochs)

        train_time = time.time() - start_time

        # Final evaluation
        eval_results = evaluate_model(model, test_data, method)

        results[method] = {
            **eval_results,
            "train_time": train_time,
            "history": history,
        }

        print(f"\nResults for {method}:")
        print(f"  P-wave correlation: {eval_results['corr_p']:.4f}")
        print(f"  S-wave correlation: {eval_results['corr_s']:.4f}")
        print(f"  Training time: {train_time:.1f}s")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY OF RESULTS")
    print("=" * 70)
    print(f"{'Method':<20} {'r_P':>10} {'r_S':>10} {'Time (s)':>10}")
    print("-" * 50)
    for method, res in results.items():
        print(f"{method:<20} {res['corr_p']:>10.4f} {res['corr_s']:>10.4f} {res['train_time']:>10.1f}")

    # Save results
    output_path = ROOT / "artifacts" / "transferable_pinn_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove non-serializable items
    save_results = {}
    for method, res in results.items():
        save_results[method] = {k: v for k, v in res.items() if k != "history"}

    with open(output_path, "w") as f:
        json.dump(save_results, f, indent=2)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
