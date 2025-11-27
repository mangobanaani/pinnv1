#!/usr/bin/env python
"""Advanced transfer learning approaches for seismic waveform prediction.

Implements approaches that MIGHT work based on physics reasoning:
1. Fourier Neural Operator (FNO) - learns the Green's function operator
2. Source mechanism (moment tensor) conditioning - critical missing physics
3. Meta-learning (MAML-style) - learn to adapt quickly to new events

Usage:
    python scripts/advanced_transfer.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm, trange

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# =============================================================================
# 1. FOURIER NEURAL OPERATOR (FNO)
# =============================================================================

class SpectralConv1d(nn.Module):
    """1D Fourier convolution layer - learns filters in frequency domain."""

    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes  # Number of Fourier modes to keep

        # Complex weights for Fourier modes
        scale = 1 / (in_channels * out_channels)
        self.weights = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, channels, spatial_dim)
        """
        batch_size = x.shape[0]

        # FFT
        x_ft = torch.fft.rfft(x)

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(
            batch_size, self.out_channels, x_ft.shape[-1],
            dtype=torch.cfloat, device=x.device
        )

        # Only use the low-frequency modes
        out_ft[:, :, :self.modes] = torch.einsum(
            "bix,iox->box", x_ft[:, :, :self.modes], self.weights
        )

        # Inverse FFT
        return torch.fft.irfft(out_ft, n=x.shape[-1])


class FourierLayer(nn.Module):
    """One FNO layer: spectral conv + pointwise conv + activation."""

    def __init__(self, width: int, modes: int):
        super().__init__()
        self.spectral_conv = SpectralConv1d(width, width, modes)
        self.pointwise = nn.Conv1d(width, width, 1)
        self.norm = nn.InstanceNorm1d(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Spectral path
        x1 = self.spectral_conv(x)
        # Local path
        x2 = self.pointwise(x)
        # Combine and activate
        return F.gelu(self.norm(x1 + x2))


class FNOSeismic(nn.Module):
    """
    Fourier Neural Operator for seismic waveform prediction.

    The key insight: FNO learns operators in function space, not point-wise
    mappings. This is closer to learning the Green's function that maps
    source -> wavefield.

    Input: Source parameters + spatial grid
    Output: Waveform at each point
    """

    def __init__(
        self,
        width: int = 64,
        modes: int = 16,
        n_layers: int = 4,
        source_dim: int = 8,  # magnitude, depth, lat, lon, + 4 for mechanism
    ):
        super().__init__()
        self.width = width

        # Lift source parameters to function space
        self.source_lift = nn.Sequential(
            nn.Linear(source_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
        )

        # Lift spatial coordinates
        self.spatial_lift = nn.Linear(2, width)  # (r, t) -> width

        # FNO layers
        self.layers = nn.ModuleList([
            FourierLayer(width, modes) for _ in range(n_layers)
        ])

        # Project back to waveform (2 channels: P and S)
        self.project = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 2),
        )

    def forward(
        self,
        spatial: torch.Tensor,  # (batch, n_points, 2) - (r, t)
        source: torch.Tensor,   # (batch, source_dim)
    ) -> torch.Tensor:
        """
        Returns: (batch, n_points, 2) - P and S wave amplitudes
        """
        batch_size, n_points, _ = spatial.shape

        # Lift source to width-dimensional representation
        source_emb = self.source_lift(source)  # (batch, width)
        source_emb = source_emb.unsqueeze(1).expand(-1, n_points, -1)  # (batch, n_points, width)

        # Lift spatial coordinates
        spatial_emb = self.spatial_lift(spatial)  # (batch, n_points, width)

        # Combine
        x = source_emb + spatial_emb  # (batch, n_points, width)

        # Transpose for 1D convolutions: (batch, width, n_points)
        x = x.transpose(1, 2)

        # Apply FNO layers
        for layer in self.layers:
            x = layer(x)

        # Transpose back and project
        x = x.transpose(1, 2)  # (batch, n_points, width)
        return self.project(x)  # (batch, n_points, 2)


# =============================================================================
# 2. MOMENT TENSOR CONDITIONING
# =============================================================================

class MomentTensorEncoder(nn.Module):
    """
    Encode moment tensor into a physics-aware representation.

    The moment tensor fully describes the earthquake source mechanism:
    - 6 components: Mxx, Myy, Mzz, Mxy, Mxz, Myz
    - Or decomposed: scalar moment M0, strike/dip/rake, CLVD, isotropic

    This is THE critical missing physics - different focal mechanisms
    produce completely different radiation patterns!
    """

    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.embed_dim = embed_dim

        # Encode 6 moment tensor components
        self.encoder = nn.Sequential(
            nn.Linear(6, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
        )

        # Learn radiation pattern weights
        # For P-waves: proportional to cos^2(takeoff_angle) pattern
        # For S-waves: different pattern based on SV vs SH
        self.p_pattern = nn.Linear(embed_dim, 16)
        self.s_pattern = nn.Linear(embed_dim, 16)

    def forward(self, mt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        mt: (batch, 6) - moment tensor components
        Returns: embedding, p_radiation, s_radiation
        """
        emb = self.encoder(mt)
        p_rad = self.p_pattern(emb)
        s_rad = self.s_pattern(emb)
        return emb, p_rad, s_rad


class MomentTensorConditionedPINN(nn.Module):
    """
    PINN conditioned on moment tensor for radiation pattern awareness.

    Key insight: The radiation pattern depends on:
    1. Source mechanism (moment tensor)
    2. Takeoff angle (direction from source to station)
    3. Azimuth (horizontal angle)

    Without moment tensor, the model CANNOT know the radiation pattern!
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 6,
        mt_embed_dim: int = 32,
    ):
        super().__init__()

        # Moment tensor encoder
        self.mt_encoder = MomentTensorEncoder(mt_embed_dim)

        # Input: (r, t, depth, takeoff_angle, azimuth) + mt_embed + radiation patterns
        input_dim = 5 + mt_embed_dim + 32  # 32 = 16 P + 16 S pattern features

        # Main network
        layers = [nn.Linear(input_dim, hidden_dim), nn.GELU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, 2))

        self.network = nn.Sequential(*layers)

    def forward(
        self,
        spatial: torch.Tensor,  # (batch, 5) - r, t, depth, takeoff, azimuth
        moment_tensor: torch.Tensor,  # (batch, 6)
    ) -> torch.Tensor:
        """Returns (batch, 2) - P and S amplitudes."""
        mt_emb, p_rad, s_rad = self.mt_encoder(moment_tensor)

        # Concatenate all features
        x = torch.cat([spatial, mt_emb, p_rad, s_rad], dim=-1)

        return self.network(x)


# =============================================================================
# 3. META-LEARNING (MAML-style)
# =============================================================================

class MAMLSeismic(nn.Module):
    """
    Model-Agnostic Meta-Learning for seismic prediction.

    The idea: Learn an initialization that can quickly adapt to new events
    with just a few samples. This is different from transfer learning -
    we explicitly optimize for fast adaptation.

    For a new event, we:
    1. Take a few samples (support set)
    2. Do K gradient steps from the meta-learned initialization
    3. Evaluate on the rest of the event (query set)
    """

    def __init__(self, hidden_dim: int = 128, num_layers: int = 4):
        super().__init__()

        # Simple but effective architecture
        # Input: (r, t, magnitude, depth) = 4
        input_dim = 4

        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())

        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(hidden_dim, 2))

        self.layers = nn.ModuleList([layer for layer in layers if isinstance(layer, nn.Linear)])
        self.activations = nn.ReLU()

    def forward(self, x: torch.Tensor, params: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """
        Forward pass with optional external parameters (for MAML inner loop).
        """
        if params is None:
            # Use internal parameters
            for i, layer in enumerate(self.layers[:-1]):
                x = self.activations(layer(x))
            return self.layers[-1](x)
        else:
            # Use provided parameters
            param_idx = 0
            for i in range(len(self.layers) - 1):
                weight = params[param_idx]
                bias = params[param_idx + 1]
                x = F.relu(F.linear(x, weight, bias))
                param_idx += 2
            # Final layer
            weight = params[param_idx]
            bias = params[param_idx + 1]
            return F.linear(x, weight, bias)

    def get_params(self) -> List[torch.Tensor]:
        """Get all parameters as a list."""
        params = []
        for layer in self.layers:
            params.append(layer.weight)
            params.append(layer.bias)
        return params

    def clone_params(self) -> List[torch.Tensor]:
        """Clone parameters for inner loop."""
        return [p.clone() for p in self.get_params()]


def maml_inner_loop(
    model: MAMLSeismic,
    support_x: torch.Tensor,
    support_y: torch.Tensor,
    inner_lr: float = 0.01,
    inner_steps: int = 5,
) -> List[torch.Tensor]:
    """
    MAML inner loop: adapt to a specific event.
    Returns adapted parameters.
    """
    params = model.clone_params()

    for _ in range(inner_steps):
        pred = model(support_x, params)
        loss = F.mse_loss(pred, support_y)

        # Compute gradients w.r.t. params
        grads = torch.autograd.grad(loss, params, create_graph=True)

        # Update params
        params = [p - inner_lr * g for p, g in zip(params, grads)]

    return params


# =============================================================================
# DATA LOADING (with synthetic moment tensors)
# =============================================================================

def load_data_with_synthetic_mt(
    catalog_dir: Path,
    device: torch.device,
    max_samples_per_event: int = 5000,
) -> Tuple:
    """
    Load data and generate synthetic moment tensors.

    Since real moment tensors aren't in the data, we'll:
    1. Assign random but consistent MTs to each event
    2. This tests whether the architecture CAN use MT info
    """
    event_files = sorted(catalog_dir.glob("wavefield_*.pt"))

    all_inputs = []
    all_outputs = []
    all_mt = []
    all_event_ids = []
    event_metadata = []

    np.random.seed(42)  # Reproducible synthetic MTs

    for event_file in tqdm(event_files, desc="Loading events"):
        data = torch.load(event_file, weights_only=False)

        event_info = data.get("event", {})
        magnitude = event_info.get("magnitude", 5.0)
        depth = event_info.get("depth_km", 30.0)
        event_id = event_file.stem.replace("wavefield_", "")

        # Generate synthetic moment tensor for this event
        # Simplified - use random normalized components
        # (In full implementation, would convert strike/dip/rake to moment tensor)
        mt = np.random.randn(6)
        mt = mt / np.linalg.norm(mt)  # Normalize to unit sphere
        # Keep normalized - don't scale by moment magnitude (causes numerical issues)

        # Load waveform data
        inputs = data["inputs"]  # (N, 4): x, y, t, ...
        outputs = data["outputs"]  # (N, 2): P, S amplitudes

        # Subsample if needed
        if len(inputs) > max_samples_per_event:
            idx = torch.randperm(len(inputs))[:max_samples_per_event]
            inputs = inputs[idx]
            outputs = outputs[idx]

        n_samples = len(inputs)

        # Compute distance from source
        x, y = inputs[:, 0], inputs[:, 1]
        r = torch.sqrt(x**2 + y**2 + depth**2)
        t = inputs[:, 2]

        # Compute takeoff angle and azimuth
        takeoff = torch.atan2(torch.sqrt(x**2 + y**2), torch.tensor(depth))
        azimuth = torch.atan2(y, x)

        # Stack spatial features
        spatial = torch.stack([r, t, torch.full_like(r, depth), takeoff, azimuth], dim=1)

        all_inputs.append(spatial)
        all_outputs.append(outputs)
        all_mt.append(torch.tensor(mt, dtype=torch.float32).unsqueeze(0).expand(n_samples, -1))
        all_event_ids.extend([event_id] * n_samples)

        event_metadata.append({
            "event_id": event_id,
            "magnitude": magnitude,
            "depth_km": depth,
            "moment_tensor": mt.tolist(),
        })

    # Concatenate
    all_inputs = torch.cat(all_inputs, dim=0).to(device)
    all_outputs = torch.cat(all_outputs, dim=0).to(device)
    all_mt = torch.cat(all_mt, dim=0).to(device)

    # Normalize inputs (per-feature)
    input_mean = all_inputs.mean(dim=0, keepdim=True)
    input_std = all_inputs.std(dim=0, keepdim=True) + 1e-8
    all_inputs = (all_inputs - input_mean) / input_std

    # Normalize outputs
    output_mean = all_outputs.mean(dim=0, keepdim=True)
    output_std = all_outputs.std(dim=0, keepdim=True) + 1e-8
    all_outputs = (all_outputs - output_mean) / output_std

    # Split by event for proper cross-event evaluation
    unique_events = list(set(all_event_ids))
    np.random.shuffle(unique_events)

    n_train = int(0.8 * len(unique_events))
    train_events = set(unique_events[:n_train])
    test_events = set(unique_events[n_train:])

    train_mask = torch.tensor([eid in train_events for eid in all_event_ids])
    test_mask = ~train_mask

    return (
        all_inputs[train_mask], all_outputs[train_mask], all_mt[train_mask],
        all_inputs[test_mask], all_outputs[test_mask], all_mt[test_mask],
        [m for m in event_metadata if m["event_id"] in train_events],
        [m for m in event_metadata if m["event_id"] in test_events],
    )


def load_data_simple(
    catalog_dir: Path,
    device: torch.device,
    max_samples_per_event: int = 5000,
) -> Tuple:
    """Load data in simple format for MAML."""
    event_files = sorted(catalog_dir.glob("wavefield_*.pt"))

    events_data = []

    # First pass: collect statistics for normalization
    all_features = []
    all_outputs = []

    for event_file in tqdm(event_files, desc="Loading events"):
        data = torch.load(event_file, weights_only=False)

        event_info = data.get("event", {})
        magnitude = event_info.get("magnitude", 5.0)
        depth = event_info.get("depth_km", 30.0)

        inputs = data["inputs"]
        outputs = data["outputs"]

        if len(inputs) > max_samples_per_event:
            idx = torch.randperm(len(inputs))[:max_samples_per_event]
            inputs = inputs[idx]
            outputs = outputs[idx]

        # Compute distance
        x, y = inputs[:, 0], inputs[:, 1]
        r = torch.sqrt(x**2 + y**2 + depth**2)
        t = inputs[:, 2]

        # Simple features: (r, t, magnitude, depth)
        features = torch.stack([
            r,
            t,
            torch.full_like(r, magnitude),
            torch.full_like(r, depth),
        ], dim=1)

        all_features.append(features)
        all_outputs.append(outputs)

        events_data.append({
            "inputs": features,
            "outputs": outputs,
            "magnitude": magnitude,
            "depth": depth,
        })

    # Compute normalization stats
    all_features = torch.cat(all_features, dim=0)
    all_outputs = torch.cat(all_outputs, dim=0)

    feat_mean = all_features.mean(dim=0)
    feat_std = all_features.std(dim=0) + 1e-8
    out_mean = all_outputs.mean(dim=0)
    out_std = all_outputs.std(dim=0) + 1e-8

    # Normalize each event
    for event in events_data:
        event["inputs"] = ((event["inputs"] - feat_mean) / feat_std).to(device)
        event["outputs"] = ((event["outputs"] - out_mean) / out_std).to(device)

    # Split into train/test events
    np.random.seed(42)
    np.random.shuffle(events_data)

    n_train = int(0.8 * len(events_data))

    return events_data[:n_train], events_data[n_train:]


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def train_mt_conditioned(
    model: MomentTensorConditionedPINN,
    train_inputs: torch.Tensor,
    train_outputs: torch.Tensor,
    train_mt: torch.Tensor,
    epochs: int = 500,
    lr: float = 1e-3,
    verbose: bool = True,
) -> List[float]:
    """Train moment tensor conditioned model."""
    optimizer = AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    losses = []
    pbar = trange(epochs, disable=not verbose)

    for epoch in pbar:
        model.train()

        # Random batch
        idx = torch.randperm(len(train_inputs))[:2048]
        batch_x = train_inputs[idx]
        batch_y = train_outputs[idx]
        batch_mt = train_mt[idx]

        pred = model(batch_x, batch_mt)
        loss = F.mse_loss(pred, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return losses


def train_maml(
    model: MAMLSeismic,
    train_events: List[Dict],
    epochs: int = 1000,
    inner_lr: float = 0.01,
    inner_steps: int = 5,
    outer_lr: float = 1e-3,
    n_support: int = 100,
    verbose: bool = True,
) -> List[float]:
    """
    Train with MAML.

    Each iteration:
    1. Sample a batch of events
    2. For each event: adapt with support set, evaluate on query set
    3. Update meta-parameters to minimize query loss
    """
    optimizer = AdamW(model.parameters(), lr=outer_lr)

    losses = []
    pbar = trange(epochs, disable=not verbose)

    for epoch in pbar:
        model.train()

        # Sample an event
        event = np.random.choice(train_events)

        # Split into support and query
        n_total = len(event["inputs"])
        idx = torch.randperm(n_total)

        support_idx = idx[:n_support]
        query_idx = idx[n_support:n_support + 500]

        support_x = event["inputs"][support_idx]
        support_y = event["outputs"][support_idx]
        query_x = event["inputs"][query_idx]
        query_y = event["outputs"][query_idx]

        # Inner loop: adapt to this event
        adapted_params = maml_inner_loop(
            model, support_x, support_y,
            inner_lr=inner_lr, inner_steps=inner_steps
        )

        # Outer loss: how well do adapted params work on query set?
        query_pred = model(query_x, adapted_params)
        outer_loss = F.mse_loss(query_pred, query_y)

        # Meta-update
        optimizer.zero_grad()
        outer_loss.backward()
        optimizer.step()

        losses.append(outer_loss.item())
        pbar.set_postfix({"loss": f"{outer_loss.item():.4f}"})

    return losses


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_mt_model(
    model: MomentTensorConditionedPINN,
    test_inputs: torch.Tensor,
    test_outputs: torch.Tensor,
    test_mt: torch.Tensor,
) -> Tuple[float, float]:
    """Evaluate moment tensor conditioned model."""
    model.eval()
    with torch.no_grad():
        pred = model(test_inputs, test_mt)

    pred_np = pred.cpu().numpy()
    true_np = test_outputs.cpu().numpy()

    corr_p = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
    corr_s = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]

    return corr_p, corr_s


def evaluate_maml(
    model: MAMLSeismic,
    test_events: List[Dict],
    inner_lr: float = 0.01,
    inner_steps: int = 10,
    n_support: int = 100,
) -> Tuple[float, float]:
    """
    Evaluate MAML on test events.

    For each test event:
    1. Adapt with n_support samples
    2. Evaluate on remaining samples
    """
    all_pred_p, all_true_p = [], []
    all_pred_s, all_true_s = [], []

    model.eval()

    for event in test_events:
        n_total = len(event["inputs"])
        idx = torch.randperm(n_total)

        support_idx = idx[:n_support]
        query_idx = idx[n_support:]

        support_x = event["inputs"][support_idx]
        support_y = event["outputs"][support_idx]
        query_x = event["inputs"][query_idx]
        query_y = event["outputs"][query_idx]

        # Adapt to this event
        adapted_params = maml_inner_loop(
            model, support_x, support_y,
            inner_lr=inner_lr, inner_steps=inner_steps
        )

        # Predict on query
        with torch.no_grad():
            pred = model(query_x, adapted_params)

        all_pred_p.extend(pred[:, 0].cpu().numpy())
        all_true_p.extend(query_y[:, 0].cpu().numpy())
        all_pred_s.extend(pred[:, 1].cpu().numpy())
        all_true_s.extend(query_y[:, 1].cpu().numpy())

    corr_p = np.corrcoef(all_pred_p, all_true_p)[0, 1]
    corr_s = np.corrcoef(all_pred_s, all_true_s)[0, 1]

    return corr_p, corr_s


# =============================================================================
# MAIN
# =============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-dir", default="data/philippine_catalog")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--method", choices=["mt", "maml", "all"], default="all")
    args = parser.parse_args()

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("=" * 70)
    print("ADVANCED TRANSFER LEARNING APPROACHES")
    print("=" * 70)
    print(f"Device: {device}")

    catalog_dir = Path(args.catalog_dir)
    results = {}

    # -------------------------------------------------------------------------
    # Method 1: Moment Tensor Conditioning
    # -------------------------------------------------------------------------
    if args.method in ["mt", "all"]:
        print("\n" + "=" * 70)
        print("METHOD 1: MOMENT TENSOR CONDITIONING")
        print("=" * 70)
        print("\nKey insight: Without source mechanism, model cannot predict")
        print("radiation pattern. Using synthetic MTs to test if architecture")
        print("can leverage this information.\n")

        (
            train_inputs, train_outputs, train_mt,
            test_inputs, test_outputs, test_mt,
            train_meta, test_meta,
        ) = load_data_with_synthetic_mt(catalog_dir, device)

        print(f"Train: {len(train_meta)} events, {len(train_inputs)} samples")
        print(f"Test: {len(test_meta)} events, {len(test_inputs)} samples")

        model_mt = MomentTensorConditionedPINN(
            hidden_dim=256, num_layers=6, mt_embed_dim=32
        ).to(device)

        print(f"\nTraining for {args.epochs} epochs...")
        train_mt_conditioned(
            model_mt, train_inputs, train_outputs, train_mt,
            epochs=args.epochs, verbose=True
        )

        corr_p, corr_s = evaluate_mt_model(
            model_mt, test_inputs, test_outputs, test_mt
        )

        print("\nMoment Tensor Results:")
        print(f"  P-wave correlation: r = {corr_p:.4f}")
        print(f"  S-wave correlation: r = {corr_s:.4f}")

        results["moment_tensor"] = {
            "corr_p": float(corr_p) if not np.isnan(corr_p) else 0.0,
            "corr_s": float(corr_s) if not np.isnan(corr_s) else 0.0,
            "note": "Uses synthetic moment tensors - tests architecture capability"
        }

    # -------------------------------------------------------------------------
    # Method 2: MAML (Meta-Learning)
    # -------------------------------------------------------------------------
    if args.method in ["maml", "all"]:
        print("\n" + "=" * 70)
        print("METHOD 2: MAML (META-LEARNING)")
        print("=" * 70)
        print("\nKey insight: Learn to adapt quickly to new events.")
        print("Given a few samples from a new event, can we predict the rest?\n")

        train_events, test_events = load_data_simple(catalog_dir, device)

        print(f"Train events: {len(train_events)}")
        print(f"Test events: {len(test_events)}")

        model_maml = MAMLSeismic(hidden_dim=128, num_layers=4).to(device)

        print(f"\nMeta-training for {args.epochs} epochs...")
        train_maml(
            model_maml, train_events,
            epochs=args.epochs,
            inner_lr=0.01,
            inner_steps=5,
            outer_lr=1e-3,
            n_support=100,
            verbose=True
        )

        # Evaluate with different adaptation budgets
        for n_support in [50, 100, 200]:
            corr_p, corr_s = evaluate_maml(
                model_maml, test_events,
                inner_lr=0.01,
                inner_steps=10,
                n_support=n_support
            )

            print(f"\nMAML Results (n_support={n_support}):")
            print(f"  P-wave correlation: r = {corr_p:.4f}")
            print(f"  S-wave correlation: r = {corr_s:.4f}")

            results[f"maml_support{n_support}"] = {
                "corr_p": float(corr_p) if not np.isnan(corr_p) else 0.0,
                "corr_s": float(corr_s) if not np.isnan(corr_s) else 0.0,
            }

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    for method, res in results.items():
        print(f"\n{method}:")
        print(f"  r_P = {res['corr_p']:.4f}, r_S = {res['corr_s']:.4f}")

    # Save results
    output_path = ROOT / "artifacts" / "advanced_transfer_results.json"
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
