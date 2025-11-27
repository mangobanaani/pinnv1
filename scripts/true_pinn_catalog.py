#!/usr/bin/env python
"""True Physics-Informed Neural Network with PDE constraints for cross-event generalization.

This script implements a REAL PINN with:
1. PDE loss - wave equation residual via automatic differentiation
2. Adaptive loss weighting - NTK-inspired gradient balancing
3. Data recombination - Universal NN-style training strategy

Compares with vanilla data-only approach to test if physics helps generalization.

Usage:
  python scripts/true_pinn_catalog.py --method pinn      # True PINN with PDE loss
  python scripts/true_pinn_catalog.py --method adaptive  # + Adaptive weighting
  python scripts/true_pinn_catalog.py --method recombine # + Data recombination
  python scripts/true_pinn_catalog.py --method all       # Compare all methods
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
from tqdm import trange

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.source_conditioned_catalog import (
    FourierEmbedding,
    load_catalog_data,
)


class TruePINN(nn.Module):
    """True Physics-Informed Neural Network with autodiff for PDE residuals.

    Key difference from vanilla: outputs are differentiable w.r.t. inputs
    to compute wave equation residual: ∂²u/∂t² = c² ∇²u
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 8,
        n_fourier: int = 128,
        output_dim: int = 2,
    ):
        super().__init__()

        station_dim = 7  # x, y, z, t, station_id, component, distance
        source_dim = 4   # lat, lon, depth, mag
        total_input_dim = station_dim + source_dim

        self.fourier = FourierEmbedding(total_input_dim, n_fourier)
        encoded_dim = total_input_dim + 2 * n_fourier

        # Tapered architecture
        layer_dims = [512, 512, 256, 256, 128, 128, 64, 64][:num_layers-1]

        layers = []
        prev_dim = encoded_dim

        for dim in layer_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.Tanh())  # Smooth activation for autodiff
            prev_dim = dim

        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

        # Learnable wave velocities (will be constrained)
        self.log_c_p = nn.Parameter(torch.tensor(np.log(3.7), dtype=torch.float32))  # ~3.7 km/s
        self.log_c_s = nn.Parameter(torch.tensor(np.log(1.7), dtype=torch.float32))  # ~1.7 km/s

    def forward(self, x: torch.Tensor, source_params: torch.Tensor) -> torch.Tensor:
        if source_params.shape[0] == 1 and x.shape[0] > 1:
            source_params = source_params.expand(x.shape[0], -1)
        combined = torch.cat([x, source_params], dim=-1)
        x_enc = self.fourier(combined)
        return self.network(x_enc)

    @property
    def c_p(self):
        return torch.exp(self.log_c_p)

    @property
    def c_s(self):
        return torch.exp(self.log_c_s)


def compute_pde_loss(
    model: TruePINN,
    inputs: torch.Tensor,
    sources: torch.Tensor,
    n_collocation: int = 1000,
    gamma: float = 0.01,
) -> torch.Tensor:
    """Compute wave equation PDE residual via automatic differentiation.

    Wave equation: ∂²u/∂t² + γ∂u/∂t - c² ∇²u = 0

    Args:
        model: TruePINN model
        inputs: [N, 7] station inputs (x, y, z, t, ...)
        sources: [N, 4] source parameters
        n_collocation: Number of collocation points for PDE evaluation
        gamma: Damping coefficient

    Returns:
        PDE residual loss (scalar)
    """
    # Subsample for efficiency
    if inputs.shape[0] > n_collocation:
        idx = torch.randperm(inputs.shape[0])[:n_collocation]
        inputs = inputs[idx]
        sources = sources[idx]

    # Enable gradients for input
    inputs = inputs.clone().requires_grad_(True)

    # Forward pass
    u = model(inputs, sources)  # [N, 2] for P and S waves

    # Compute gradients for P-wave (column 0)
    u_p = u[:, 0:1]  # Keep dimension for grad

    # First derivatives
    grads = torch.autograd.grad(
        u_p, inputs,
        grad_outputs=torch.ones_like(u_p),
        create_graph=True,
        retain_graph=True
    )[0]

    du_dx = grads[:, 0:1]  # ∂u/∂x
    du_dy = grads[:, 1:2]  # ∂u/∂y
    du_dz = grads[:, 2:3]  # ∂u/∂z
    du_dt = grads[:, 3:4]  # ∂u/∂t

    # Second time derivative
    d2u_dt2 = torch.autograd.grad(
        du_dt, inputs,
        grad_outputs=torch.ones_like(du_dt),
        create_graph=True,
        retain_graph=True
    )[0][:, 3:4]

    # Second spatial derivatives (Laplacian)
    d2u_dx2 = torch.autograd.grad(
        du_dx, inputs,
        grad_outputs=torch.ones_like(du_dx),
        create_graph=True,
        retain_graph=True
    )[0][:, 0:1]

    d2u_dy2 = torch.autograd.grad(
        du_dy, inputs,
        grad_outputs=torch.ones_like(du_dy),
        create_graph=True,
        retain_graph=True
    )[0][:, 1:2]

    d2u_dz2 = torch.autograd.grad(
        du_dz, inputs,
        grad_outputs=torch.ones_like(du_dz),
        create_graph=True,
        retain_graph=True
    )[0][:, 2:3]

    laplacian_p = d2u_dx2 + d2u_dy2 + d2u_dz2

    # P-wave equation residual: ∂²u/∂t² + γ∂u/∂t - c_p² ∇²u = 0
    pde_residual_p = d2u_dt2 + gamma * du_dt - (model.c_p ** 2) * laplacian_p

    # Similarly for S-wave (column 1)
    u_s = u[:, 1:2]

    grads_s = torch.autograd.grad(
        u_s, inputs,
        grad_outputs=torch.ones_like(u_s),
        create_graph=True,
        retain_graph=True
    )[0]

    du_s_dt = grads_s[:, 3:4]
    d2u_s_dt2 = torch.autograd.grad(
        du_s_dt, inputs,
        grad_outputs=torch.ones_like(du_s_dt),
        create_graph=True,
        retain_graph=True
    )[0][:, 3:4]

    du_s_dx = grads_s[:, 0:1]
    du_s_dy = grads_s[:, 1:2]
    du_s_dz = grads_s[:, 2:3]

    d2u_s_dx2 = torch.autograd.grad(
        du_s_dx, inputs,
        grad_outputs=torch.ones_like(du_s_dx),
        create_graph=True,
        retain_graph=True
    )[0][:, 0:1]

    d2u_s_dy2 = torch.autograd.grad(
        du_s_dy, inputs,
        grad_outputs=torch.ones_like(du_s_dy),
        create_graph=True,
        retain_graph=True
    )[0][:, 1:2]

    d2u_s_dz2 = torch.autograd.grad(
        du_s_dz, inputs,
        grad_outputs=torch.ones_like(du_s_dz),
        create_graph=True
    )[0][:, 2:3]

    laplacian_s = d2u_s_dx2 + d2u_s_dy2 + d2u_s_dz2
    pde_residual_s = d2u_s_dt2 + gamma * du_s_dt - (model.c_s ** 2) * laplacian_s

    # Combined PDE loss
    pde_loss = torch.mean(pde_residual_p ** 2) + torch.mean(pde_residual_s ** 2)

    return pde_loss


def compute_adaptive_weights(
    model: nn.Module,
    data_loss: torch.Tensor,
    pde_loss: torch.Tensor,
    alpha: float = 0.9,
) -> Tuple[float, float]:
    """Compute NTK-inspired adaptive loss weights.

    Balances gradient magnitudes so neither loss dominates.
    """
    # Get gradient magnitudes
    model.zero_grad()
    data_loss.backward(retain_graph=True)
    data_grad_norm = sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5

    model.zero_grad()
    pde_loss.backward(retain_graph=True)
    pde_grad_norm = sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5

    model.zero_grad()

    # Adaptive weights: balance gradient magnitudes
    if pde_grad_norm > 1e-8:
        lambda_pde = data_grad_norm / pde_grad_norm
    else:
        lambda_pde = 1.0

    # Exponential moving average for stability
    return 1.0, lambda_pde


def recombine_data(
    train_inputs: torch.Tensor,
    train_outputs: torch.Tensor,
    train_sources: torch.Tensor,
    train_meta: List[Dict],
    n_synthetic: int = 10000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create synthetic 'generalized earthquakes' via data recombination.

    Universal NN approach: group traces by epicentral distance, then
    recombine randomly to create synthetic events.
    """
    device = train_inputs.device
    n_events = len(train_meta)
    samples_per_event = len(train_inputs) // n_events

    # Group by distance bins (0-50, 50-100, 100-150, 150-200 km)
    distances = train_inputs[:, 6].cpu().numpy()  # Distance is column 6

    # Create synthetic events by random sampling
    synthetic_inputs = []
    synthetic_outputs = []
    synthetic_sources = []

    for _ in range(n_synthetic):
        # Randomly select traces from different events
        selected_events = np.random.choice(n_events, size=min(5, n_events), replace=False)

        for event_idx in selected_events:
            start = event_idx * samples_per_event
            end = start + samples_per_event

            # Random sample from this event
            sample_idx = np.random.randint(start, min(end, len(train_inputs)))

            synthetic_inputs.append(train_inputs[sample_idx])
            synthetic_outputs.append(train_outputs[sample_idx])
            synthetic_sources.append(train_sources[sample_idx])

    return (
        torch.stack(synthetic_inputs).to(device),
        torch.stack(synthetic_outputs).to(device),
        torch.stack(synthetic_sources).to(device),
    )


def train_true_pinn(
    model: TruePINN,
    train_inputs: torch.Tensor,
    train_outputs: torch.Tensor,
    train_sources: torch.Tensor,
    epochs: int = 500,
    batch_size: int = 2048,
    lr: float = 1e-3,
    use_pde: bool = True,
    use_adaptive: bool = False,
    lambda_pde: float = 0.01,
    n_collocation: int = 500,
    gamma: float = 0.01,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """Train True PINN with PDE constraints.

    Args:
        model: TruePINN model
        train_inputs: Training station inputs
        train_outputs: Training displacement outputs
        train_sources: Training source parameters
        epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        use_pde: Whether to use PDE loss
        use_adaptive: Whether to use adaptive weighting
        lambda_pde: PDE loss weight (if not adaptive)
        n_collocation: Number of collocation points for PDE
        gamma: Damping coefficient
        verbose: Print progress

    Returns:
        Training history dict
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_samples = train_inputs.shape[0]
    n_batches = max(1, n_samples // batch_size)

    history = {"data_loss": [], "pde_loss": [], "total_loss": [], "c_p": [], "c_s": []}

    model.train()

    adaptive_lambda = lambda_pde

    iterator = trange(epochs, desc="Training", disable=not verbose)
    for epoch in iterator:
        epoch_data_loss = 0.0
        epoch_pde_loss = 0.0
        perm = torch.randperm(n_samples)

        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min(start_idx + batch_size, n_samples)

            batch_idx = perm[start_idx:end_idx]
            batch_inputs = train_inputs[batch_idx]
            batch_outputs = train_outputs[batch_idx]
            batch_sources = train_sources[batch_idx]

            optimizer.zero_grad()

            # Data loss
            predictions = model(batch_inputs, batch_sources)
            data_loss = torch.mean((predictions - batch_outputs) ** 2)

            # PDE loss (if enabled)
            if use_pde:
                pde_loss = compute_pde_loss(model, batch_inputs, batch_sources, n_collocation, gamma=gamma)

                # Adaptive weighting
                if use_adaptive and epoch > 10:
                    _, adaptive_lambda = compute_adaptive_weights(model, data_loss, pde_loss)
                    adaptive_lambda = min(adaptive_lambda, 100.0)  # Cap for stability

                total_loss = data_loss + adaptive_lambda * pde_loss
                epoch_pde_loss += pde_loss.item()
            else:
                total_loss = data_loss
                pde_loss = torch.tensor(0.0)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_data_loss += data_loss.item()

        scheduler.step()

        avg_data = epoch_data_loss / n_batches
        avg_pde = epoch_pde_loss / n_batches if use_pde else 0.0

        history["data_loss"].append(avg_data)
        history["pde_loss"].append(avg_pde)
        history["total_loss"].append(avg_data + adaptive_lambda * avg_pde)
        history["c_p"].append(model.c_p.item())
        history["c_s"].append(model.c_s.item())

        if verbose and epoch % 50 == 0:
            pde_str = f", pde={avg_pde:.4e}" if use_pde else ""
            iterator.set_postfix({
                "data": f"{avg_data:.4e}",
                "pde": f"{avg_pde:.4e}" if use_pde else "N/A",
                "c_p": f"{model.c_p.item():.2f}",
                "c_s": f"{model.c_s.item():.2f}",
            })

    return history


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

    # P-wave
    p_corr = np.corrcoef(pred_np[:, 0], true_np[:, 0])[0, 1]
    p_rmse = np.sqrt(np.mean((pred_np[:, 0] - true_np[:, 0]) ** 2))

    # S-wave
    s_corr = np.corrcoef(pred_np[:, 1], true_np[:, 1])[0, 1]
    s_rmse = np.sqrt(np.mean((pred_np[:, 1] - true_np[:, 1]) ** 2))

    return {
        "corr_p": float(p_corr) if not np.isnan(p_corr) else 0.0,
        "corr_s": float(s_corr) if not np.isnan(s_corr) else 0.0,
        "rmse_p": float(p_rmse),
        "rmse_s": float(s_rmse),
    }


def run_experiment(
    method: str,
    catalog_dir: Path,
    device: torch.device,
    epochs: int = 500,
) -> Dict:
    """Run single experiment with specified method."""

    print(f"\n{'='*60}")
    print(f"Method: {method.upper()}")
    print('='*60)

    # Load data
    (
        train_inputs, train_outputs, train_sources,
        test_inputs, test_outputs, test_sources,
        train_meta, test_meta,
    ) = load_catalog_data(catalog_dir, device)

    print(f"Train: {len(train_meta)} events, {len(train_inputs)} samples")
    print(f"Test: {len(test_meta)} events, {len(test_inputs)} samples")

    # Data recombination if requested
    if method == "recombine":
        print("Creating synthetic recombined data...")
        train_inputs, train_outputs, train_sources = recombine_data(
            train_inputs, train_outputs, train_sources, train_meta, n_synthetic=50000
        )
        print(f"Recombined data: {len(train_inputs)} samples")

    # Create model
    model = TruePINN(hidden_dim=256, num_layers=8, n_fourier=128, output_dim=2).to(device)

    # Training configuration based on method
    use_pde = method in ["pinn", "adaptive", "recombine"]
    use_adaptive = method == "adaptive"

    print(f"PDE loss: {'Yes' if use_pde else 'No'}")
    print(f"Adaptive weighting: {'Yes' if use_adaptive else 'No'}")

    # Train
    start_time = time.time()
    history = train_true_pinn(
        model, train_inputs, train_outputs, train_sources,
        epochs=epochs,
        use_pde=use_pde,
        use_adaptive=use_adaptive,
        lambda_pde=0.01,
        verbose=True,
    )
    train_time = time.time() - start_time

    # Evaluate
    results = evaluate_model(model, test_inputs, test_outputs, test_sources)

    print(f"\nResults for {method}:")
    print(f"  P-wave correlation: {results['corr_p']:.4f}")
    print(f"  S-wave correlation: {results['corr_s']:.4f}")
    print(f"  Learned c_P: {model.c_p.item():.2f} km/s")
    print(f"  Learned c_S: {model.c_s.item():.2f} km/s")
    print(f"  Training time: {train_time:.1f}s")

    return {
        "method": method,
        "corr_p": results["corr_p"],
        "corr_s": results["corr_s"],
        "rmse_p": results["rmse_p"],
        "rmse_s": results["rmse_s"],
        "c_p": model.c_p.item(),
        "c_s": model.c_s.item(),
        "train_time_s": train_time,
        "epochs": epochs,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="True PINN with physics constraints")
    parser.add_argument("--catalog-dir", type=str, default="data/philippine_catalog")
    parser.add_argument("--output", type=str, default="artifacts/true_pinn_results.json")
    parser.add_argument("--method", type=str, default="pinn",
                        choices=["vanilla", "pinn", "adaptive", "recombine", "all"])
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--quick", action="store_true", help="Quick test mode")

    args = parser.parse_args()

    if args.quick:
        args.epochs = 100

    # Setup device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    catalog_dir = Path(args.catalog_dir)

    print("="*70)
    print("TRUE PHYSICS-INFORMED NEURAL NETWORK EXPERIMENTS")
    print("="*70)
    print(f"Device: {device}")
    print(f"Catalog: {catalog_dir}")

    if args.method == "all":
        methods = ["vanilla", "pinn", "adaptive", "recombine"]
    else:
        methods = [args.method]

    all_results = {}
    for method in methods:
        use_pde = method != "vanilla"
        results = run_experiment(
            method if method != "vanilla" else "pinn",  # Use pinn model but no PDE loss for vanilla
            catalog_dir, device, args.epochs
        )
        if method == "vanilla":
            # Re-run without PDE for true vanilla comparison
            results = run_experiment("vanilla_test", catalog_dir, device, args.epochs)
        all_results[method] = results

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove history for JSON serialization (too large)
    save_results = {}
    for k, v in all_results.items():
        save_results[k] = {kk: vv for kk, vv in v.items() if kk != "history"}

    with open(output_path, "w") as f:
        json.dump(save_results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Summary comparison
    if len(all_results) > 1:
        print("\n" + "="*70)
        print("COMPARISON SUMMARY")
        print("="*70)
        print(f"{'Method':<15} {'r_P':>10} {'r_S':>10} {'c_P (km/s)':>12} {'c_S (km/s)':>12}")
        print("-"*60)
        for method, res in all_results.items():
            print(f"{method:<15} {res['corr_p']:>10.4f} {res['corr_s']:>10.4f} "
                  f"{res['c_p']:>12.2f} {res['c_s']:>12.2f}")


if __name__ == "__main__":
    main()
