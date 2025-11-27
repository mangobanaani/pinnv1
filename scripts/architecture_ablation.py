#!/usr/bin/env python
"""Architecture ablation study for PINN seismic inversion.

Tests different network depths and widths to justify architecture choices
and understand capacity requirements for seismic inverse problems.

Ablation dimensions:
1. Network depth: 4, 6, 8, 10 layers
2. Network width: 64, 128, 256, 512 hidden units
3. Fourier features: 32, 64, 128, 256 frequencies

Usage:
    python scripts/architecture_ablation.py --quick  # Fast mode (reduced epochs)
    python scripts/architecture_ablation.py          # Full ablation
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


class FourierFeatureEmbedding(nn.Module):
    """Fourier feature embedding for spectral bias mitigation."""

    def __init__(self, in_dim: int, n_freqs: int, scale: float = 1.0):
        super().__init__()
        self.n_freqs = n_freqs
        B = torch.randn(in_dim, n_freqs) * scale
        self.register_buffer("B", B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = 2 * np.pi * x @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class SimplePINN(nn.Module):
    """Simple PINN architecture for ablation study."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 6,
        n_fourier: int = 64,
        fourier_scale: float = 1.0,
    ):
        super().__init__()

        self.ffe = FourierFeatureEmbedding(3, n_fourier, fourier_scale)
        in_dim = 2 * n_fourier

        layers = []
        for i in range(num_layers):
            out_dim = hidden_dim if i < num_layers - 1 else 2
            layers.append(nn.Linear(in_dim, out_dim))
            if i < num_layers - 1:
                layers.append(nn.Tanh())
            in_dim = hidden_dim

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([x, y, t], dim=-1)
        embedded = self.ffe(inputs)
        return self.network(embedded)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def train_single_config(
    config: dict,
    n_epochs: int = 1000,
    device: str = "cpu",
) -> dict:
    """Train a single PINN configuration and return metrics."""

    hidden_dim = config["hidden_dim"]
    num_layers = config["num_layers"]
    n_fourier = config["n_fourier"]

    # Create model
    model = SimplePINN(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        n_fourier=n_fourier,
    ).to(device)

    n_params = model.count_parameters()

    # Simple synthetic training data (1D wave)
    n_data = 1000
    x = torch.rand(n_data, 1, device=device) * 100  # 0-100 km
    y = torch.zeros(n_data, 1, device=device)        # 1D (y=0)
    t = torch.rand(n_data, 1, device=device) * 20    # 0-20 s

    # Target: simple wave pattern
    c = 2.0  # km/s
    sigma = 5.0
    x0 = 50.0
    u_target = 0.5 * (
        torch.exp(-((x - x0 - c * t) ** 2) / (2 * sigma**2)) +
        torch.exp(-((x - x0 + c * t) ** 2) / (2 * sigma**2))
    )
    targets = torch.cat([u_target, u_target * 0.5], dim=-1)  # (u_P, u_S)

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    # Training loop
    start_time = time.time()
    loss_history = []

    for epoch in range(n_epochs):
        optimizer.zero_grad()

        # Data loss
        pred = model(x, y, t)
        loss_data = torch.mean((pred - targets) ** 2)

        # PDE loss (simplified)
        x_pde = torch.rand(500, 1, device=device, requires_grad=True) * 100
        y_pde = torch.zeros(500, 1, device=device)
        t_pde = torch.rand(500, 1, device=device, requires_grad=True) * 20

        u = model(x_pde, y_pde, t_pde)[:, 0:1]

        u_t = torch.autograd.grad(u, t_pde, torch.ones_like(u), create_graph=True)[0]
        u_tt = torch.autograd.grad(u_t, t_pde, torch.ones_like(u_t), create_graph=True)[0]
        u_x = torch.autograd.grad(u, x_pde, torch.ones_like(u), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x_pde, torch.ones_like(u_x), create_graph=True)[0]

        pde_residual = u_tt - c**2 * u_xx
        loss_pde = torch.mean(pde_residual**2)

        loss = loss_data + 0.01 * loss_pde

        loss.backward()
        optimizer.step()
        scheduler.step()

        loss_history.append(loss.item())

    train_time = time.time() - start_time

    # Final evaluation
    model.eval()
    with torch.no_grad():
        pred_final = model(x, y, t)
        final_loss = torch.mean((pred_final - targets) ** 2).item()

        # Correlation
        pred_np = pred_final[:, 0].cpu().numpy()
        target_np = targets[:, 0].cpu().numpy()
        correlation = np.corrcoef(pred_np, target_np)[0, 1]

    results = {
        "config": config,
        "n_parameters": n_params,
        "final_loss": float(final_loss),
        "correlation": float(correlation),
        "train_time_s": float(train_time),
        "loss_history": loss_history[::10],  # Every 10th epoch
    }

    return results


def run_ablation_study(
    output_dir: Path,
    quick: bool = False,
    device: str = "cpu",
) -> dict:
    """Run full architecture ablation study."""

    print("=" * 70)
    print("ARCHITECTURE ABLATION STUDY")
    print("=" * 70)

    # Define configurations
    if quick:
        depths = [4, 8]
        widths = [64, 256]
        fourier_freqs = [32, 128]
        n_epochs = 200
    else:
        depths = [4, 6, 8, 10]
        widths = [64, 128, 256, 512]
        fourier_freqs = [32, 64, 128, 256]
        n_epochs = 1000

    # Baseline configuration
    baseline = {"hidden_dim": 256, "num_layers": 8, "n_fourier": 128}

    all_results = {
        "baseline": baseline,
        "depth_ablation": [],
        "width_ablation": [],
        "fourier_ablation": [],
    }

    # 1. Depth ablation (vary layers, fix width=256, fourier=128)
    print("\n--- Depth Ablation ---")
    for depth in depths:
        config = {"hidden_dim": 256, "num_layers": depth, "n_fourier": 128}
        print(f"  Testing depth={depth}...", end=" ", flush=True)

        result = train_single_config(config, n_epochs=n_epochs, device=device)
        all_results["depth_ablation"].append(result)

        print(f"r={result['correlation']:.4f}, params={result['n_parameters']:,}")

    # 2. Width ablation (vary width, fix layers=8, fourier=128)
    print("\n--- Width Ablation ---")
    for width in widths:
        config = {"hidden_dim": width, "num_layers": 8, "n_fourier": 128}
        print(f"  Testing width={width}...", end=" ", flush=True)

        result = train_single_config(config, n_epochs=n_epochs, device=device)
        all_results["width_ablation"].append(result)

        print(f"r={result['correlation']:.4f}, params={result['n_parameters']:,}")

    # 3. Fourier frequency ablation (vary fourier, fix layers=8, width=256)
    print("\n--- Fourier Frequency Ablation ---")
    for n_fourier in fourier_freqs:
        config = {"hidden_dim": 256, "num_layers": 8, "n_fourier": n_fourier}
        print(f"  Testing n_fourier={n_fourier}...", end=" ", flush=True)

        result = train_single_config(config, n_epochs=n_epochs, device=device)
        all_results["fourier_ablation"].append(result)

        print(f"r={result['correlation']:.4f}, params={result['n_parameters']:,}")

    # Save results
    results_path = output_dir / "architecture_ablation_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n✓ Results saved to: {results_path}")

    return all_results


def create_ablation_figure(results: dict, output_dir: Path) -> Path:
    """Create ablation study visualization."""

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. Depth ablation
    depth_data = results["depth_ablation"]
    depths = [r["config"]["num_layers"] for r in depth_data]
    corrs = [r["correlation"] for r in depth_data]
    params = [r["n_parameters"] / 1000 for r in depth_data]  # Convert to K

    ax1 = axes[0, 0]
    ax1_twin = ax1.twinx()

    ax1.bar(depths, corrs, alpha=0.7, color="steelblue", label="Correlation")
    ax1_twin.plot(depths, params, "r-o", label="Parameters (K)")

    ax1.set_xlabel("Network Depth (layers)")
    ax1.set_ylabel("Correlation", color="steelblue")
    ax1_twin.set_ylabel("Parameters (K)", color="red")
    ax1.set_title("Depth Ablation")
    ax1.set_ylim([0, 1])

    # 2. Width ablation
    width_data = results["width_ablation"]
    widths = [r["config"]["hidden_dim"] for r in width_data]
    corrs = [r["correlation"] for r in width_data]
    params = [r["n_parameters"] / 1000 for r in width_data]

    ax2 = axes[0, 1]
    ax2_twin = ax2.twinx()

    ax2.bar(range(len(widths)), corrs, alpha=0.7, color="steelblue")
    ax2_twin.plot(range(len(widths)), params, "r-o")

    ax2.set_xlabel("Hidden Dimension")
    ax2.set_xticks(range(len(widths)))
    ax2.set_xticklabels(widths)
    ax2.set_ylabel("Correlation", color="steelblue")
    ax2_twin.set_ylabel("Parameters (K)", color="red")
    ax2.set_title("Width Ablation")
    ax2.set_ylim([0, 1])

    # 3. Fourier frequency ablation
    fourier_data = results["fourier_ablation"]
    fouriers = [r["config"]["n_fourier"] for r in fourier_data]
    corrs = [r["correlation"] for r in fourier_data]
    params = [r["n_parameters"] / 1000 for r in fourier_data]

    ax3 = axes[1, 0]
    ax3_twin = ax3.twinx()

    ax3.bar(range(len(fouriers)), corrs, alpha=0.7, color="steelblue")
    ax3_twin.plot(range(len(fouriers)), params, "r-o")

    ax3.set_xlabel("Fourier Frequencies")
    ax3.set_xticks(range(len(fouriers)))
    ax3.set_xticklabels(fouriers)
    ax3.set_ylabel("Correlation", color="steelblue")
    ax3_twin.set_ylabel("Parameters (K)", color="red")
    ax3.set_title("Fourier Frequency Ablation")
    ax3.set_ylim([0, 1])

    # 4. Summary table
    ax4 = axes[1, 1]
    ax4.axis("off")

    # Find best configs
    best_depth = max(depth_data, key=lambda x: x["correlation"])
    best_width = max(width_data, key=lambda x: x["correlation"])
    best_fourier = max(fourier_data, key=lambda x: x["correlation"])

    summary_text = f"""
    Architecture Ablation Summary
    ─────────────────────────────

    Best Depth:   {best_depth['config']['num_layers']} layers
                  (r = {best_depth['correlation']:.4f})

    Best Width:   {best_width['config']['hidden_dim']} units
                  (r = {best_width['correlation']:.4f})

    Best Fourier: {best_fourier['config']['n_fourier']} frequencies
                  (r = {best_fourier['correlation']:.4f})

    Baseline:     8 layers, 256 units, 128 frequencies
    """

    ax4.text(0.1, 0.5, summary_text, fontsize=11, fontfamily="monospace",
             verticalalignment="center", transform=ax4.transAxes)

    plt.tight_layout()

    fig_path = output_dir / "architecture_ablation.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"✓ Figure saved to: {fig_path}")

    return fig_path


def main():
    parser = argparse.ArgumentParser(
        description="Architecture ablation study for PINN"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode with reduced configurations",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts",
        help="Output directory",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="mps" if torch.backends.mps.is_available() else "cpu",
        help="Computation device",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {args.device}")
    print(f"Quick mode: {args.quick}")

    # Run ablation
    results = run_ablation_study(output_dir, quick=args.quick, device=args.device)

    # Create figure
    create_ablation_figure(results, output_dir)

    print("\n" + "=" * 70)
    print("ABLATION STUDY COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
