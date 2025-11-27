#!/usr/bin/env python
"""Test script to verify energy conservation implementation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from pinn_warning.energy_utils import calculate_energy_timeseries


class SimpleWaveModel(nn.Module):
    """Simple test model that generates wave-like outputs."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


def test_energy_conservation():
    """Test the energy conservation calculation."""
    print("=" * 70)
    print("TESTING ENERGY CONSERVATION IMPLEMENTATION")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # Create a simple test model
    model = SimpleWaveModel().to(device)

    # Initialize with specific weights for predictable output
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # Create test grids
    x_grid = torch.linspace(0, 10, 50, device=device)
    t_grid = torch.linspace(0, 5, 20, device=device)

    print(f"Spatial grid: {len(x_grid)} points from {x_grid[0]:.1f} to {x_grid[-1]:.1f}")
    print(f"Temporal grid: {len(t_grid)} points from {t_grid[0]:.1f} to {t_grid[-1]:.1f}")

    # Test 1: Constant velocities
    print("\n" + "-" * 50)
    print("Test 1: Constant velocities")
    print("-" * 50)

    def cP_const(x):
        return torch.full_like(x, 6.0)

    def cS_const(x):
        return torch.full_like(x, 3.5)

    try:
        E_const = calculate_energy_timeseries(
            model=model,
            x_grid=x_grid,
            t_grid=t_grid,
            cP_func=cP_const,
            cS_func=cS_const,
            device=device,
            rho=1.0,
        )
        print("✓ Energy calculation successful")
        print(f"  Shape: {E_const.shape}")
        print(f"  Initial energy: {E_const[0].item():.6e}")
        print(f"  Final energy: {E_const[-1].item():.6e}")
        print(f"  Mean energy: {E_const.mean().item():.6e}")

    except Exception as e:
        print(f"✗ Failed: {str(e)}")

    # Test 2: Spatially-varying velocities
    print("\n" + "-" * 50)
    print("Test 2: Spatially-varying velocities")
    print("-" * 50)

    def cP_varying(x):
        x_norm = (x - x.min()) / (x.max() - x.min() + 1e-8)
        return 5.0 + 2.0 * torch.sin(2 * np.pi * x_norm)

    def cS_varying(x):
        x_norm = (x - x.min()) / (x.max() - x.min() + 1e-8)
        return 3.0 + 1.0 * torch.cos(2 * np.pi * x_norm)

    try:
        E_varying = calculate_energy_timeseries(
            model=model,
            x_grid=x_grid,
            t_grid=t_grid,
            cP_func=cP_varying,
            cS_func=cS_varying,
            device=device,
            rho=1.0,
        )
        print("✓ Energy calculation successful")
        print(f"  Shape: {E_varying.shape}")
        print(f"  Initial energy: {E_varying[0].item():.6e}")
        print(f"  Final energy: {E_varying[-1].item():.6e}")
        print(f"  Mean energy: {E_varying.mean().item():.6e}")

        # Check energy ratio
        energy_ratio = E_varying[-1] / E_varying[0]
        print(f"  Energy ratio (final/initial): {energy_ratio.item():.4f}")

    except Exception as e:
        print(f"✗ Failed: {str(e)}")

    # Test 3: Discontinuous velocities (layered medium)
    print("\n" + "-" * 50)
    print("Test 3: Layered medium (discontinuous velocities)")
    print("-" * 50)

    def cP_layered(x):
        mask = x < 5.0  # Discontinuity at x=5
        result = torch.where(
            mask, torch.tensor(5.0, device=device), torch.tensor(7.0, device=device)
        )
        return result.reshape_as(x)

    def cS_layered(x):
        mask = x < 5.0
        result = torch.where(
            mask, torch.tensor(3.0, device=device), torch.tensor(4.0, device=device)
        )
        return result.reshape_as(x)

    try:
        E_layered = calculate_energy_timeseries(
            model=model,
            x_grid=x_grid,
            t_grid=t_grid,
            cP_func=cP_layered,
            cS_func=cS_layered,
            device=device,
            rho=1.0,
        )
        print("✓ Energy calculation successful")
        print(f"  Shape: {E_layered.shape}")
        print(f"  Initial energy: {E_layered[0].item():.6e}")
        print(f"  Final energy: {E_layered[-1].item():.6e}")
        print(f"  Mean energy: {E_layered.mean().item():.6e}")

    except Exception as e:
        print(f"✗ Failed: {str(e)}")

    # Test 4: Edge cases
    print("\n" + "-" * 50)
    print("Test 4: Edge cases")
    print("-" * 50)

    # Small grids
    x_small = torch.linspace(0, 1, 5, device=device)
    t_small = torch.linspace(0, 1, 3, device=device)

    try:
        E_small = calculate_energy_timeseries(
            model=model,
            x_grid=x_small,
            t_grid=t_small,
            cP_func=cP_const,
            cS_func=cS_const,
            device=device,
        )
        print(f"✓ Small grid test passed (shape: {E_small.shape})")
    except Exception as e:
        print(f"✗ Small grid test failed: {str(e)}")

    # Very high velocities
    def cP_high(x):
        return torch.full_like(x, 100.0)

    def cS_high(x):
        return torch.full_like(x, 50.0)

    try:
        E_high = calculate_energy_timeseries(
            model=model,
            x_grid=x_grid[:10],  # Use fewer points for speed
            t_grid=t_grid[:5],
            cP_func=cP_high,
            cS_func=cS_high,
            device=device,
        )
        print("✓ High velocity test passed")
    except Exception as e:
        print(f"✗ High velocity test failed: {str(e)}")

    print("\n" + "=" * 70)
    print("TESTING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    test_energy_conservation()
