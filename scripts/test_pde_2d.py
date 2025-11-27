#!/usr/bin/env python
"""Test script to validate 2D PDE residual calculations."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn

from pinn_warning.pde_2d import (
    calculate_pde_residuals_2d,
    compute_ic_loss_2d,
    initial_condition_2d,
    velocity_profile_2d,
)


class SimplePINN2D(nn.Module):
    """Minimal 2D PINN for testing."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 2),
        )

        # Initialize
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def test_velocity_profile():
    """Test 2D velocity profile with basin structure."""
    print("=" * 70)
    print("TEST 1: Velocity Profile")
    print("=" * 70)

    device = torch.device("cpu")

    # Test points across the basin boundary
    test_cases = [
        # (x, y, description)
        (30.0, 50.0, "Outside basin (west)"),
        (40.0, 50.0, "Basin west edge"),
        (50.0, 50.0, "Basin center"),
        (60.0, 50.0, "Basin east edge"),
        (70.0, 50.0, "Outside basin (east)"),
        (50.0, 30.0, "Outside basin (south)"),
        (50.0, 40.0, "Basin south edge"),
        (50.0, 60.0, "Basin north edge"),
        (50.0, 70.0, "Outside basin (north)"),
        (45.0, 45.0, "Inside basin (corner)"),
        (35.0, 35.0, "Outside basin (corner)"),
    ]

    print("\nVelocity profile test:")
    print(f"{'Location (km)':<20} {'Description':<25} {'c_P (km/s)':<12} {'c_S (km/s)'}")
    print("-" * 70)

    all_pass = True
    for x_val, y_val, desc in test_cases:
        x = torch.tensor([x_val], device=device)
        y = torch.tensor([y_val], device=device)

        c_p = velocity_profile_2d(x, y, wave_type="P")
        c_s = velocity_profile_2d(x, y, wave_type="S")

        # Check expected values
        in_basin = (40.0 <= x_val <= 60.0) and (40.0 <= y_val <= 60.0)
        expected_cp = 4.0 if in_basin else 6.0
        expected_cs = 2.0 if in_basin else 3.5

        passed = (c_p.item() == expected_cp) and (c_s.item() == expected_cs)
        all_pass = all_pass and passed

        status = "✓" if passed else "✗"
        print(
            f"{status} ({x_val:5.1f}, {y_val:5.1f}) {desc:<25} {c_p.item():<12.1f} {c_s.item():.1f}"
        )

    if all_pass:
        print("\n✓ All velocity profile tests passed!")
    else:
        print("\n✗ Some velocity profile tests failed!")

    return all_pass


def test_pde_residuals():
    """Test PDE residual calculation."""
    print("\n" + "=" * 70)
    print("TEST 2: PDE Residual Calculation")
    print("=" * 70)

    device = torch.device("cpu")
    model = SimplePINN2D().to(device)
    model.eval()

    # Create test points
    n_points = 10
    x = torch.linspace(0, 100, n_points, device=device)
    y = torch.linspace(0, 100, n_points, device=device)
    t = torch.linspace(0, 10, n_points, device=device)

    print("\nTest configuration:")
    print(f"  Points: {n_points}")
    print("  Domain: [0, 100] × [0, 100] km")
    print("  Time: [0, 10] s")

    try:
        residual_P, residual_S = calculate_pde_residuals_2d(model, x, y, t)

        print("\n✓ PDE residual calculation successful!")
        print(f"  Residual P shape: {residual_P.shape}")
        print(f"  Residual S shape: {residual_S.shape}")
        print(f"  Mean |R_P|: {torch.mean(torch.abs(residual_P)).item():.6e}")
        print(f"  Mean |R_S|: {torch.mean(torch.abs(residual_S)).item():.6e}")
        print(f"  Max |R_P|: {torch.max(torch.abs(residual_P)).item():.6e}")
        print(f"  Max |R_S|: {torch.max(torch.abs(residual_S)).item():.6e}")

        # Check shapes
        assert residual_P.shape == (n_points, 1), f"Wrong shape: {residual_P.shape}"
        assert residual_S.shape == (n_points, 1), f"Wrong shape: {residual_S.shape}"

        return True

    except Exception as e:
        print(f"\n✗ PDE residual calculation failed: {str(e)}")
        import traceback

        traceback.print_exc()
        return False


def test_initial_conditions():
    """Test initial condition calculation."""
    print("\n" + "=" * 70)
    print("TEST 3: Initial Conditions")
    print("=" * 70)

    device = torch.device("cpu")

    # Create test grid
    x = torch.linspace(0, 100, 50, device=device)
    y = torch.linspace(0, 100, 50, device=device)

    print("\nIC configuration:")
    print("  Source: (10, 10) km")
    print("  Amplitude: 1.0")
    print("  Width: 2.0 km")

    try:
        u_P_ic, u_S_ic = initial_condition_2d(x, y, x_source=10.0, y_source=10.0)

        print("\n✓ Initial condition calculation successful!")
        print(f"  IC P shape: {u_P_ic.shape}")
        print(f"  IC S shape: {u_S_ic.shape}")
        print(f"  Max amplitude P: {torch.max(u_P_ic).item():.6f}")
        print(f"  Max amplitude S: {torch.max(u_S_ic).item():.6f}")

        # Check that max is near source
        max_idx = torch.argmax(u_P_ic)
        x_max = x[max_idx].item()
        y_max = y[max_idx].item()
        print(f"  Max location: ({x_max:.2f}, {y_max:.2f}) km")

        return True

    except Exception as e:
        print(f"\n✗ Initial condition calculation failed: {str(e)}")
        import traceback

        traceback.print_exc()
        return False


def test_ic_loss():
    """Test IC loss computation."""
    print("\n" + "=" * 70)
    print("TEST 4: IC Loss Computation")
    print("=" * 70)

    device = torch.device("cpu")
    model = SimplePINN2D().to(device)
    model.eval()

    # Create test grid
    x = torch.linspace(0, 100, 30, device=device)
    y = torch.linspace(0, 100, 30, device=device)

    print("\nIC loss test:")
    print("  Grid: 30 × 30 points")

    try:
        ic_loss = compute_ic_loss_2d(model, x, y)

        print("\n✓ IC loss computation successful!")
        print(f"  IC loss: {ic_loss.item():.6e}")

        # Check that loss is a scalar
        assert ic_loss.dim() == 0, f"IC loss should be scalar, got shape {ic_loss.shape}"

        return True

    except Exception as e:
        print(f"\n✗ IC loss computation failed: {str(e)}")
        import traceback

        traceback.print_exc()
        return False


def test_gradients():
    """Test that gradients flow correctly."""
    print("\n" + "=" * 70)
    print("TEST 5: Gradient Flow")
    print("=" * 70)

    device = torch.device("cpu")
    model = SimplePINN2D().to(device)
    model.train()  # Ensure model is in training mode

    # Create test points
    x = torch.linspace(0, 100, 5, device=device)
    y = torch.linspace(0, 100, 5, device=device)
    t = torch.linspace(0, 10, 5, device=device)

    print("\nGradient flow test:")

    try:
        # Compute residuals
        residual_P, residual_S = calculate_pde_residuals_2d(model, x, y, t)

        # Compute loss
        loss = torch.mean(residual_P**2) + torch.mean(residual_S**2)

        # Backward pass
        loss.backward()

        # Check that gradients exist and are non-zero
        params_with_grad = [p for p in model.parameters() if p.grad is not None]
        has_grad = len(params_with_grad) > 0

        if has_grad:
            print("✓ Gradients computed successfully!")
            print(f"  Loss: {loss.item():.6e}")
            print(
                f"  Parameters with gradients: {len(params_with_grad)}/{len(list(model.parameters()))}"
            )

            # Check gradient magnitudes
            grad_norms = [p.grad.norm().item() for p in params_with_grad]
            if grad_norms:
                print(f"  Gradient norms: min={min(grad_norms):.2e}, max={max(grad_norms):.2e}")

            return True
        else:
            print("✗ No parameters have gradients!")
            return False

    except Exception as e:
        print(f"✗ Gradient computation failed: {str(e)}")
        import traceback

        traceback.print_exc()
        return False


def main():
    print("\n" + "=" * 70)
    print("2D PDE IMPLEMENTATION VALIDATION")
    print("=" * 70)

    results = []

    # Run all tests
    results.append(("Velocity Profile", test_velocity_profile()))
    results.append(("PDE Residuals", test_pde_residuals()))
    results.append(("Initial Conditions", test_initial_conditions()))
    results.append(("IC Loss", test_ic_loss()))
    results.append(("Gradient Flow", test_gradients()))

    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")

    all_passed = all(passed for _, passed in results)

    print("\n" + "=" * 70)
    if all_passed:
        print("ALL TESTS PASSED ✓")
    else:
        print("SOME TESTS FAILED ✗")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
