#!/usr/bin/env python
"""Save waveform predictions with uncertainty quantification."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch

from pinn_warning.features import FourierFeatures, FourierFeaturesConfig
from pinn_warning.model_mcdo import MCDOEnsemble, PINNModel


def save_waveform_predictions(
    checkpoint_path: str,
    output_dir: str = "data/waveforms",
    n_samples: int = 40,
    device_name: str | None = None,
):
    """Save waveform predictions with uncertainty bounds.

    Args:
        checkpoint_path: Path to trained MCDO checkpoint
        output_dir: Directory to save waveform data
        n_samples: Number of MC samples for uncertainty
        device_name: Device name
    """
    # Setup device
    if device_name:
        device = torch.device(device_name)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")
    print(f"Loading checkpoint: {checkpoint_path}")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    metadata = checkpoint.get("metadata", {})

    # Extract configuration
    hidden_dim = config.get("hidden_dim", 256)
    depth = config.get("depth", 8)
    dropout_rate = config.get("dropout_rate", 0.1)
    fourier_freqs = config.get("fourier_freqs", 128)
    fourier_sigma = config.get("fourier_sigma", 10.0)
    input_dim = 7  # For real earthquake data

    print("\nModel configuration:")
    print(f"  Hidden dim: {hidden_dim}")
    print(f"  Depth: {depth}")
    print(f"  Dropout rate: {dropout_rate}")
    print(f"  MC samples: {n_samples}")

    # Create Fourier features
    ff = None
    if fourier_freqs > 0:
        ff_cfg = FourierFeaturesConfig(
            enabled=True,
            num_frequencies=fourier_freqs,
            sigma=fourier_sigma,
        )
        ff = FourierFeatures(ff_cfg, input_dim=input_dim)
        if "fourier_basis" in checkpoint:
            ff._basis = checkpoint["fourier_basis"].to(device)

    # Create model
    model = PINNModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        depth=depth,
        dropout_rate=dropout_rate,
        fourier_features=ff,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)

    # Create MCDO ensemble
    ensemble = MCDOEnsemble(model, n_samples=n_samples)

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Generate test points for waveform prediction
    print("\nGenerating waveform predictions...")

    # Define test scenarios
    test_scenarios = [
        {
            "name": "near_field",
            "distance": 10.0,  # km from epicenter
            "time_range": (0, 60),  # seconds
            "n_points": 500,
        },
        {
            "name": "mid_field",
            "distance": 50.0,
            "time_range": (0, 60),
            "n_points": 500,
        },
        {
            "name": "far_field",
            "distance": 100.0,
            "time_range": (0, 60),
            "n_points": 500,
        },
    ]

    # Earthquake parameters from metadata
    epicenter_x = metadata.get("epicenter_x", 126.74)
    epicenter_y = metadata.get("epicenter_y", 6.89)
    magnitude = metadata.get("magnitude", 6.6)
    depth = metadata.get("depth", 14.0)

    all_waveforms = {}

    for scenario in test_scenarios:
        print(f"\nProcessing {scenario['name']} scenario...")

        # Create time grid
        t_start, t_end = scenario["time_range"]
        t = torch.linspace(t_start, t_end, scenario["n_points"], device=device)

        # Station position (distance from epicenter)
        distance = scenario["distance"]
        angle = np.pi / 4  # 45 degrees
        station_x = epicenter_x + distance * np.cos(angle)
        station_y = epicenter_y + distance * np.sin(angle)

        # Create input tensor [x, y, t, epicenter_x, epicenter_y, magnitude, depth]
        inputs = torch.zeros((scenario["n_points"], 7), device=device)
        inputs[:, 0] = station_x
        inputs[:, 1] = station_y
        inputs[:, 2] = t
        inputs[:, 3] = epicenter_x
        inputs[:, 4] = epicenter_y
        inputs[:, 5] = magnitude
        inputs[:, 6] = depth

        # Get predictions with uncertainty
        predictions = ensemble.predict_with_uncertainty(inputs)

        # Extract waveforms
        p_wave_mean = predictions["mean"][:, 0].cpu().numpy()
        s_wave_mean = predictions["mean"][:, 1].cpu().numpy()
        p_wave_std = predictions["std"][:, 0].cpu().numpy()
        s_wave_std = predictions["std"][:, 1].cpu().numpy()
        p_wave_lower = predictions["lower_95"][:, 0].cpu().numpy()
        p_wave_upper = predictions["upper_95"][:, 0].cpu().numpy()
        s_wave_lower = predictions["lower_95"][:, 1].cpu().numpy()
        s_wave_upper = predictions["upper_95"][:, 1].cpu().numpy()

        # Store waveform data
        waveform_data = {
            "time": t.cpu().numpy(),
            "distance_km": distance,
            "station_x": station_x,
            "station_y": station_y,
            "p_wave": {
                "mean": p_wave_mean,
                "std": p_wave_std,
                "lower_95": p_wave_lower,
                "upper_95": p_wave_upper,
            },
            "s_wave": {
                "mean": s_wave_mean,
                "std": s_wave_std,
                "lower_95": s_wave_lower,
                "upper_95": s_wave_upper,
            },
            "metadata": {
                "epicenter_x": epicenter_x,
                "epicenter_y": epicenter_y,
                "magnitude": magnitude,
                "depth": depth,
                "n_mc_samples": n_samples,
                "dropout_rate": dropout_rate,
            },
        }

        all_waveforms[scenario["name"]] = waveform_data

        # Save individual scenario
        scenario_file = output_path / f"waveforms_{scenario['name']}.npz"
        np.savez_compressed(
            scenario_file,
            **{k: v for k, v in waveform_data.items() if k != "metadata"},
            **{f"metadata_{k}": v for k, v in waveform_data["metadata"].items()},
        )
        print(f"  Saved: {scenario_file}")

        # Print statistics
        p_max = np.max(np.abs(p_wave_mean))
        s_max = np.max(np.abs(s_wave_mean))
        p_uncertainty = np.mean(p_wave_std)
        s_uncertainty = np.mean(s_wave_std)

        print(f"  P-wave max amplitude: {p_max:.6f}")
        print(f"  S-wave max amplitude: {s_max:.6f}")
        print(f"  P-wave mean uncertainty: {p_uncertainty:.6f}")
        print(f"  S-wave mean uncertainty: {s_uncertainty:.6f}")

    # Save combined data
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    combined_file = output_path / f"all_waveforms_{timestamp}.npz"
    np.savez_compressed(combined_file, **all_waveforms)
    print(f"\nCombined data saved: {combined_file}")

    # Create visualization
    print("\nCreating waveform visualization...")
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle(f"Waveform Predictions with Uncertainty (MC Dropout, N={n_samples})", fontsize=14)

    for idx, (scenario_name, data) in enumerate(all_waveforms.items()):
        row = idx
        t = data["time"]

        # P-wave plot
        ax_p = axes[row, 0]
        ax_p.plot(t, data["p_wave"]["mean"], "b-", label="Mean", linewidth=2)
        ax_p.fill_between(
            t,
            data["p_wave"]["lower_95"],
            data["p_wave"]["upper_95"],
            alpha=0.3,
            color="blue",
            label="95% CI",
        )
        ax_p.set_title(
            f"P-Wave - {scenario_name.replace('_', ' ').title()} ({data['distance_km']:.0f} km)"
        )
        ax_p.set_xlabel("Time (s)")
        ax_p.set_ylabel("Amplitude")
        ax_p.grid(True, alpha=0.3)
        ax_p.legend()

        # S-wave plot
        ax_s = axes[row, 1]
        ax_s.plot(t, data["s_wave"]["mean"], "r-", label="Mean", linewidth=2)
        ax_s.fill_between(
            t,
            data["s_wave"]["lower_95"],
            data["s_wave"]["upper_95"],
            alpha=0.3,
            color="red",
            label="95% CI",
        )
        ax_s.set_title(
            f"S-Wave - {scenario_name.replace('_', ' ').title()} ({data['distance_km']:.0f} km)"
        )
        ax_s.set_xlabel("Time (s)")
        ax_s.set_ylabel("Amplitude")
        ax_s.grid(True, alpha=0.3)
        ax_s.legend()

    plt.tight_layout()
    figure_file = output_path / f"waveforms_visualization_{timestamp}.png"
    plt.savefig(figure_file, dpi=150, bbox_inches="tight")
    print(f"Visualization saved: {figure_file}")
    plt.close()

    print("\n" + "=" * 70)
    print("WAVEFORM SAVING COMPLETE")
    print("=" * 70)
    print(f"Output directory: {output_path}")
    print(f"Files saved: {len(test_scenarios) + 2}")  # Individual + combined + figure

    return all_waveforms


def main():
    parser = argparse.ArgumentParser(description="Save waveform predictions with uncertainty")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/pinn_mindanao_mcdo.pt",
        help="Path to trained MCDO checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/waveforms",
        help="Directory to save waveform data",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=40,
        help="Number of MC samples for uncertainty",
    )
    parser.add_argument("--device", type=str, default=None, help="Device (cpu/cuda/mps)")

    args = parser.parse_args()

    save_waveform_predictions(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        n_samples=args.n_samples,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
