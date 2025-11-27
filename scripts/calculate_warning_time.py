#!/usr/bin/env python
"""Calculate early warning lead time for Mindanao earthquake using MCDO PINN."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from pinn_warning.features import FourierFeatures, FourierFeaturesConfig
from pinn_warning.model_mcdo import PINNModel


def calculate_warning_lead_time(
    checkpoint_path: str, threshold: float = 0.3, target_distance: float = 90.0
):
    """Calculate warning lead time at a target distance.

    Args:
        checkpoint_path: Path to trained MCDO checkpoint
        threshold: Detection threshold for P-wave
        target_distance: Distance from epicenter (km) where we want warning

    Returns:
        Warning lead time in seconds
    """
    device = torch.device("cpu")

    # Load checkpoint
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    metadata = checkpoint.get("metadata", {})
    config = checkpoint.get("config", {})

    # Extract earthquake parameters
    eq_info = metadata.get("earthquake", {})
    epicenter_x = eq_info.get("epicenter_x", 126.74)
    epicenter_y = eq_info.get("epicenter_y", 6.89)
    magnitude = eq_info.get("magnitude", 6.6)
    depth = eq_info.get("depth", 14.0) / 1000.0  # Convert to km

    print(f"\n2019 Mindanao M{magnitude} Earthquake")
    print(f"Epicenter: ({epicenter_x:.2f}, {epicenter_y:.2f})")
    print(f"Depth: {depth:.1f} km")

    # Create model
    hidden_dim = config.get("hidden_dim", 256)
    depth_layers = config.get("depth", 8)
    dropout_rate = config.get("dropout_rate", 0.1)
    fourier_freqs = config.get("fourier_freqs", 128)
    fourier_sigma = config.get("fourier_sigma", 10.0)

    ff = None
    if fourier_freqs > 0:
        ff_cfg = FourierFeaturesConfig(
            enabled=True,
            num_frequencies=fourier_freqs,
            sigma=fourier_sigma,
        )
        ff = FourierFeatures(ff_cfg, input_dim=7)
        if "fourier_basis" in checkpoint:
            ff._basis = checkpoint["fourier_basis"].to(device)

    model = PINNModel(
        input_dim=7,
        hidden_dim=hidden_dim,
        depth=depth_layers,
        dropout_rate=dropout_rate,
        fourier_features=ff,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    print(f"\nModel: {hidden_dim}x{depth_layers} with dropout={dropout_rate}")
    print(f"Fourier features: {fourier_freqs} frequencies, σ={fourier_sigma}")

    # Calculate station position at target distance
    station_x = epicenter_x + target_distance  # km east
    station_y = epicenter_y

    # Wave velocities
    c_p = 6.0  # km/s
    c_s = 3.5  # km/s

    # Theoretical arrival times
    t_p_arrival = target_distance / c_p
    t_s_arrival = target_distance / c_s
    theoretical_lead = t_s_arrival - t_p_arrival

    print(f"\n{'='*70}")
    print(f"EARLY WARNING ANALYSIS AT {target_distance:.0f} KM FROM EPICENTER")
    print(f"{'='*70}")
    print(f"\nStation location: ({station_x:.2f}, {station_y:.2f})")
    print(f"Distance from epicenter: {target_distance:.1f} km")
    print("\nTheoretical wave arrivals:")
    print(f"  P-wave arrival: {t_p_arrival:.2f} seconds")
    print(f"  S-wave arrival: {t_s_arrival:.2f} seconds")
    print(f"  Maximum possible warning: {theoretical_lead:.2f} seconds")

    # Simulate detection: find when P-wave exceeds threshold
    time_steps = np.linspace(0, t_s_arrival * 1.2, 200)

    p_wave_amplitudes = []
    s_wave_amplitudes = []

    with torch.no_grad():
        for t in time_steps:
            # Create input
            inp = torch.tensor(
                [[station_x, station_y, t, epicenter_x, epicenter_y, magnitude, depth]],
                dtype=torch.float32,
                device=device,
            )

            # Predict
            output = model(inp)
            p_amp = output[0, 0].item()
            s_amp = output[0, 1].item()

            p_wave_amplitudes.append(p_amp)
            s_wave_amplitudes.append(s_amp)

    p_wave_amplitudes = np.array(p_wave_amplitudes)
    s_wave_amplitudes = np.array(s_wave_amplitudes)

    # Find P-wave detection time
    p_detections = np.where(np.abs(p_wave_amplitudes) >= threshold)[0]

    if len(p_detections) > 0:
        t_detect = time_steps[p_detections[0]]

        # Find S-wave significant arrival (when it exceeds threshold)
        s_significant = np.where(np.abs(s_wave_amplitudes) >= threshold * 1.5)[0]
        if len(s_significant) > 0:
            t_s_effective = time_steps[s_significant[0]]
        else:
            t_s_effective = t_s_arrival

        # Calculate practical warning lead time
        practical_lead = t_s_effective - t_detect

        # Calculate efficiency
        efficiency = (practical_lead / theoretical_lead) * 100 if theoretical_lead > 0 else 0

        print(f"\n{'='*70}")
        print(f"PINN EARLY WARNING PERFORMANCE (threshold={threshold})")
        print(f"{'='*70}")
        print(f"\nP-wave detection time: {t_detect:.2f} seconds")
        print(f"S-wave arrival time: {t_s_effective:.2f} seconds")
        print(f"\n>>> WARNING LEAD TIME: {practical_lead:.2f} seconds <<<")
        print(f"\nEfficiency: {efficiency:.1f}% of theoretical maximum")
        print(f"Detection delay: {t_detect - t_p_arrival:.2f} seconds after P-wave arrival")

        # Find peak amplitudes
        p_max_time = time_steps[np.argmax(np.abs(p_wave_amplitudes))]
        s_max_time = time_steps[np.argmax(np.abs(s_wave_amplitudes))]
        p_max = np.max(np.abs(p_wave_amplitudes))
        s_max = np.max(np.abs(s_wave_amplitudes))

        print("\nPredicted peak amplitudes:")
        print(f"  P-wave: {p_max:.4f} at t={p_max_time:.2f}s")
        print(f"  S-wave: {s_max:.4f} at t={s_max_time:.2f}s")

        print(f"\n{'='*70}")

        return practical_lead
    else:
        print(f"\n✗ WARNING: P-wave never exceeded threshold {threshold}")
        print(f"  Maximum P-wave amplitude: {np.max(np.abs(p_wave_amplitudes)):.4f}")
        print("  Try lowering threshold or checking model predictions")
        return 0.0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Calculate early warning lead time")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/pinn_mindanao_mcdo.pt",
        help="Path to trained checkpoint",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.3, help="Detection threshold for P-wave"
    )
    parser.add_argument("--distance", type=float, default=90.0, help="Distance from epicenter (km)")

    args = parser.parse_args()

    calculate_warning_lead_time(args.checkpoint, args.threshold, args.distance)
