#!/usr/bin/env python
"""Use trained PINN to predict S-wave arrival and generate early warning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from pinn_warning.features import FourierFeatures, FourierFeaturesConfig  # noqa: E402
from scripts.train_real_data import RealDataPINN  # noqa: E402


def load_trained_model(checkpoint_path: str, device: torch.device):
    """Load trained PINN from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Recreate model architecture
    ff_cfg = FourierFeaturesConfig(enabled=True, num_frequencies=128, sigma=1.0)
    ff = FourierFeatures(ff_cfg, input_dim=7)

    model = RealDataPINN(hidden_dim=256, depth=8, fourier_features=ff)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    return model, checkpoint


def predict_wavefield(
    model: RealDataPINN,
    epicenter: tuple[float, float],  # (lon, lat) in degrees * 1000
    magnitude: float,
    depth_km: float,
    observation_location: tuple[float, float],  # (lon, lat)
    observation_time: float,  # seconds after earthquake
    city_location: tuple[float, float],  # (lon, lat) where to predict
    prediction_times: np.ndarray,  # array of times to predict
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict P and S wave amplitudes at city location over time.

    Returns:
        p_amplitudes: Predicted P-wave amplitudes at prediction_times
        s_amplitudes: Predicted S-wave amplitudes at prediction_times
    """
    n_times = len(prediction_times)

    # Create input tensor [city_x, city_y, t, epi_x, epi_y, mag, depth]
    inputs = torch.zeros((n_times, 7), device=device)
    inputs[:, 0] = city_location[0]  # city longitude
    inputs[:, 1] = city_location[1]  # city latitude
    inputs[:, 2] = torch.from_numpy(prediction_times)  # times
    inputs[:, 3] = epicenter[0]  # epicenter lon
    inputs[:, 4] = epicenter[1]  # epicenter lat
    inputs[:, 5] = magnitude
    inputs[:, 6] = depth_km

    with torch.no_grad():
        predictions = model(inputs)  # [N, 2]: p_amp, s_amp

    p_amplitudes = predictions[:, 0].cpu().numpy()
    s_amplitudes = predictions[:, 1].cpu().numpy()

    return p_amplitudes, s_amplitudes


def compute_lead_time(
    s_amplitudes: np.ndarray,
    prediction_times: np.ndarray,
    threshold: float,
    observation_time: float,
) -> tuple[float | None, float | None]:
    """Compute S-wave warning lead time.

    Args:
        s_amplitudes: Predicted S-wave amplitudes
        prediction_times: Corresponding times
        threshold: Amplitude threshold for damaging S-waves
        observation_time: When P-wave was detected

    Returns:
        s_arrival_time: Predicted time when S-wave exceeds threshold (None if never)
        lead_time: Time between detection and S-arrival (None if S-wave doesn't arrive)
    """
    # Find first time S-wave exceeds threshold
    exceeds_threshold = np.abs(s_amplitudes) >= threshold

    if not np.any(exceeds_threshold):
        return None, None

    s_arrival_idx = np.where(exceeds_threshold)[0][0]
    s_arrival_time = prediction_times[s_arrival_idx]

    lead_time = s_arrival_time - observation_time

    return s_arrival_time, lead_time


def visualize_prediction(
    prediction_times: np.ndarray,
    p_amplitudes: np.ndarray,
    s_amplitudes: np.ndarray,
    observation_time: float,
    s_arrival_time: float | None,
    threshold: float,
    save_path: str | None = None,
):
    """Visualize wave propagation prediction and early warning."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # P-wave
    ax1.plot(prediction_times, p_amplitudes, "b-", linewidth=2, label="P-wave amplitude")
    ax1.axvline(
        observation_time, color="green", linestyle="--", linewidth=2, label="P-wave detected"
    )
    ax1.axhline(threshold, color="red", linestyle=":", alpha=0.5, label="Threshold")
    ax1.axhline(-threshold, color="red", linestyle=":", alpha=0.5)
    ax1.set_ylabel("P-wave Amplitude", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)
    ax1.set_title("PINN-based Earthquake Early Warning Prediction", fontsize=14, fontweight="bold")

    # S-wave
    ax2.plot(prediction_times, s_amplitudes, "r-", linewidth=2, label="S-wave amplitude")
    ax2.axvline(
        observation_time, color="green", linestyle="--", linewidth=2, label="Detection time"
    )
    ax2.axhline(
        threshold, color="red", linestyle=":", alpha=0.5, label=f"Damage threshold ({threshold})"
    )
    ax2.axhline(-threshold, color="red", linestyle=":", alpha=0.5)

    if s_arrival_time is not None:
        ax2.axvline(
            s_arrival_time, color="orange", linestyle="--", linewidth=2, label="Predicted S-arrival"
        )
        lead_time = s_arrival_time - observation_time
        ax2.fill_betweenx(
            [ax2.get_ylim()[0], ax2.get_ylim()[1]],
            observation_time,
            s_arrival_time,
            color="yellow",
            alpha=0.2,
            label=f"Warning window ({lead_time:.1f}s)",
        )

    ax2.set_xlabel("Time (seconds after earthquake)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("S-wave Amplitude", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Visualization saved to: {save_path}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Predict early warning using trained PINN")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/pinn_mindanao_real.pt",
        help="Path to trained model checkpoint",
    )
    parser.add_argument("--device", type=str, default=None, help="Device (cpu/cuda/mps)")
    parser.add_argument("--threshold", type=float, default=0.3, help="S-wave damage threshold")
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/early_warning_prediction.png",
        help="Save path for visualization",
    )

    args = parser.parse_args()

    # Setup device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"\nLoading trained PINN from: {args.checkpoint}")
    model, checkpoint = load_trained_model(args.checkpoint, device)

    metadata = checkpoint["metadata"]
    print(f"Model trained on: {metadata['earthquake']['name']}")
    print(f"Validation loss: {checkpoint.get('val_loss', 'N/A')}")
    print(f"Training epoch: {checkpoint.get('epoch', 'N/A')}")

    # Example scenario: Mindanao 2019 M6.6
    epicenter = (125120.0, 6450.0)  # (lon, lat) * 1000 from metadata
    magnitude = 6.6
    depth_km = 7.0

    # Station DAV at ~85 km distance detected P-wave
    observation_location = (125579.1, 7069.7)  # Station IU.DAV coordinates * 1000
    observation_time = 14.0  # P-wave detected at 14 seconds

    # Predict for Davao City (approximately)
    city_location = (125600.0, 7100.0)

    # Prediction time window
    prediction_times = np.linspace(0, 30, 300)

    print("\n=== EARLY WARNING SCENARIO ===")
    print(f"Earthquake: M{magnitude} at depth {depth_km} km")
    print(f"Epicenter: ({epicenter[0]/1000:.2f}°, {epicenter[1]/1000:.2f}°)")
    print(
        f"Observation station: ({observation_location[0]/1000:.2f}°, {observation_location[1]/1000:.2f}°)"
    )
    print(f"P-wave detected at: {observation_time:.1f} seconds")
    print(f"City location: ({city_location[0]/1000:.2f}°, {city_location[1]/1000:.2f}°)")
    print(f"Damage threshold: {args.threshold}")

    # Predict wavefield at city
    print("\nPredicting wave amplitudes at city location...")
    p_amplitudes, s_amplitudes = predict_wavefield(
        model,
        epicenter,
        magnitude,
        depth_km,
        observation_location,
        observation_time,
        city_location,
        prediction_times,
        device,
    )

    # Compute lead time
    s_arrival_time, lead_time = compute_lead_time(
        s_amplitudes, prediction_times, args.threshold, observation_time
    )

    print("\n=== PREDICTION RESULTS ===")
    print(f"Maximum P-wave amplitude: {np.max(np.abs(p_amplitudes)):.4f}")
    print(f"Maximum S-wave amplitude: {np.max(np.abs(s_amplitudes)):.4f}")

    if s_arrival_time is not None:
        print(f"\nS-wave arrival prediction: {s_arrival_time:.1f} seconds")
        print(f"WARNING LEAD TIME: {lead_time:.1f} seconds")
        print(f"\nEarly warning system can alert {lead_time:.1f}s before damaging S-waves arrive!")
    else:
        print(f"\nS-wave amplitude never exceeds threshold ({args.threshold})")
        print("No warning needed - earthquake not damaging at this location")

    # Visualize
    visualize_prediction(
        prediction_times,
        p_amplitudes,
        s_amplitudes,
        observation_time,
        s_arrival_time,
        args.threshold,
        save_path=args.output,
    )


if __name__ == "__main__":
    main()
