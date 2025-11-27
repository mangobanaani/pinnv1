"""Utilities for interfacing with real earthquake waveform datasets."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class WaveformSample:
    """Single-station waveform record extracted from the curated dataset."""

    station_id: str
    station_location: Optional[Tuple[float, float, float]]
    hypo_dist_km: Optional[float]
    horizontal_dist_km: Optional[float]
    p_waveform: torch.Tensor
    time_before: float
    duration: float
    p_features: Dict[str, float]
    s_targets: Dict[str, float]
    metadata: Dict[str, float]

    def time_axis(self) -> torch.Tensor:
        steps = self.p_waveform.numel()
        if steps <= 1:
            return torch.zeros(steps)
        return torch.linspace(0.0, self.duration, steps)

    def normalized_waveform(self) -> torch.Tensor:
        wave = self.p_waveform.float()
        denom = torch.max(wave.abs()).clamp_min(1e-6)
        return wave / denom

    def detection_time(self, threshold: float, relative: bool = True) -> Optional[float]:
        series = self.normalized_waveform() if relative else self.p_waveform.float()
        thr = threshold if relative else threshold
        idx = torch.where(series.abs() >= thr)[0]
        if len(idx) == 0:
            return None
        time_fetch = float(self.time_axis()[int(idx[0])].item())
        return time_fetch - self.time_before

    def lead_time(self, threshold: float, relative: bool = True) -> Optional[float]:
        detect = self.detection_time(threshold, relative)
        s_time = self.s_targets.get("s_time_seconds")
        if detect is None or s_time is None:
            return None
        return float(s_time) - detect


@dataclass
class WaveformDataset:
    path: Path
    event_info: Dict[str, float]
    metadata: Dict[str, float]
    samples: List[WaveformSample]
    time_before: float
    duration: float

    def summary(self) -> Dict[str, float]:
        return {
            "path": str(self.path),
            "event": self.event_info.get("name", ""),
            "magnitude": self.event_info.get("magnitude"),
            "n_samples": len(self.samples),
            "time_before": self.time_before,
            "duration": self.duration,
        }


def load_waveform_dataset(path: str | Path) -> WaveformDataset:
    file_path = Path(path)
    payload = torch.load(file_path, map_location="cpu", weights_only=False)
    meta = payload.get("metadata", {})
    fetch = meta.get("fetch_params", {})
    time_before = float(fetch.get("time_before", 0.0))
    time_after = float(fetch.get("time_after", fetch.get("duration", 0.0)))
    duration = time_before + time_after

    samples: List[WaveformSample] = []
    for sample in payload.get("samples", []):
        wave = torch.as_tensor(sample["p_features"]["p_waveform"], dtype=torch.float32)
        samples.append(
            WaveformSample(
                station_id=sample.get("station_id", ""),
                station_location=(
                    tuple(float(coord) for coord in sample.get("station_location"))
                    if sample.get("station_location")
                    else None
                ),
                hypo_dist_km=(
                    float(sample.get("hypo_dist_km"))
                    if sample.get("hypo_dist_km") is not None
                    else None
                ),
                horizontal_dist_km=(
                    float(sample.get("horizontal_dist_km"))
                    if sample.get("horizontal_dist_km") is not None
                    else None
                ),
                p_waveform=wave,
                time_before=time_before,
                duration=duration,
                p_features={
                    k: float(v)
                    for k, v in sample.get("p_features", {}).items()
                    if isinstance(v, Real)
                },
                s_targets={
                    k: float(v)
                    for k, v in sample.get("s_targets", {}).items()
                    if isinstance(v, Real)
                },
                metadata={
                    "event_magnitude": float(sample.get("event_magnitude", 0.0)),
                    "event_depth_km": float(sample.get("event_depth_km", 0.0)),
                },
            )
        )

    return WaveformDataset(
        path=file_path,
        event_info=payload.get("event_info", {}),
        metadata=meta,
        samples=samples,
        time_before=time_before,
        duration=duration,
    )


def batch_lead_times(
    dataset: WaveformDataset, threshold: float, relative: bool = True
) -> List[Dict[str, float]]:
    results = []
    for sample in dataset.samples:
        detection = sample.detection_time(threshold, relative)
        lead = sample.lead_time(threshold, relative)
        results.append(
            {
                "station_id": sample.station_id,
                "detection_time": detection,
                "p_reference": sample.p_features.get("p_time_seconds"),
                "s_time": sample.s_targets.get("s_time_seconds"),
                "lead_time": lead,
            }
        )
    return results


def list_waveform_files(root: str | Path) -> List[Path]:
    root_path = Path(root)
    if root_path.is_dir():
        return sorted(root_path.glob("*.pt"))
    if root_path.exists():
        return [root_path]
    return []


def load_waveform_collection(root: str | Path) -> List[WaveformDataset]:
    datasets: List[WaveformDataset] = []
    for path in list_waveform_files(root):
        datasets.append(load_waveform_dataset(path))
    return datasets
