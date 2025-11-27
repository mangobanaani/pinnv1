#!/usr/bin/env python3
"""Inspect real earthquake waveforms and compute empirical lead times."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pinn_warning import (  # noqa: E402
    batch_lead_times,
    load_waveform_collection,
    load_waveform_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview real waveform dataset")
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/real_waveforms",
        help="Path to .pt waveform archive (file or directory)",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Trigger threshold value")
    parser.add_argument(
        "--mode",
        choices=["relative", "absolute"],
        default="relative",
        help="Interpret threshold on normalized waveforms or raw counts",
    )
    parser.add_argument("--output", type=str, default=None, help="Optional JSON path for summary")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target = Path(args.dataset)
    relative = args.mode == "relative"
    summaries = []
    datasets = (
        load_waveform_collection(target) if target.is_dir() else [load_waveform_dataset(target)]
    )
    for dataset in datasets:
        measurements = batch_lead_times(dataset, threshold=args.threshold, relative=relative)
        summaries.append(
            {
                "dataset": dataset.summary(),
                "threshold": args.threshold,
                "relative": relative,
                "measurements": measurements,
            }
        )
    payload = {"results": summaries}
    print(json.dumps(payload, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover
    main()
