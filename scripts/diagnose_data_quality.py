#!/usr/bin/env python3
"""
Diagnostic script to understand the data quality issues.
Examines both original 3 earthquakes and downloaded Philippine catalog.
"""

from pathlib import Path

import numpy as np
import torch


def analyze_event(filepath, name):
    """Analyze a single event file."""
    data = torch.load(filepath, map_location="cpu", weights_only=False)

    inputs = data.get("inputs", data.get("wavefield", {}).get("inputs"))
    outputs = data.get("outputs", data.get("wavefield", {}).get("outputs"))

    if inputs is None or outputs is None:
        print(f"\n{name}: Could not load data")
        return

    print(f"\n{'='*60}")
    print(f"{name}")
    print(f"{'='*60}")
    print(f"Inputs shape: {inputs.shape}")
    print(f"Outputs shape: {outputs.shape}")

    # Analyze outputs (P-wave and S-wave)
    if outputs.shape[1] >= 2:
        p_wave = outputs[:, 0]
        s_wave = outputs[:, 1]

        print("\nP-wave (column 0):")
        print(f"  Range: [{p_wave.min():.6e}, {p_wave.max():.6e}]")
        print(f"  Mean: {p_wave.mean():.6e}")
        print(f"  Std: {p_wave.std():.6e}")
        print(f"  Non-zero fraction: {(p_wave.abs() > 1e-10).float().mean():.4f}")

        print("\nS-wave (column 1):")
        print(f"  Range: [{s_wave.min():.6e}, {s_wave.max():.6e}]")
        print(f"  Mean: {s_wave.mean():.6e}")
        print(f"  Std: {s_wave.std():.6e}")
        print(f"  Non-zero fraction: {(s_wave.abs() > 1e-10).float().mean():.4f}")
    else:
        out_col = outputs[:, 0]
        print("\nSingle output column:")
        print(f"  Range: [{out_col.min():.6e}, {out_col.max():.6e}]")
        print(f"  Std: {out_col.std():.6e}")

    # Analyze inputs
    print("\nInputs analysis:")
    for i in range(min(inputs.shape[1], 7)):
        col = inputs[:, i]
        print(f"  Column {i}: range [{col.min():.2f}, {col.max():.2f}], std={col.std():.4f}")

    return {
        "p_std": outputs[:, 0].std().item() if outputs.shape[1] >= 2 else None,
        "s_std": outputs[:, 1].std().item() if outputs.shape[1] >= 2 else None,
    }


def main():
    print("="*60)
    print("DATA QUALITY DIAGNOSTIC")
    print("="*60)

    # 1. Check original 3 earthquakes
    original_dir = Path("/Users/pekka/Documents/pinn/warning/data")
    original_files = [
        "negros_earthquake_wavefield.pt",
        "bohol_earthquake_wavefield.pt",
        "mindanao_earthquake_wavefield.pt"
    ]

    print("\n" + "="*60)
    print("ORIGINAL 3 EARTHQUAKES (manually prepared)")
    print("="*60)

    original_stats = []
    for f in original_files:
        filepath = original_dir / f
        if filepath.exists():
            stats = analyze_event(filepath, f)
            if stats:
                original_stats.append(stats)

    # 2. Check downloaded Philippine catalog
    catalog_dir = Path("/Users/pekka/Documents/pinn/warning/data/philippine_catalog")

    print("\n" + "="*60)
    print("DOWNLOADED PHILIPPINE CATALOG (first 5 events)")
    print("="*60)

    downloaded_stats = []
    if catalog_dir.exists():
        files = sorted(catalog_dir.glob("*.pt"))[:5]
        for f in files:
            stats = analyze_event(f, f.name)
            if stats:
                downloaded_stats.append(stats)

    # 3. Summary comparison
    print("\n" + "="*60)
    print("SUMMARY COMPARISON")
    print("="*60)

    if original_stats:
        avg_p = np.mean([s["p_std"] for s in original_stats if s["p_std"]])
        avg_s = np.mean([s["s_std"] for s in original_stats if s["s_std"]])
        print("\nOriginal data:")
        print(f"  Average P-wave std: {avg_p:.6e}")
        print(f"  Average S-wave std: {avg_s:.6e}")

    if downloaded_stats:
        avg_p = np.mean([s["p_std"] for s in downloaded_stats if s["p_std"]])
        avg_s = np.mean([s["s_std"] for s in downloaded_stats if s["s_std"]])
        print("\nDownloaded catalog:")
        print(f"  Average P-wave std: {avg_p:.6e}")
        print(f"  Average S-wave std: {avg_s:.6e}")

    print("\n" + "="*60)
    print("DIAGNOSIS")
    print("="*60)

    if downloaded_stats:
        s_stds = [s["s_std"] for s in downloaded_stats if s["s_std"]]
        if s_stds and np.mean(s_stds) < 1e-6:
            print("\n⚠️  S-WAVE DATA IS ESSENTIALLY CONSTANT!")
            print("   The downloaded data has no meaningful S-wave variation.")
            print("   This explains why the model cannot learn S-wave predictions.")
            print("\n   Possible causes:")
            print("   1. Download script retrieved wrong data columns")
            print("   2. Data format mismatch in the download")
            print("   3. The wavefield simulation only captured P-waves")


if __name__ == "__main__":
    main()
