#!/usr/bin/env python
"""Download real seismograms from IRIS for Philippine earthquake EEW study.

Downloads waveforms for three significant Philippine earthquakes used in the
cross-event generalization experiment:
  1. Negros 2012 M6.7 (training)
  2. Bohol 2013 M7.2 (training)
  3. Mindanao 2019 M6.6 (test - held out for generalization)

REPRODUCIBILITY DOCUMENTATION
==============================

Data Source:
  - Provider: IRIS DMC (Incorporated Research Institutions for Seismology)
  - Access: FDSN Web Services (https://service.iris.edu/fdsnws/)
  - Format: miniSEED (converted to ground displacement)
  - License: Data freely available for research use

Processing Steps:
  1. Download miniSEED data via ObsPy FDSN client
  2. Remove instrument response -> ground displacement (m)
  3. Bandpass filter: 0.05-2.0 Hz (earthquake band)
  4. Resample to uniform 10 Hz sampling rate
  5. Extract time windows relative to origin
  6. Convert to PyTorch tensors with metadata

Dependencies:
  - obspy >= 1.4.0
  - numpy >= 1.20.0
  - torch >= 2.0.0

Usage:
  python scripts/download_philippine_earthquakes.py --all
  python scripts/download_philippine_earthquakes.py --event mindanao
  python scripts/download_philippine_earthquakes.py --event negros --event bohol

Authors: PINN seismic inversion reproducibility
Date: 2025-11-25
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

try:
    from obspy import UTCDateTime
    from obspy.clients.fdsn import Client
    from obspy.geodetics import gps2dist_azimuth
    HAS_OBSPY = True
except ImportError:
    HAS_OBSPY = False
    print("WARNING: ObsPy not installed. Install with: pip install obspy")


# Philippine earthquake catalog for EEW study
# 4 events for train/test/validation split:
#   - Negros 2012 M6.7: Training
#   - Bohol 2013 M7.2: Training
#   - Mindanao 2019 M6.6: Test (cross-validation)
#   - Surigao 2017 M6.7: Validation (completely held-out)
PHILIPPINE_EARTHQUAKES = {
    "negros": {
        "name": "2012_Negros_M6.7",
        "display_name": "Negros 2012 M6.7",
        "origin_time": "2012-02-06T03:49:15.000",  # UTC
        "latitude": 9.89,
        "longitude": 123.09,
        "depth_km": 10.0,
        "magnitude": 6.7,
        "source": "USGS Event usp000jhrk",
        "url": "https://earthquake.usgs.gov/earthquakes/eventpage/usp000jhrk",
        "role": "train",
    },
    "bohol": {
        "name": "2013_Bohol_M7.2",
        "display_name": "Bohol 2013 M7.2",
        "origin_time": "2013-10-15T00:12:31.000",  # UTC
        "latitude": 9.86,
        "longitude": 124.04,
        "depth_km": 12.0,
        "magnitude": 7.2,
        "source": "USGS Event usb000kdb4",
        "url": "https://earthquake.usgs.gov/earthquakes/eventpage/usb000kdb4",
        "role": "train",
    },
    "surigao": {
        "name": "2017_Surigao_M6.7",
        "display_name": "Surigao 2017 M6.7",
        "origin_time": "2017-02-10T22:03:27.000",  # UTC
        "latitude": 9.77,
        "longitude": 125.62,
        "depth_km": 10.0,
        "magnitude": 6.7,
        "source": "USGS Event us10007rh8",
        "url": "https://earthquake.usgs.gov/earthquakes/eventpage/us10007rh8",
        "role": "validation",  # Completely held-out
    },
    "mindanao": {
        "name": "2019_Mindanao_M6.6",
        "display_name": "Mindanao 2019 M6.6",
        "origin_time": "2019-10-29T01:04:09.000",  # UTC
        "latitude": 6.51,
        "longitude": 125.03,
        "depth_km": 14.0,
        "magnitude": 6.6,
        "source": "USGS Event us70005n7a",
        "url": "https://earthquake.usgs.gov/earthquakes/eventpage/us70005n7a",
        "role": "test",
    },
}

# Regional stations with good coverage for Philippine events
REGIONAL_STATIONS = [
    # Network, Station, Location, Channel, Description
    ("IU", "TATO", "*", "BH*", "Taipei, Taiwan"),
    ("HK", "HKPS", "*", "BH*", "Hong Kong"),
    ("II", "KAPI", "*", "BH*", "Kappang, Indonesia"),
    ("IU", "PMG", "00", "BH*", "Port Moresby, PNG"),
    ("IU", "CTAO", "00", "BH*", "Charters Towers, Australia"),
    ("IU", "GUMO", "00", "BH*", "Guam"),
    ("II", "PALK", "*", "BH*", "Pallekele, Sri Lanka"),
    ("IU", "CHTO", "00", "BH*", "Chiang Mai, Thailand"),
]


def download_event_waveforms(
    event_key: str,
    output_dir: Path,
    time_before: float = 10.0,
    time_after: float = 60.0,
    freqmin: float = 0.05,
    freqmax: float = 2.0,
    min_stations: int = 3,
) -> Optional[Path]:
    """Download and process waveforms for a single earthquake event.

    Args:
        event_key: Key in PHILIPPINE_EARTHQUAKES dict
        output_dir: Directory to save processed waveforms
        time_before: Seconds before origin time
        time_after: Seconds after origin time
        freqmin: Minimum frequency for bandpass (Hz)
        freqmax: Maximum frequency for bandpass (Hz)
        min_stations: Minimum number of stations required

    Returns:
        Path to saved file, or None if download failed
    """
    if not HAS_OBSPY:
        print("ERROR: ObsPy required for downloading. Install with: pip install obspy")
        return None

    event = PHILIPPINE_EARTHQUAKES[event_key]

    print("=" * 70)
    print(f"DOWNLOADING: {event['display_name']}")
    print("=" * 70)
    print(f"Origin: {event['origin_time']} UTC")
    print(f"Location: {event['latitude']}N, {event['longitude']}E")
    print(f"Magnitude: M{event['magnitude']}, Depth: {event['depth_km']} km")
    print(f"Source: {event['source']}")
    print("=" * 70)

    # Initialize IRIS client
    client = Client("IRIS")

    # Parse origin time
    origin = UTCDateTime(event["origin_time"])
    starttime = origin - time_before
    endtime = origin + time_after

    print(f"\nTime window: {starttime} to {endtime}")
    print(f"Filter: {freqmin}-{freqmax} Hz")

    # Download waveforms
    all_traces = []
    station_metadata = []

    for network, station, location, channel, description in REGIONAL_STATIONS:
        print(f"\nTrying {network}.{station} ({description})...")

        try:
            # Download waveforms
            st = client.get_waveforms(
                network=network,
                station=station,
                location=location,
                channel=channel,
                starttime=starttime,
                endtime=endtime,
            )

            if len(st) == 0:
                print("  No data available")
                continue

            print(f"  Downloaded {len(st)} traces")

            # Get station inventory
            try:
                inv = client.get_stations(
                    network=network,
                    station=station,
                    location=location,
                    channel=channel,
                    starttime=starttime,
                    endtime=endtime,
                    level="response",
                )

                sta = inv[0][0]
                sta_lat = sta.latitude
                sta_lon = sta.longitude
                sta_elev = sta.elevation

                # Calculate epicentral distance
                dist_m, az, baz = gps2dist_azimuth(
                    event["latitude"], event["longitude"],
                    sta_lat, sta_lon
                )
                dist_km = dist_m / 1000.0

                print(f"  Distance: {dist_km:.1f} km, Azimuth: {az:.1f}")

            except Exception as e:
                print(f"  Could not get inventory: {e}")
                continue

            # Process traces
            for tr in st:
                try:
                    # Remove instrument response -> displacement
                    tr.remove_response(
                        inventory=inv,
                        output="DISP",
                        water_level=60,
                        pre_filt=(0.001, 0.005, 45, 50),
                    )

                    # Preprocessing
                    tr.detrend("linear")
                    tr.detrend("demean")
                    tr.taper(max_percentage=0.05)
                    tr.filter("bandpass", freqmin=freqmin, freqmax=freqmax, corners=4)

                    # Resample to 10 Hz
                    if tr.stats.sampling_rate != 10.0:
                        tr.resample(10.0)

                    all_traces.append(tr)
                    print(f"    {tr.id}: {tr.stats.npts} samples, max={np.abs(tr.data).max():.2e} m")

                except Exception as e:
                    print(f"    Failed to process {tr.id}: {e}")
                    continue

            # Store metadata
            station_metadata.append({
                "network": network,
                "station": station,
                "latitude": sta_lat,
                "longitude": sta_lon,
                "elevation": sta_elev,
                "distance_km": dist_km,
                "azimuth_deg": az,
            })

        except Exception as e:
            print(f"  Download failed: {e}")
            continue

    if len(station_metadata) < min_stations:
        print(f"\nERROR: Only {len(station_metadata)} stations, need at least {min_stations}")
        return None

    print(f"\nSuccessfully downloaded from {len(station_metadata)} stations")

    # Convert to PyTorch tensors
    print("\nConverting to PyTorch format...")

    inputs_list = []
    outputs_list = []

    for i, tr in enumerate(all_traces):
        # Find station metadata
        sta_meta = None
        for sm in station_metadata:
            if sm["network"] == tr.stats.network and sm["station"] == tr.stats.station:
                sta_meta = sm
                break

        if sta_meta is None:
            continue

        # Time array relative to origin
        t_start = tr.stats.starttime - origin
        dt = tr.stats.delta
        times = np.arange(len(tr.data)) * dt + t_start

        # Create samples
        for j, (t, u) in enumerate(zip(times, tr.data)):
            # Convert to local km coordinates
            x_km = (sta_meta["longitude"] - event["longitude"]) * 111.0 * np.cos(np.radians(event["latitude"]))
            y_km = (sta_meta["latitude"] - event["latitude"]) * 111.0
            z_km = -sta_meta["elevation"] / 1000.0

            # Component: 0=Z, 1=N, 2=E
            component = 0 if tr.stats.channel[-1] == "Z" else (1 if tr.stats.channel[-1] == "N" else 2)

            inputs_list.append([x_km, y_km, z_km, t, i, component, sta_meta["distance_km"]])
            outputs_list.append([u, 0.0])  # u_P, u_S (simplified)

    inputs = torch.tensor(inputs_list, dtype=torch.float32)
    outputs = torch.tensor(outputs_list, dtype=torch.float32)

    print(f"  Input shape: {inputs.shape}")
    print(f"  Output shape: {outputs.shape}")

    # Create metadata
    metadata = {
        "event": event,
        "stations": station_metadata,
        "processing": {
            "time_before": time_before,
            "time_after": time_after,
            "bandpass": [freqmin, freqmax],
            "sampling_rate": 10.0,
            "units": "meters",
        },
        "downloaded_at": datetime.utcnow().isoformat() + "Z",
        "n_traces": len(all_traces),
        "n_samples": len(inputs),
    }

    # Save
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"wavefield_snapshots_{event['name']}_real.pt"

    torch.save({
        "inputs": inputs,
        "outputs": outputs,
        "metadata": metadata,
    }, output_path)

    print(f"\nSaved to: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024:.1f} KB")

    return output_path


def download_all_events(output_dir: Path, **kwargs) -> Dict[str, Optional[Path]]:
    """Download waveforms for all Philippine earthquakes.

    Returns:
        Dictionary mapping event keys to output paths
    """
    results = {}

    for event_key in PHILIPPINE_EARTHQUAKES:
        print(f"\n{'#' * 70}")
        print(f"# EVENT {len(results) + 1}/3: {event_key.upper()}")
        print(f"{'#' * 70}\n")

        path = download_event_waveforms(event_key, output_dir, **kwargs)
        results[event_key] = path

    # Summary
    print("\n" + "=" * 70)
    print("DOWNLOAD SUMMARY")
    print("=" * 70)

    for event_key, path in results.items():
        status = "SUCCESS" if path else "FAILED"
        event = PHILIPPINE_EARTHQUAKES[event_key]
        print(f"  {event['display_name']}: {status}")
        if path:
            print(f"    -> {path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Download Philippine earthquake waveforms from IRIS"
    )
    parser.add_argument(
        "--event",
        type=str,
        action="append",
        choices=list(PHILIPPINE_EARTHQUAKES.keys()),
        help="Event(s) to download (can specify multiple)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all three events",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/real_waveforms",
        help="Output directory for waveforms",
    )
    parser.add_argument(
        "--time-before",
        type=float,
        default=10.0,
        help="Seconds before origin time",
    )
    parser.add_argument(
        "--time-after",
        type=float,
        default=60.0,
        help="Seconds after origin time",
    )
    parser.add_argument(
        "--freqmin",
        type=float,
        default=0.05,
        help="Minimum frequency (Hz)",
    )
    parser.add_argument(
        "--freqmax",
        type=float,
        default=2.0,
        help="Maximum frequency (Hz)",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    kwargs = {
        "time_before": args.time_before,
        "time_after": args.time_after,
        "freqmin": args.freqmin,
        "freqmax": args.freqmax,
    }

    if args.all:
        download_all_events(output_dir, **kwargs)
    elif args.event:
        for event_key in args.event:
            download_event_waveforms(event_key, output_dir, **kwargs)
    else:
        print("Specify --all or --event <name>")
        print(f"Available events: {list(PHILIPPINE_EARTHQUAKES.keys())}")


if __name__ == "__main__":
    main()
