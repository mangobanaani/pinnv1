#!/usr/bin/env python
"""Download earthquake catalog and waveforms for 50+ Philippine earthquakes.

This script queries the USGS earthquake catalog for significant Philippine
earthquakes and downloads waveforms from IRIS, providing diverse training data
for source-conditioned PINNs.

Requirements:
  - Magnitude >= 5.5 (good SNR at regional distances)
  - Philippine region (4-21°N, 118-130°E)
  - 2010-2024 (good station coverage era)
  - Diverse depths and locations

Usage:
  python scripts/download_philippine_catalog.py --list          # List available events
  python scripts/download_philippine_catalog.py --download 50   # Download 50 events
  python scripts/download_philippine_catalog.py --download-all  # Download all M5.5+

Authors: PINN seismic inversion study
Date: 2025-11-25
"""

from __future__ import annotations

import argparse
import json
import time as time_module
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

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


# Philippine region bounds
REGION = {
    "minlatitude": 4.0,
    "maxlatitude": 21.0,
    "minlongitude": 118.0,
    "maxlongitude": 130.0,
}

# Reference point for coordinate normalization
REF_LAT = 12.0  # Center of Philippines
REF_LON = 122.0

# Regional stations with good coverage
REGIONAL_STATIONS = [
    # Network, Station, Location, Channel pattern
    ("IU", "TATO", "*", "BH?"),    # Taipei, Taiwan
    ("II", "KAPI", "*", "BH?"),    # Kappang, Indonesia
    ("IU", "PMG", "00", "BH?"),    # Port Moresby, PNG
    ("IU", "CTAO", "00", "BH?"),   # Charters Towers, Australia
    ("IU", "GUMO", "00", "BH?"),   # Guam
    ("IU", "CHTO", "00", "BH?"),   # Chiang Mai, Thailand
    ("II", "PALK", "*", "BH?"),    # Pallekele, Sri Lanka
    ("IU", "HNR", "00", "BH?"),    # Honiara, Solomon Islands
    ("II", "COCO", "*", "BH?"),    # Cocos Islands
    ("IU", "MBWA", "00", "BH?"),   # Marble Bar, Australia
    ("II", "WRAB", "*", "BH?"),    # Warramunga, Australia
    ("IU", "NWAO", "00", "BH?"),   # Narrogin, Australia
]


def query_usgs_catalog(
    minmagnitude: float = 5.5,
    starttime: str = "2010-01-01",
    endtime: str = "2024-12-31",
    limit: int = 200,
) -> List[Dict]:
    """Query USGS earthquake catalog for Philippine events.

    Returns list of earthquake dictionaries sorted by magnitude (descending).
    """
    if not HAS_OBSPY:
        raise RuntimeError("ObsPy required for catalog query")

    print("Querying USGS catalog...")
    print(f"  Region: {REGION['minlatitude']}-{REGION['maxlatitude']}N, "
          f"{REGION['minlongitude']}-{REGION['maxlongitude']}E")
    print(f"  Magnitude: >= M{minmagnitude}")
    print(f"  Time: {starttime} to {endtime}")

    client = Client("USGS")

    catalog = client.get_events(
        starttime=UTCDateTime(starttime),
        endtime=UTCDateTime(endtime),
        minmagnitude=minmagnitude,
        minlatitude=REGION["minlatitude"],
        maxlatitude=REGION["maxlatitude"],
        minlongitude=REGION["minlongitude"],
        maxlongitude=REGION["maxlongitude"],
        orderby="magnitude",
        limit=limit,
    )

    events = []
    for event in catalog:
        origin = event.preferred_origin()
        magnitude = event.preferred_magnitude()

        if origin is None or magnitude is None:
            continue

        # Extract event ID from resource_id (handle USGS format)
        resource_id = str(event.resource_id)
        # USGS format: "query?eventid=us7000lff4&format=quakeml" or just "us7000lff4"
        if "eventid=" in resource_id:
            import re
            match = re.search(r'eventid=([^&]+)', resource_id)
            event_id = match.group(1) if match else resource_id.split("/")[-1]
        else:
            event_id = resource_id.split("/")[-1]

        events.append({
            "id": event_id,
            "origin_time": str(origin.time),
            "latitude": origin.latitude,
            "longitude": origin.longitude,
            "depth_km": origin.depth / 1000.0 if origin.depth else 10.0,
            "magnitude": magnitude.mag,
            "magnitude_type": magnitude.magnitude_type,
            "region": str(event.event_descriptions[0].text) if event.event_descriptions else "Philippines",
        })

    # Sort by magnitude descending
    events.sort(key=lambda x: x["magnitude"], reverse=True)

    print(f"\nFound {len(events)} events")

    return events


def download_event_waveforms(
    event: Dict,
    output_dir: Path,
    time_before: float = 10.0,
    time_after: float = 120.0,
    freqmin: float = 0.05,
    freqmax: float = 2.0,
    min_stations: int = 3,
) -> Optional[Path]:
    """Download and process waveforms for a single earthquake."""
    if not HAS_OBSPY:
        return None

    event_name = f"{event['origin_time'][:10].replace('-', '')}_{event['id']}_M{event['magnitude']:.1f}"

    print(f"\n{'=' * 70}")
    print(f"DOWNLOADING: M{event['magnitude']:.1f} {event['region'][:40]}")
    print(f"  Origin: {event['origin_time']}")
    print(f"  Location: {event['latitude']:.2f}N, {event['longitude']:.2f}E, {event['depth_km']:.1f} km")
    print("=" * 70)

    client = Client("IRIS")
    origin = UTCDateTime(event["origin_time"])
    starttime = origin - time_before
    endtime = origin + time_after

    all_traces = []
    station_metadata = []

    for network, station, location, channel in REGIONAL_STATIONS:
        try:
            st = client.get_waveforms(
                network=network,
                station=station,
                location=location,
                channel=channel,
                starttime=starttime,
                endtime=endtime,
            )

            if len(st) == 0:
                continue

            # Get station inventory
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

            dist_m, az, baz = gps2dist_azimuth(
                event["latitude"], event["longitude"],
                sta_lat, sta_lon
            )
            dist_km = dist_m / 1000.0

            # Process traces
            for tr in st:
                try:
                    tr.remove_response(
                        inventory=inv,
                        output="DISP",
                        water_level=60,
                        pre_filt=(0.001, 0.005, 45, 50),
                    )
                    tr.detrend("linear")
                    tr.detrend("demean")
                    tr.taper(max_percentage=0.05)
                    tr.filter("bandpass", freqmin=freqmin, freqmax=freqmax, corners=4)

                    if tr.stats.sampling_rate != 10.0:
                        tr.resample(10.0)

                    all_traces.append(tr)

                except Exception:
                    continue

            station_metadata.append({
                "network": network,
                "station": station,
                "latitude": sta_lat,
                "longitude": sta_lon,
                "elevation": sta_elev,
                "distance_km": dist_km,
                "azimuth_deg": az,
            })

            print(f"  {network}.{station}: {len(st)} traces, {dist_km:.0f} km")

        except Exception:
            continue

    if len(station_metadata) < min_stations:
        print(f"  SKIPPED: Only {len(station_metadata)} stations (need {min_stations})")
        return None

    # Convert to PyTorch format
    inputs_list = []
    outputs_list = []

    for i, tr in enumerate(all_traces):
        sta_meta = None
        for sm in station_metadata:
            if sm["network"] == tr.stats.network and sm["station"] == tr.stats.station:
                sta_meta = sm
                break

        if sta_meta is None:
            continue

        t_start = tr.stats.starttime - origin
        dt = tr.stats.delta
        times = np.arange(len(tr.data)) * dt + t_start

        for t, u in zip(times, tr.data):
            x_km = (sta_meta["longitude"] - event["longitude"]) * 111.0 * np.cos(np.radians(event["latitude"]))
            y_km = (sta_meta["latitude"] - event["latitude"]) * 111.0
            z_km = -sta_meta["elevation"] / 1000.0

            component = tr.stats.channel[-1]  # Z, N, or E
            component_idx = 0 if component == "Z" else (1 if component == "N" else 2)

            inputs_list.append([x_km, y_km, z_km, t, i, component_idx, sta_meta["distance_km"]])

            # P-wave: vertical (Z) component motion
            # S-wave: horizontal (N, E) component motion
            if component == "Z":
                outputs_list.append([u, 0.0])  # Z component → P-wave
            else:
                outputs_list.append([0.0, u])  # N/E components → S-wave

    if len(inputs_list) == 0:
        print("  SKIPPED: No valid samples")
        return None

    inputs = torch.tensor(inputs_list, dtype=torch.float32)
    outputs = torch.tensor(outputs_list, dtype=torch.float32)

    # Save
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"wavefield_{event_name}.pt"

    torch.save({
        "inputs": inputs,
        "outputs": outputs,
        "event": event,
        "stations": station_metadata,
        "n_samples": len(inputs),
    }, output_path)

    print(f"  SAVED: {output_path.name} ({len(inputs)} samples)")

    return output_path


def download_catalog_events(
    n_events: int = 50,
    output_dir: str = "data/philippine_catalog",
    skip_existing: bool = True,
) -> Dict:
    """Download waveforms for N events from catalog."""

    # Query catalog
    events = query_usgs_catalog(minmagnitude=5.5, limit=200)

    if len(events) < n_events:
        print(f"WARNING: Only {len(events)} events available, requested {n_events}")
        n_events = len(events)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save catalog
    catalog_path = output_path / "catalog.json"
    with open(catalog_path, "w") as f:
        json.dump(events, f, indent=2)
    print(f"\nSaved catalog to {catalog_path}")

    # Download events
    downloaded = []
    failed = []
    skipped = []

    for i, event in enumerate(events[:n_events]):
        print(f"\n{'#' * 70}")
        print(f"# EVENT {i+1}/{n_events}: M{event['magnitude']:.1f}")
        print(f"{'#' * 70}")

        # Check if already exists
        event_name = f"{event['origin_time'][:10].replace('-', '')}_{event['id']}_M{event['magnitude']:.1f}"
        existing = output_path / f"wavefield_{event_name}.pt"

        if skip_existing and existing.exists():
            print("  Already exists, skipping")
            skipped.append(event)
            continue

        # Rate limit
        time_module.sleep(1.0)

        try:
            path = download_event_waveforms(event, output_path)
            if path:
                downloaded.append(event)
            else:
                failed.append(event)
        except Exception as e:
            print(f"  ERROR: {e}")
            failed.append(event)

    # Summary
    print(f"\n{'=' * 70}")
    print("DOWNLOAD SUMMARY")
    print("=" * 70)
    print(f"  Downloaded: {len(downloaded)}")
    print(f"  Skipped (existing): {len(skipped)}")
    print(f"  Failed: {len(failed)}")

    # Create dataset index
    all_files = list(output_path.glob("wavefield_*.pt"))

    index = {
        "n_events": len(all_files),
        "files": [f.name for f in sorted(all_files)],
        "downloaded_at": datetime.utcnow().isoformat() + "Z",
    }

    index_path = output_path / "index.json"
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)

    print(f"\nTotal events in dataset: {len(all_files)}")
    print(f"Index saved to: {index_path}")

    return {
        "downloaded": downloaded,
        "failed": failed,
        "skipped": skipped,
        "total_files": len(all_files),
    }


def list_catalog():
    """List available events in the catalog."""
    events = query_usgs_catalog(minmagnitude=5.5, limit=200)

    print(f"\n{'=' * 70}")
    print("PHILIPPINE EARTHQUAKE CATALOG (M5.5+, 2010-2024)")
    print(f"{'=' * 70}")
    print(f"{'#':<4} {'Date':<12} {'Mag':<6} {'Depth':<8} {'Location':<40}")
    print("-" * 70)

    for i, event in enumerate(events):
        date = event["origin_time"][:10]
        mag = f"M{event['magnitude']:.1f}"
        depth = f"{event['depth_km']:.0f} km"
        region = event["region"][:38]
        print(f"{i+1:<4} {date:<12} {mag:<6} {depth:<8} {region:<40}")

    print(f"\nTotal: {len(events)} events")

    # Distribution stats
    mags = [e["magnitude"] for e in events]
    depths = [e["depth_km"] for e in events]
    lats = [e["latitude"] for e in events]
    lons = [e["longitude"] for e in events]

    print(f"\nMagnitude range: M{min(mags):.1f} - M{max(mags):.1f}")
    print(f"Depth range: {min(depths):.0f} - {max(depths):.0f} km")
    print(f"Latitude range: {min(lats):.1f} - {max(lats):.1f}°N")
    print(f"Longitude range: {min(lons):.1f} - {max(lons):.1f}°E")


def main():
    parser = argparse.ArgumentParser(
        description="Download Philippine earthquake catalog and waveforms"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available events in catalog",
    )
    parser.add_argument(
        "--download",
        type=int,
        metavar="N",
        help="Download N events from catalog",
    )
    parser.add_argument(
        "--download-all",
        action="store_true",
        help="Download all M5.5+ events",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/philippine_catalog",
        help="Output directory",
    )
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="Re-download existing files",
    )

    args = parser.parse_args()

    if args.list:
        list_catalog()
    elif args.download:
        download_catalog_events(
            n_events=args.download,
            output_dir=args.output_dir,
            skip_existing=not args.no_skip,
        )
    elif args.download_all:
        download_catalog_events(
            n_events=200,
            output_dir=args.output_dir,
            skip_existing=not args.no_skip,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
