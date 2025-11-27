#!/usr/bin/env python
"""Download real seismograms from IRIS for all three Philippine earthquakes.

This script downloads actual recorded seismograms for:
1. 2012 Negros M6.7 earthquake
2. 2013 Bohol M7.2 earthquake
3. 2019 Mindanao M6.6 earthquake

All data from IRIS DMC with full provenance documentation.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

try:
    from obspy import UTCDateTime
    from obspy.clients.fdsn import Client
    from obspy.geodetics import gps2dist_azimuth
except ImportError:
    print("ERROR: ObsPy not installed. Install with: pip install obspy")
    exit(1)


# Event database - USGS confirmed parameters
EVENTS = {
    "negros_2012": {
        "name": "2012_Negros_M6.7",
        "origin_time": "2012-02-06T03:49:12.000",  # UTC
        "latitude": 10.0768,  # USGS
        "longitude": 123.4756,  # USGS
        "depth_km": 10.0,
        "magnitude": 6.7,
        "source": "USGS Event usp000hv20",
        "url": "https://earthquake.usgs.gov/earthquakes/eventpage/usp000hv20",
    },
    "bohol_2013": {
        "name": "2013_Bohol_M7.2",
        "origin_time": "2013-10-15T00:12:31.000",  # UTC
        "latitude": 9.8590,  # USGS
        "longitude": 124.0089,  # USGS
        "depth_km": 12.0,
        "magnitude": 7.2,
        "source": "USGS Event usb000jle8",
        "url": "https://earthquake.usgs.gov/earthquakes/eventpage/usb000jle8",
    },
    "mindanao_2019": {
        "name": "2019_Mindanao_M6.6_Tulunan_Cotabato",
        "origin_time": "2019-10-29T01:04:09.000",  # UTC
        "latitude": 6.51,
        "longitude": 125.03,
        "depth_km": 14.0,
        "magnitude": 6.6,
        "source": "USGS Event us70005n7a",
        "url": "https://earthquake.usgs.gov/earthquakes/eventpage/us70005n7a",
    },
}

# Regional stations with good coverage
STATION_NETWORKS = [
    ("IU", "TATO", "*", "BH*"),  # Taiwan
    ("HK", "HKPS", "*", "BH*"),  # Hong Kong
    ("II", "KAPI", "*", "BH*"),  # Indonesia (Sulawesi)
    ("IU", "PMG", "00", "BH*"),  # Papua New Guinea
    ("PS", "PSI", "*", "BH*"),  # Philippines/Sumatra
    ("II", "PALK", "00", "BH*"),  # Sri Lanka
    ("IU", "CASY", "00", "BH*"),  # Antarctica (far field)
]


def download_event_waveforms(
    event_id: str,
    output_dir: str | Path,
    time_before: float = 10.0,
    time_after: float = 60.0,
    freqmin: float = 0.05,
    freqmax: float = 2.0,
):
    """Download real seismograms for a specific event.

    Args:
        event_id: Event identifier from EVENTS dict
        output_dir: Directory to save processed waveforms
        time_before: Seconds before origin time
        time_after: Seconds after origin time
        freqmin: Minimum frequency for bandpass filter (Hz)
        freqmax: Maximum frequency for bandpass filter (Hz)
    """

    if event_id not in EVENTS:
        print(f"ERROR: Unknown event '{event_id}'")
        print(f"Available: {list(EVENTS.keys())}")
        return

    event = EVENTS[event_id]

    print("=" * 70)
    print(f"DOWNLOADING REAL SEISMOGRAMS: {event['name']}")
    print("=" * 70)
    print(f"Origin: {event['origin_time']} UTC")
    print(f"Location: {event['latitude']}°N, {event['longitude']}°E")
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
    print(f"Duration: {time_before + time_after:.1f} seconds")
    print(f"Bandpass filter: {freqmin}-{freqmax} Hz\n")

    # Download waveforms for each station
    all_traces = []
    station_metadata = []

    for network, station, location, channel in STATION_NETWORKS:
        print(f"Station: {network}.{station} ... ", end="", flush=True)

        try:
            # Download waveform data
            st = client.get_waveforms(
                network=network,
                station=station,
                location=location,
                channel=channel,
                starttime=starttime,
                endtime=endtime,
            )

            if len(st) == 0:
                print("⚠ No data")
                continue

            # Download station inventory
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

                # Get station coordinates
                sta = inv[0][0]
                sta_lat = sta.latitude
                sta_lon = sta.longitude
                sta_elev = sta.elevation

                # Calculate epicentral distance
                dist_m, az, baz = gps2dist_azimuth(
                    event["latitude"], event["longitude"], sta_lat, sta_lon
                )
                dist_km = dist_m / 1000.0

                print(f"✓ {len(st)} traces, {dist_km:.0f} km")

            except Exception as e:
                print(f"⚠ Inventory error: {e}")
                continue

            # Process each trace
            for tr in st:
                try:
                    # Remove instrument response
                    tr.remove_response(
                        inventory=inv,
                        output="DISP",
                        water_level=60,
                        pre_filt=(0.001, 0.005, 45, 50),
                    )

                    # Detrend and taper
                    tr.detrend("linear")
                    tr.detrend("demean")
                    tr.taper(max_percentage=0.05)

                    # Bandpass filter
                    tr.filter("bandpass", freqmin=freqmin, freqmax=freqmax, corners=4)

                    # Resample to 10 Hz
                    if tr.stats.sampling_rate != 10.0:
                        tr.resample(10.0)

                    all_traces.append(tr)

                except Exception as e:
                    print(f"    ✗ Process error: {e}")
                    continue

            # Store station metadata
            station_metadata.append(
                {
                    "network": network,
                    "station": station,
                    "location": location,
                    "latitude": sta_lat,
                    "longitude": sta_lon,
                    "elevation": sta_elev,
                    "distance_km": dist_km,
                    "azimuth_deg": az,
                    "back_azimuth_deg": baz,
                }
            )

        except Exception as e:
            print(f"✗ {e}")
            continue

    if len(all_traces) == 0:
        print("\n✗ ERROR: No waveforms downloaded")
        return

    print(f"\n{'=' * 70}")
    print(f"Downloaded {len(all_traces)} traces from {len(station_metadata)} stations")
    print("=" * 70)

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

        # Component ID
        component = 0 if tr.stats.channel[-1] == "Z" else (1 if tr.stats.channel[-1] == "N" else 2)

        for t, u in zip(times, tr.data):
            # Simplified coordinates (lat/lon to rough km)
            x_km = (sta_meta["longitude"] - event["longitude"]) * 111.0
            y_km = (sta_meta["latitude"] - event["latitude"]) * 111.0
            z_km = -sta_meta["elevation"] / 1000.0

            inputs_list.append([x_km, y_km, z_km, t, i, component, sta_meta["distance_km"]])

            # Output: all displacement (P/S separation requires polarization analysis)
            outputs_list.append([u, 0.0])

    inputs = torch.tensor(inputs_list, dtype=torch.float32)
    outputs = torch.tensor(outputs_list, dtype=torch.float32)

    print(f"  Input shape: {inputs.shape}")
    print(f"  Output shape: {outputs.shape}")
    print(f"  Displacement range: [{outputs[:, 0].min():.2e}, {outputs[:, 0].max():.2e}] m")

    # Create metadata
    metadata = {
        "event": event,
        "stations": station_metadata,
        "processing": {
            "time_before": time_before,
            "time_after": time_after,
            "bandpass": [freqmin, freqmax],
            "sampling_rate": 10.0,
            "instrument_response_removed": True,
            "units": "meters",
        },
        "downloaded_at": datetime.utcnow().isoformat() + "Z",
        "n_traces": len(all_traces),
        "n_samples": len(inputs),
    }

    # Save
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename from event name
    filename = f"wavefield_snapshots_{event['name']}_real.pt"
    output_path = output_dir / filename

    torch.save(
        {
            "inputs": inputs,
            "outputs": outputs,
            "metadata": metadata,
        },
        output_path,
    )

    print(f"\n✓ Saved: {output_path}")
    print(f"  File size: {output_path.stat().st_size / 1024:.1f} KB")
    print("\n" + "=" * 70)
    print("DOWNLOAD COMPLETE")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Download real seismograms for Philippine earthquakes"
    )
    parser.add_argument(
        "--event",
        type=str,
        choices=list(EVENTS.keys()) + ["all"],
        default="all",
        help="Event to download (or 'all' for all events)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="data/real_waveforms", help="Output directory"
    )
    parser.add_argument("--time-before", type=float, default=10.0)
    parser.add_argument("--time-after", type=float, default=60.0)
    parser.add_argument("--freqmin", type=float, default=0.05)
    parser.add_argument("--freqmax", type=float, default=2.0)

    args = parser.parse_args()

    events_to_download = list(EVENTS.keys()) if args.event == "all" else [args.event]

    print("\n" + "=" * 70)
    print("DOWNLOADING REAL SEISMOGRAMS FROM IRIS")
    print("=" * 70)
    print(f"Events: {', '.join(events_to_download)}")
    print(f"Output: {args.output_dir}")
    print("=" * 70 + "\n")

    for event_id in events_to_download:
        download_event_waveforms(
            event_id=event_id,
            output_dir=args.output_dir,
            time_before=args.time_before,
            time_after=args.time_after,
            freqmin=args.freqmin,
            freqmax=args.freqmax,
        )
        print("\n")


if __name__ == "__main__":
    main()
