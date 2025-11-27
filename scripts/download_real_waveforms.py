#!/usr/bin/env python
"""Download real seismograms from IRIS for 2019 Mindanao M6.6 earthquake.

REPRODUCIBILITY DOCUMENTATION
==============================

Event Details:
  - Date: October 29, 2019, 01:04:09 UTC
  - Location: Tulunan, Cotabato, Mindanao, Philippines
  - Coordinates: 6.51°N, 125.03°E
  - Magnitude: M6.6 (USGS), M6.5 (PHIVOLCS)
  - Depth: 14 km (USGS), 7 km (PHIVOLCS)
  - Source: USGS Event ID us70005n7a

Data Source:
  - Provider: IRIS DMC (Incorporated Research Institutions for Seismology)
  - Access: FDSN Web Services (https://service.iris.edu/fdsnws/)
  - Format: miniSEED (converted to SAC for processing)
  - License: Data freely available for research use

Station Selection Criteria:
  - Network: IU (Global Seismographic Network), II (IRIS/IDA), PS (Philippine Seismic Network)
  - Distance range: 500-3000 km (regional stations)
  - Channels: BH* (broadband, high gain, sampling 20-80 Hz)
  - Quality: Data availability for P-wave and S-wave arrivals

Stations Used:
  1. IU.TATO - Taipei, Taiwan (2057 km)
  2. HK.HKPS - Hong Kong (2085 km)
  3. II.KAPI - Sulawesi, Indonesia (1443 km)
  4. IU.PMG - Port Moresby, Papua New Guinea (3035 km)
  5. PS.PSI* - Philippine Seismic Network stations (if available)

Processing Steps:
  1. Download miniSEED data via ObsPy FDSN client
  2. Remove instrument response → ground displacement (m)
  3. Bandpass filter: 0.05-2.0 Hz (earthquake band)
  4. Resample to uniform 10 Hz sampling rate
  5. Extract time windows: -10s to +60s relative to origin
  6. Convert to PyTorch tensors with metadata

Output Format:
  - File: data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6_real.pt
  - Structure: {
      'inputs': torch.Tensor [N, 7],  # [x, y, z, t, station_id, component, epicentral_dist]
      'outputs': torch.Tensor [N, 2], # [u_P, u_S] displacement (m)
      'metadata': {
          'event': {...},
          'stations': [...],
          'processing': {...},
          'downloaded_at': ISO timestamp
      }
    }

Dependencies:
  - obspy >= 1.4.0
  - numpy >= 1.20.0
  - torch >= 2.0.0

References:
  - IRIS DMC: https://ds.iris.edu/ds/nodes/dmc/
  - ObsPy: https://docs.obspy.org/
  - Event info: https://earthquake.usgs.gov/earthquakes/eventpage/us70005n7a

Authors: Generated for PINN seismic inversion reproducibility
Date: 2025-11-24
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


# Event parameters (USGS source)
EVENT = {
    "name": "2019_Mindanao_M6.6_Tulunan_Cotabato",
    "origin_time": "2019-10-29T01:04:09.000",  # UTC
    "latitude": 6.51,  # degrees N
    "longitude": 125.03,  # degrees E
    "depth_km": 14.0,  # USGS depth
    "magnitude": 6.6,
    "source": "USGS Event us70005n7a",
    "url": "https://earthquake.usgs.gov/earthquakes/eventpage/us70005n7a",
}

# Station selection for good azimuthal coverage
STATIONS = [
    # Network, Station, Location, Channel, Distance (km), Azimuth
    ("IU", "TATO", "*", "BH*", 2057, "N"),  # Taiwan - North
    ("HK", "HKPS", "*", "BH*", 2085, "NW"),  # Hong Kong - Northwest
    ("II", "KAPI", "*", "BH*", 1443, "S"),  # Indonesia - South
    ("IU", "PMG", "00", "BH*", 3035, "SE"),  # Papua New Guinea - Southeast
    ("PS", "PSI", "*", "BH*", None, "Local"),  # Philippines - Local (if available)
]


def download_waveforms(
    output_path: str | Path,
    time_before: float = 10.0,
    time_after: float = 60.0,
    freqmin: float = 0.05,
    freqmax: float = 2.0,
):
    """Download and process real seismograms from IRIS.

    Args:
        output_path: Path to save processed waveforms
        time_before: Seconds before origin time to download
        time_after: Seconds after origin time to download
        freqmin: Minimum frequency for bandpass filter (Hz)
        freqmax: Maximum frequency for bandpass filter (Hz)
    """

    print("=" * 70)
    print("DOWNLOADING REAL SEISMOGRAMS FROM IRIS")
    print("=" * 70)
    print(f"Event: {EVENT['name']}")
    print(f"Origin: {EVENT['origin_time']} UTC")
    print(f"Location: {EVENT['latitude']}°N, {EVENT['longitude']}°E")
    print(f"Magnitude: M{EVENT['magnitude']}, Depth: {EVENT['depth_km']} km")
    print(f"Source: {EVENT['source']}")
    print("=" * 70)

    # Initialize IRIS client
    client = Client("IRIS")

    # Parse origin time
    origin = UTCDateTime(EVENT["origin_time"])
    starttime = origin - time_before
    endtime = origin + time_after

    print(f"\nTime window: {starttime} to {endtime}")
    print(f"Duration: {time_before + time_after:.1f} seconds")
    print(f"Bandpass filter: {freqmin}-{freqmax} Hz")

    # Download waveforms for each station
    all_traces = []
    station_metadata = []

    for network, station, location, channel, dist_km, azimuth in STATIONS:
        print(f"\n{'=' * 70}")
        print(f"Station: {network}.{station}")
        print(f"  Channels: {channel}")
        print(f"  Approx distance: {dist_km} km" if dist_km else "  Distance: Unknown (local)")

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
                print("  ⚠ No data available")
                continue

            print(f"  ✓ Downloaded {len(st)} traces")

            # Download station inventory for coordinates and response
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
                net = inv[0]
                sta = net[0]
                sta_lat = sta.latitude
                sta_lon = sta.longitude
                sta_elev = sta.elevation

                # Calculate true epicentral distance
                dist_m, az, baz = gps2dist_azimuth(
                    EVENT["latitude"], EVENT["longitude"], sta_lat, sta_lon
                )
                dist_km = dist_m / 1000.0

                print(f"  Coordinates: {sta_lat:.3f}°N, {sta_lon:.3f}°E")
                print(f"  Elevation: {sta_elev:.1f} m")
                print(f"  Epicentral distance: {dist_km:.1f} km")
                print(f"  Azimuth: {az:.1f}° (back-azimuth: {baz:.1f}°)")

            except Exception as e:
                print(f"  ⚠ Could not download inventory: {e}")
                sta_lat, sta_lon, sta_elev = None, None, None

            # Process each trace
            for tr in st:
                try:
                    # Remove instrument response → ground displacement (m)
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

                    print(
                        f"    ✓ {tr.id}: {tr.stats.npts} samples, "
                        f"{tr.stats.sampling_rate} Hz, "
                        f"max={np.abs(tr.data).max():.2e} m"
                    )

                except Exception as e:
                    print(f"    ✗ Failed to process {tr.id}: {e}")
                    continue

            # Store station metadata
            if sta_lat is not None:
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
            print(f"  ✗ Download failed: {e}")
            continue

    if len(all_traces) == 0:
        print("\n✗ ERROR: No waveforms successfully downloaded")
        return

    print(f"\n{'=' * 70}")
    print(f"Successfully downloaded {len(all_traces)} traces from {len(station_metadata)} stations")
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

        # Create input features for each sample
        # [x, y, z, t, station_id, component_id, epicentral_dist]
        for j, (t, u) in enumerate(zip(times, tr.data)):
            # Simplified: use station lat/lon as x,y
            # In real application, project to local coordinates
            x_km = (sta_meta["longitude"] - EVENT["longitude"]) * 111.0  # rough km
            y_km = (sta_meta["latitude"] - EVENT["latitude"]) * 111.0
            z_km = -sta_meta["elevation"] / 1000.0  # elevation to depth

            # Component: 0=Z, 1=N, 2=E
            component = (
                0 if tr.stats.channel[-1] == "Z" else (1 if tr.stats.channel[-1] == "N" else 2)
            )

            inputs_list.append(
                [x_km, y_km, z_km, t, i, component, sta_meta["distance_km"]]  # station ID
            )

            # Output: displacement (assume all is P-wave for now, S-wave = 0)
            # Real P/S separation would require polarization analysis
            outputs_list.append([u, 0.0])

    inputs = torch.tensor(inputs_list, dtype=torch.float32)
    outputs = torch.tensor(outputs_list, dtype=torch.float32)

    print(f"  Input shape: {inputs.shape}")
    print(f"  Output shape: {outputs.shape}")
    print(f"  Displacement range: [{outputs[:, 0].min():.2e}, {outputs[:, 0].max():.2e}] m")

    # Create metadata
    metadata = {
        "event": EVENT,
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
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "inputs": inputs,
            "outputs": outputs,
            "metadata": metadata,
        },
        output_path,
    )

    print(f"\n✓ Saved to: {output_path}")
    print(f"  File size: {output_path.stat().st_size / 1024:.1f} KB")
    print("\n" + "=" * 70)
    print("DOWNLOAD COMPLETE")
    print("=" * 70)
    print("\nData provenance fully documented in file metadata.")
    print("To reproduce: python scripts/download_real_waveforms.py")


def main():
    parser = argparse.ArgumentParser(
        description="Download real seismograms from IRIS for 2019 Mindanao M6.6"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6_real.pt",
        help="Output path for processed waveforms",
    )
    parser.add_argument("--time-before", type=float, default=10.0, help="Seconds before origin")
    parser.add_argument("--time-after", type=float, default=60.0, help="Seconds after origin")
    parser.add_argument("--freqmin", type=float, default=0.05, help="Min frequency (Hz)")
    parser.add_argument("--freqmax", type=float, default=2.0, help="Max frequency (Hz)")

    args = parser.parse_args()

    download_waveforms(
        output_path=args.output,
        time_before=args.time_before,
        time_after=args.time_after,
        freqmin=args.freqmin,
        freqmax=args.freqmax,
    )


if __name__ == "__main__":
    main()
