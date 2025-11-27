# Real Earthquake Waveforms

**IMPORTANT**: These are ACTUAL SEISMOGRAMS recorded by real seismometers, downloaded from IRIS DMC (Incorporated Research Institutions for Seismology Data Management Center).

## Files

### Real Recorded Seismograms (Downloaded from IRIS)

**[REAL] REAL DATA - Actual seismometer recordings:**

1. **`wavefield_snapshots_2012_Negros_M6.7_real.pt`** (668.8 KB)
   - Event: 2012-02-06 03:49:12 UTC
   - Location: 10.08°N, 123.48°E (Negros, Philippines)
   - Magnitude: M6.7, Depth: 10 km
   - Stations: 7 real seismometers (27 traces)
   - Coverage: 1,662 - 8,535 km from epicenter
   - Data: 18,900 observations (70 seconds × 10 Hz)

2. **`wavefield_snapshots_2013_Bohol_M7.2_real.pt`** (644.0 KB)
   - Event: 2013-10-15 00:12:31 UTC
   - Location: 9.86°N, 124.01°E (Bohol, Philippines)
   - Magnitude: M7.2, Depth: 12 km
   - Stations: 6 real seismometers (26 traces)
   - Coverage: 1,694 - 8,516 km from epicenter
   - Data: 18,200 observations (70 seconds × 10 Hz)

3. **`wavefield_snapshots_2019_Mindanao_M6.6_Tulunan_Cotabato_real.pt`** (743.0 KB)
   - Event: 2019-10-29 01:04:09 UTC
   - Location: 6.51°N, 125.03°E (Tulunan, Cotabato, Mindanao)
   - Magnitude: M6.6, Depth: 14 km
   - Stations: 7 real seismometers (30 traces)
   - Coverage: 1,403 - 8,159 km from epicenter
   - Data: 21,000 observations (70 seconds × 10 Hz)

### Legacy Synthetic Files (NOT REAL)

**[SYNTHETIC] SYNTHETIC FDM SIMULATIONS - Computer generated, NOT real seismograms:**

- `wavefield_snapshots_2012_Negros_M6.7.pt` - FDM synthetic
- `wavefield_snapshots_2013_Bohol_M7.2.pt` - FDM synthetic
- `wavefield_snapshots_2019_Mindanao_M6.6.pt` - FDM synthetic
- `mindanao_2019_processed.pt` - Processed FDM synthetic
- `mindanao_2019_summary.json` - Summary of FDM synthetic

**These legacy files are synthetic forward models, NOT recorded from real seismometers.**

## Data Source

**Provider**: IRIS DMC (Data Management Center)
- Website: https://service.iris.edu/fdsnws/
- License: Freely available for research use
- Citation: IRIS DMC (2024). IRIS DMC Data Services. doi:10.7914/SN/IRIS

**Seismometer Networks**:
- IU: Global Seismographic Network
- HK: Hong Kong Seismograph Network
- II: IRIS/IDA Network
- PS: Philippine Seismic Network
- PALK: Sri Lanka network
- CASY: Antarctic stations

## Processing

All real seismograms were processed identically:

1. **Instrument response removed** → Ground displacement (meters)
2. **Bandpass filter**: 0.05-2.0 Hz (earthquake frequency band)
3. **Resampled**: 10 Hz uniform sampling rate
4. **Time window**: -10s to +60s relative to earthquake origin time
5. **Detrended**: Linear detrend + demean
6. **Tapered**: 5% cosine taper

## Data Format

Each `.pt` file contains:

```python
{
    'inputs': torch.Tensor [N, 7],
    # [x_km, y_km, z_km, t_sec, station_id, component_id, epicentral_dist_km]

    'outputs': torch.Tensor [N, 2],
    # [displacement_m, 0.0]  (P/S separation requires additional analysis)

    'metadata': {
        'event': {...},           # USGS event parameters
        'stations': [...],        # Station coordinates and distances
        'processing': {...},      # Processing parameters
        'downloaded_at': str,     # ISO timestamp
        'n_traces': int,
        'n_samples': int,
    }
}
```

## Reproduction

To reproduce the download:

```bash
# Install ObsPy
pip install obspy

# Download all three events
python scripts/download_all_real_waveforms.py --event all

# Or download individual events
python scripts/download_all_real_waveforms.py --event negros_2012
python scripts/download_all_real_waveforms.py --event bohol_2013
python scripts/download_all_real_waveforms.py --event mindanao_2019
```

## Station Coverage

**Negros 2012** (7 stations):
- IU.TATO (Taiwan, 1,662 km)
- HK.HKPS (Hong Kong, 1,678 km)
- II.KAPI (Indonesia, 1,719 km)
- IU.PMG (Papua New Guinea, 3,395 km)
- PS.PSI (Sumatra, 2,834 km)
- II.PALK (Sri Lanka, 4,714 km)
- IU.CASY (Antarctica, 8,535 km)

**Bohol 2013** (6 stations):
- IU.TATO (Taiwan, 1,694 km)
- HK.HKPS (Hong Kong, 1,731 km)
- II.KAPI (Indonesia, 1,711 km)
- IU.PMG (Papua New Guinea, 3,334 km)
- PS.PSI (Sumatra, 2,885 km)
- IU.CASY (Antarctica, 8,516 km)

**Mindanao 2019** (7 stations):
- IU.TATO (Taiwan, 2,078 km)
- HK.HKPS (Hong Kong, 2,101 km)
- II.KAPI (Indonesia, 1,403 km)
- IU.PMG (Papua New Guinea, 3,020 km)
- PS.PSI (Sumatra, 2,927 km)
- II.PALK (Sri Lanka, 4,898 km)
- IU.CASY (Antarctica, 8,159 km)

## References

**USGS Event Pages**:
- Negros 2012: https://earthquake.usgs.gov/earthquakes/eventpage/usp000hv20
- Bohol 2013: https://earthquake.usgs.gov/earthquakes/eventpage/usb000jle8
- Mindanao 2019: https://earthquake.usgs.gov/earthquakes/eventpage/us70005n7a

**Data Access**:
- IRIS DMC: https://service.iris.edu/
- ObsPy Documentation: https://docs.obspy.org/

## Verification

To verify these are real seismograms, check the metadata:

```python
import torch
data = torch.load('wavefield_snapshots_2019_Mindanao_M6.6_Tulunan_Cotabato_real.pt')

# Check download timestamp (should be recent)
print(data['metadata']['downloaded_at'])

# Check station information (should have real coordinates)
print(data['metadata']['stations'])

# Check event source (should reference USGS)
print(data['metadata']['event']['source'])
```

**Key Indicators of Real Data**:
- Downloaded timestamp is recent (2025-11-23 or later)
- Metadata includes real station coordinates from IRIS inventory
- Event parameters match USGS catalog
- File size is reasonable (~600-750 KB for 70 seconds of multi-station data)
- Displacement amplitudes are realistic (10⁻⁷ to 10⁻⁶ m range)

---

**Scientific Integrity**: These waveforms are from actual seismometer recordings. We never mix or misrepresent synthetic computer-generated data as real observational data.
