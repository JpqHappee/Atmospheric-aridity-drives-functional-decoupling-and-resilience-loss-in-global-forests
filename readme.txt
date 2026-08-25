# Atmospheric aridity drives functional reorganization and resilience loss in global forests

This repository contains the code and derived kNDVI AR(1) rasters associated with the manuscript submitted to *Communications Earth & Environment*.

## Contents

- `STL_Fitting.py`: performs robust seasonal-trend decomposition of monthly kNDVI time series.
- `AR_tif.py`: calculates lag-1 autocorrelation using a 60-month moving window with a one-month step.
- `kNDVIAR_20012021_mean.tif`: global temporal mean of the moving-window kNDVI AR(1) estimates for 2001–2021, without the forest mask.
- `kNDVI_AR1_mean_2001_2021_forest_masked.tif`: forest-masked temporal mean of the moving-window kNDVI AR(1) estimates used in the manuscript analyses.
- `requirements.txt`: lists the required Python packages.

## Installation

Python 3.9 or later is recommended.

```bash
python -m pip install -r requirements.txt
```

## Usage

Place the monthly STL residual GeoTIFFs in `data/residual/`. Each filename must contain a `YYYYMM` date, for example `residual_kNDVI_200101.tif`.

```bash
python AR_tif.py
```

Input and output paths can also be specified without editing the script:

```bash
python AR_tif.py --input-dir /path/to/residuals --output-dir /path/to/ar1_outputs
```

AR(1) is calculated only for complete 60-month windows; missing observations are not removed or joined across time gaps. The script checks temporal continuity and raster-grid consistency before processing.


## Data

The original kNDVI data sources are described in the manuscript. `kNDVIAR_20012021_mean.tif` is the global unmasked output generated from the moving-window AR(1) estimates. `kNDVI_AR1_mean_2001_2021_forest_masked.tif` is the corresponding forest-masked raster used in the manuscript analyses. 
