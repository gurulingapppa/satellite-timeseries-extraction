# satellite-timeseries-extraction

[![tests](https://github.com/gurulingapppa/satellite-timeseries-extraction/actions/workflows/tests.yml/badge.svg)](https://github.com/gurulingapppa/satellite-timeseries-extraction/actions/workflows/tests.yml)

**Clean monthly NDVI / BSI / Sentinel-1 (VH, VV, RVI) time series for thousands of farm
polygons, straight from public STAC.** It uses windowed COG reads, a numba zonal-statistics kernel and vectorised
gap filling, and every step maps one-to-one to an OpenEO process.

The output is one wide table: one row per farm and one `YYYY-MM_INDEX` column per month and
index. Crop-type, plantation-age and harvest models can use it directly.

```
farm_id,n_pixels,2024-01_NDVI,...,2024-12_NDVI,2024-01_BSI,...,2024-12_VH,...,2024-12_VV,...,2024-12_RVI
F00000,212,157.31,...
```

![example series](docs/example_timeseries.png)

*Real output on 200 synthetic field polygons in rural Punjab, India, for 2024. The wheat
(Rabi) peak in Feb–Mar, harvest in Apr–May and paddy (Kharif) in Aug–Sep stand out in
both the optical and the radar series.*

---

## Pipeline

```mermaid
flowchart LR
    A[Farm polygons<br/>GeoJSON / GPKG] --> B[Repair + k-means<br/>spatial chunks]
    B --> C[Per chunk: UTM 10 m grid<br/>+ pixel index built once]
    C --> D[STAC search<br/>Planetary Computer]
    D --> E1[S2 L2A: B02 B04 B08 B11 SCL<br/>windowed COG reads]
    D --> E2[S1 RTC: VV VH<br/>windowed COG reads]
    E1 --> F1[offset fix, SCL mask<br/>NDVI, BSI]
    E2 --> F2[Lee filter<br/>dB, RVI]
    F1 --> G1[monthly median]
    F2 --> G2[monthly mean]
    G1 --> H[numba zonal mean<br/>per farm]
    G2 --> H
    H --> I[gap fill: linear + edge hold<br/>+ Gaussian smoothing]
    I --> J[(wide CSV<br/>YYYY-MM_INDEX)]
```

| Stage | What it does | Why it matters |
|---|---|---|
| **K-means spatial chunking** | Clusters farm centroids until each chunk holds at most N farms and spans at most 0.25°. | Each chunk reads one small raster window instead of whole 110 km scenes. |
| **Shared UTM grid** | All scenes for a chunk, S2 and S1 alike, are warped onto one 10 m grid through `WarpedVRT`. | GDAL fetches only the COG tiles that intersect the window. There is no Dask and no full-scene download. |
| **Pixel index built once** | Each polygon is rasterised inside its own bounding window into a flat `(row, col)` index, reused for every month and index. | 80× faster than masking the full grid per polygon (500 polygons on a 2000² grid: 3.9 s → 0.05 s). |
| **Numba zonal kernel** | Parallel over farms. NDVI/BSI use a robust mean (pixels within mean ± 1 SD, which rejects edge, road and tree pixels); S1 uses a plain mean with `all_touched`. | Throughput is limited by I/O, not compute. |
| **Processing-baseline fix** | Subtracts the +1000 DN offset from L2A scenes processed with baseline ≥ 04.00 (from Jan 2022). | Without it, NDVI is biased low after 2022 and breaks multi-year series. |
| **Gap fill** | Vectorised linear interpolation, edge hold and Gaussian smoothing (σ = 0.3 months) over the whole farm × month matrix. | Cloudy monsoon months still get a value; all-NaN farms stay NaN. |

## OpenEO mapping

Each local step corresponds to an OpenEO process, so the same pipeline can run as a
process graph on any OpenEO back-end. `tsextract.schema.OPENEO_MAPPING` holds this table.

| Step | OpenEO process | Implemented in |
|---|---|---|
| Spatial chunking (k-means on centroids) | `client-side split, one batch job per chunk` | `polygons.split_spatially` |
| Scene search (S2 L2A / S1 RTC) | `load_collection(spatial_extent, temporal_extent)` | `stac.search` |
| Windowed read onto UTM grid | `load_collection + resample_spatial(projection, resolution)` | `reader.read_on_grid` |
| SCL cloud / shadow mask | `mask(SCL in {0,1,3,8,9,10,11})` | `indices.scl_valid` |
| BOA offset harmonisation | `apply(x - 1000) / linear_scale_range` | `indices.to_reflectance` |
| NDVI / BSI | `ndvi() / reduce_dimension(bands, custom formula)` | `indices.ndvi / indices.bsi` |
| Lee speckle filter | `apply_neighborhood(run_udf, size=3x3)` | `indices.lee_filter` |
| RVI, dB conversion | `reduce_dimension(bands) / apply(10*log10(x))` | `indices.rvi / indices.to_db` |
| Monthly composite | `aggregate_temporal_period(period='month', reducer=median or mean)` | `pipeline._s2_month / _s1_month` |
| Per-farm zonal mean | `aggregate_spatial(geometries, reducer=mean)` | `zonal.zonal_mean` |
| Temporal gap fill + smoothing | `apply_dimension(t, array_interpolate_linear) + run_udf(gaussian)` | `cloudfill.fill_gaps` |
| Stored scale (x*100+100) | `linear_scale_range(-1, 1, 0, 200)` | `indices.to_stored_scale` |

## Benchmark

Measured with `benchmark/run_benchmark.py` on an Apple M3 Pro laptop (11 cores, 18 GB) over a
home connection that ran at **about 3 Mbit/s** to the Planetary Computer storage region
(West Europe).

**End to end, real data.** 200 synthetic field polygons (0.5–4.6 ha, 3.8 km² of fields)
in rural Punjab, 12 months of 2024, all 5 indices:

| Metric | Value |
|---|---|
| Scenes read (windowed) | 42 Sentinel-2 L2A + 131 Sentinel-1 RTC |
| Wall time | 24.0 min, about 8.3 s per scene |
| Throughput | 8.3 farms/min, 1.7 farm-months/s, all 5 indices |
| Peak memory (RSS) | **649 MB** |
| Months with no clear observation, before gap fill | 0 % (monthly compositing over every scene in the month) |

**Compute only, no network.** 100,000 polygons on a 4000 × 4000 px (40 × 40 km) grid over
12 months:

| Step | Time |
|---|---|
| Rasterise pixel index (windowed) | 9.7 s |
| Numba robust zonal mean, 1.2 M farm-months | 0.37 s |
| Gap fill + Gaussian smoothing | 0.82 s |
| **Throughput** | **about 550,000 farms/min** |

How to read these numbers: once the pixels are local, the per-farm cost is negligible.
Run time is set by how many scene windows have to be downloaded, which depends on the area
covered, not the number of farms. The 200-farm run downloads the same windows a 2,000-farm
run in the same area would. On a VM in the data's Azure region, the same run is bounded by
the thread pool rather than by bandwidth.

Rasterising each polygon inside its own window, instead of over the whole chunk grid as the
first version did, is **80× faster** (500 polygons on a 2000² grid: 3.9 s → 0.05 s).
At 100k farms the full-grid approach would take hours.

## Quick start

```bash
pip install -r requirements.txt          # or: pip install -e .
tsextract fields.geojson -o series.csv --start 2024-01 --end 2024-12 -v

# optical only, raw [-1, 1] scale
tsextract fields.geojson -o ndvi.csv --indices NDVI,BSI --raw-scale
```

```python
from tsextract import ExtractConfig, extract
from tsextract.polygons import load_farms, synthetic_fields

farms = synthetic_fields(50)                 # or load_farms("fields.geojson", id_col="plot_id")
cfg = ExtractConfig(start="2024-01", end="2024-12", indices=("NDVI", "VH", "RVI"))
df = extract(farms, cfg)
print(cfg.stats)                             # scenes read, chunks, seconds, raw gap fraction
```

Planetary Computer is public: scenes are signed anonymously and no API key is needed.

Reproduce the benchmark and figure:

```bash
pip install -e ".[bench]"
python benchmark/run_benchmark.py --farms 200 --start 2024-01 --end 2024-12
```

## Repository layout

```
tsextract/
  polygons.py   load / repair farms, k-means spatial chunking, synthetic field generator
  grid.py       shared UTM 10 m grid per chunk
  stac.py       Planetary Computer search, month grouping (with retries)
  reader.py     windowed COG reads onto the grid (WarpedVRT, threaded)
  indices.py    NDVI, BSI, SCL mask, baseline offset, Lee filter, RVI, dB, stored scale
  zonal.py      windowed rasterisation + parallel numba zonal kernel
  cloudfill.py  vectorised gap fill + Gaussian smoothing
  schema.py     wide YYYY-MM_INDEX output + OpenEO mapping table
  pipeline.py   orchestration (ExtractConfig, extract)
  cli.py        `tsextract` command
benchmark/      benchmark script, results.json, sample output
tests/          unit tests on synthetic arrays (no network); CI runs pandas 2 and 3
```

## Design notes and limitations

- **Network-bound.** On a fast cloud VM in the same Azure region as the data (West Europe),
  reads are about 10–50× faster than on the home connection used for the benchmark above.
  Compute is a small share of the run time.
- **Cost scales with area, not farm count.** A chunk window costs the same to read whether
  it holds 20 or 2,000 farms, so dense clusters of small farms get the best throughput.
- **Monthly median composite** for optical data. `--reducer max` gives a greenest-pixel
  composite instead. Monthly compositing cannot resolve events shorter than about a month.
- **SCL masking is only as good as Sen2Cor.** Thin cirrus and haze occasionally get
  through; the robust zonal mean and the temporal smoothing absorb most of this.
- **S1 RTC** is terrain-corrected gamma0 (linear power). VH and VV are returned in dB and
  RVI is computed on the Lee-filtered linear values. Ascending and descending passes are
  averaged together.
- **Stored scale** (`value × 100 + 100`, NDVI roughly 100–190) is the default because the
  downstream models were trained on it. Use `--raw-scale` for [-1, 1].
- The benchmark polygons are generated rectangles, not surveyed field boundaries.

## License

MIT
