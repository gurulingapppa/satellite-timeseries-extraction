"""Benchmark: real Planetary Computer extraction + offline compute throughput.

    python benchmark/run_benchmark.py --farms 200 --start 2024-01 --end 2024-12

Writes benchmark/results.json, benchmark/sample_output.csv and docs/example_timeseries.png.
Field polygons are synthetic (generated rectangles in rural Punjab, India) - no
real farm boundaries are used.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import resource
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tsextract.cloudfill import fill_gaps  # noqa: E402
from tsextract.pipeline import ExtractConfig, extract  # noqa: E402
from tsextract.polygons import synthetic_fields  # noqa: E402
from tsextract.zonal import build_pixel_index, zonal_mean  # noqa: E402


class PeakRSS:
    """Sample resident memory in a background thread."""

    def __init__(self):
        self.peak = 0
        self._stop = threading.Event()
        self._p = psutil.Process()

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._p.memory_info().rss)
            time.sleep(0.2)

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def compute_only(n_farms=100_000, months=12, side=4000):
    """Zonal stats + gap fill on a synthetic 40x40 km, 12-month raster stack."""
    from affine import Affine
    from shapely.geometry import box
    rng = np.random.default_rng(0)
    stack = rng.normal(0.5, 0.1, (months, side, side)).astype(np.float32)
    T = Affine(10, 0, 0, 0, -10, side * 10)
    xs = rng.uniform(0, side * 10 - 300, n_farms)
    ys = rng.uniform(300, side * 10, n_farms)
    geoms = [box(x, y - h, x + w, y) for x, y, w, h in
             zip(xs, ys, rng.uniform(60, 220, n_farms), rng.uniform(60, 220, n_farms))]
    zonal_mean(stack[:1, :50, :50], build_pixel_index(geoms[:2], T, (50, 50)))  # JIT warm-up
    t = time.perf_counter()
    idx = build_pixel_index(geoms, T, (side, side))
    t_idx = time.perf_counter() - t
    t = time.perf_counter()
    out = zonal_mean(stack, idx, robust=True)
    t_zonal = time.perf_counter() - t
    out[rng.random(out.shape) < 0.2] = np.nan
    t = time.perf_counter()
    fill_gaps(out, sigma=0.3)
    t_fill = time.perf_counter() - t
    return dict(farms=n_farms, months=months, raster_px=f"{side}x{side}",
                rasterise_s=round(t_idx, 2), zonal_s=round(t_zonal, 2), gapfill_s=round(t_fill, 2),
                farms_per_min=round(n_farms / (t_idx + t_zonal + t_fill) * 60))


def plot(df, out_png, months):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(months))
    pick = df.sort_values("n_pixels", ascending=False).farm_id.iloc[[0, 5, 10, 15]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    panels = [("NDVI", "NDVI (stored scale, x*100+100)"), ("BSI", "BSI (stored scale)"),
              ("VH", "Sentinel-1 VH (dB)"), ("RVI", "Radar Vegetation Index")]
    for ax, (k, title) in zip(axes.flat, panels):
        cols = [f"{m}_{k}" for m in months]
        q = df[cols].quantile([0.1, 0.5, 0.9]).to_numpy()
        ax.fill_between(x, q[0], q[2], color="0.85", label="10-90% of farms")
        ax.plot(x, q[1], color="0.4", lw=1.5, ls="--", label="median")
        for fid in pick:
            ax.plot(x, df.loc[df.farm_id == fid, cols].to_numpy()[0], lw=1.4, label=fid)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xticks(x, [m[2:] for m in months], rotation=45, fontsize=8)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"Monthly per-farm series, {len(df)} synthetic fields, rural Punjab "
                 f"({months[0]} to {months[-1]})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farms", type=int, default=200)
    ap.add_argument("--spread-km", type=float, default=4.0)
    ap.add_argument("--start", default="2024-01")
    ap.add_argument("--end", default="2024-12")
    ap.add_argument("--max-cloud", type=float, default=40.0)
    ap.add_argument("--skip-network", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    res = {"machine": f"{platform.machine()} / {psutil.cpu_count()} cores / "
                      f"{psutil.virtual_memory().total / 2**30:.0f} GB",
           "python": platform.python_version()}
    if not a.skip_network:
        farms = synthetic_fields(a.farms, spread_km=a.spread_km, seed=7)
        farms.to_file(ROOT / "benchmark" / "synthetic_fields.geojson", driver="GeoJSON")
        cfg = ExtractConfig(start=a.start, end=a.end, max_cloud=a.max_cloud)
        with PeakRSS() as mem:
            df = extract(farms, cfg)
        months = [c[:7] for c in df.columns if c.endswith("_NDVI")]
        res["end_to_end"] = dict(
            farms=len(df), months=len(months), indices=list(cfg.indices),
            area_km2=round(float(farms.to_crs(32643).area.sum() / 1e6), 2),
            s2_scenes=cfg.stats.get("s2_scenes"), s1_scenes=cfg.stats.get("s1_scenes"),
            chunks=cfg.stats["chunks"], seconds=round(cfg.stats["seconds"], 1),
            farms_per_min=round(len(df) / cfg.stats["seconds"] * 60, 1),
            farm_months_per_s=round(len(df) * len(months) / cfg.stats["seconds"], 1),
            peak_rss_mb=round(mem.peak / 2**20),
            raw_gap_fraction={k: round(v, 3) for k, v in cfg.stats["raw_gap_fraction"].items()},
        )
        df.to_csv(ROOT / "benchmark" / "sample_output.csv", index=False)
        plot(df, ROOT / "docs" / "example_timeseries.png", months)
    res["compute_only"] = compute_only()
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res["process_max_rss_mb"] = round(ru / (2**20 if sys.platform == "darwin" else 2**10))
    (ROOT / "benchmark" / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
