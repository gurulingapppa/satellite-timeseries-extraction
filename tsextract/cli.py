"""Command line entry point: ``tsextract farms.geojson -o series.csv``."""
from __future__ import annotations

import argparse
import json
import logging
import sys

from tsextract.pipeline import ExtractConfig, extract
from tsextract.polygons import load_farms


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="tsextract", description="Per-farm monthly Sentinel-2/Sentinel-1 time series "
                                            "from Microsoft Planetary Computer.")
    p.add_argument("farms", help="polygon file (GeoJSON / GPKG / Shapefile / GeoParquet)")
    p.add_argument("-o", "--out", required=True, help="output CSV")
    p.add_argument("--id-col", default=None, help="column to use as farm_id")
    p.add_argument("--start", default="2024-01", help="first month YYYY-MM")
    p.add_argument("--end", default="2024-12", help="last month YYYY-MM")
    p.add_argument("--indices", default="NDVI,BSI,VH,VV,RVI")
    p.add_argument("--max-cloud", type=float, default=70.0)
    p.add_argument("--reducer", default="median", choices=["median", "max", "min"])
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--raw-scale", action="store_true", help="keep NDVI/BSI in [-1, 1]")
    p.add_argument("--chunk-farms", type=int, default=2000)
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(message)s")
    farms = load_farms(a.farms, a.id_col)
    cfg = ExtractConfig(start=a.start, end=a.end,
                        indices=tuple(s.strip().upper() for s in a.indices.split(",")),
                        max_cloud=a.max_cloud, s2_reducer=a.reducer, sigma=a.sigma,
                        stored_scale=not a.raw_scale, max_farms_per_chunk=a.chunk_farms)
    df = extract(farms, cfg)
    df.to_csv(a.out, index=False)
    print(json.dumps({k: v for k, v in cfg.stats.items()}, default=float, indent=1),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
