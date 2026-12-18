import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from tsextract.grid import grid_for_bounds, utm_epsg
from tsextract.polygons import clean_farms, split_spatially, synthetic_fields
from tsextract.schema import OPENEO_MAPPING, openeo_table_markdown, to_wide, ts_columns
from tsextract.stac import group_by_month, month_range, period_bounds


def test_synthetic_fields_do_not_overlap():
    g = synthetic_fields(40, spread_km=3, seed=3)
    assert len(g) == 40 and g.farm_id.is_unique
    u = g.to_crs(32643)
    assert abs(u.union_all().area - u.area.sum()) < 1.0  # m^2: no overlaps


def test_clean_farms_repairs_and_ids():
    bow = gpd.GeoSeries.from_wkt(["POLYGON((0 0,1 1,1 0,0 1,0 0))"]).iloc[0]
    g = gpd.GeoDataFrame({"name": ["a", "b", "c"]},
                         geometry=[box(0, 0, 1, 1), bow, None], crs=4326)
    out = clean_farms(g, id_col="name")
    assert len(out) == 2 and out.geometry.is_valid.all()
    assert out.farm_id.tolist() == ["a", "b"]


def test_split_spatially_respects_limits():
    a = synthetic_fields(30, center=(75.0, 30.0), spread_km=2, seed=1)
    b = synthetic_fields(30, center=(76.0, 30.0), spread_km=2, seed=2)
    g = pd.concat([a, b], ignore_index=True)
    labels = split_spatially(g, max_farms_per_chunk=1000, max_extent_deg=0.25)
    assert len(set(labels)) == 2
    assert len(set(labels[:30])) == 1 and labels[0] != labels[-1]
    assert len(set(split_spatially(g, max_farms_per_chunk=20, max_extent_deg=5))) >= 3


def test_grid_snaps_to_utm():
    assert utm_epsg(75.85, 30.88) == 32643 and utm_epsg(-60, -10) == 32721
    gr = grid_for_bounds((75.80, 30.85, 75.82, 30.86), res=10)
    assert gr.crs == "EPSG:32643" and gr.transform.a == 10
    assert gr.transform.c % 10 == 0 and 190 < gr.width < 210


def test_months_and_grouping():
    m = month_range("2023-11", "2024-02")
    assert m == ["2023-11", "2023-12", "2024-01", "2024-02"]
    assert period_bounds(["2024-02"]) == ("2024-02-01", "2024-02-29")

    class It:
        def __init__(self, d):
            self.datetime = pd.Timestamp(d)
    g = group_by_month([It("2023-12-05"), It("2023-12-20"), It("2024-05-01")], m)
    assert [len(g[k]) for k in m] == [0, 2, 0, 0]


def test_wide_schema():
    months = ["2024-01", "2024-02"]
    mats = {"RVI": np.ones((2, 2)), "NDVI": np.array([[150, 151], [140, np.nan]])}
    df = to_wide(["a", "b"], months, mats, extra={"n_pixels": [5, 6]})
    assert list(df.columns) == ["farm_id", "n_pixels", "2024-01_NDVI", "2024-02_NDVI",
                                "2024-01_RVI", "2024-02_RVI"]
    assert ts_columns(df, "NDVI") == ["2024-01_NDVI", "2024-02_NDVI"]


def test_openeo_table():
    md = openeo_table_markdown()
    assert md.count("\n") == len(OPENEO_MAPPING) + 1
    assert "aggregate_spatial" in md and "aggregate_temporal_period" in md
