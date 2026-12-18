"""Scene discovery on the Microsoft Planetary Computer STAC API (public, no key)."""
from __future__ import annotations

import time
from collections import defaultdict

import pandas as pd

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def _client():
    import planetary_computer
    import pystac_client
    return pystac_client.Client.open(PC_STAC, modifier=planetary_computer.sign_inplace,
                                     timeout=60)


def search(collection: str, bbox, start: str, end: str, max_cloud: float | None = None,
           retries: int = 4):
    """Return a list of signed STAC items (with simple retry on network errors)."""
    query = {"eo:cloud_cover": {"lt": max_cloud}} if max_cloud is not None else None
    for attempt in range(retries):
        try:
            return list(_client().search(collections=[collection], bbox=list(bbox),
                                         datetime=f"{start}/{end}", query=query,
                                         limit=200).items())
        except Exception:  # noqa: BLE001 - network hiccups on long searches
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return []


def month_key(item) -> str:
    return pd.Timestamp(item.datetime).strftime("%Y-%m")


def group_by_month(items, months: list[str]) -> dict[str, list]:
    """Bucket items into ``YYYY-MM`` keys; months with no scenes map to []."""
    out = defaultdict(list)
    for it in items:
        k = month_key(it)
        if k in months:
            out[k].append(it)
    return {m: out.get(m, []) for m in months}


def month_range(start: str, end: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start[:7], end[:7], freq="M")]


def period_bounds(months: list[str]) -> tuple[str, str]:
    """First day of the first month and last day of the last month (ISO dates)."""
    first = pd.Period(months[0], "M").start_time
    last = pd.Period(months[-1], "M").end_time
    return first.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d")
