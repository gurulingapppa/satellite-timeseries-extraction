"""Fast per-farm monthly satellite time-series extraction (Sentinel-2 + Sentinel-1)."""

from tsextract.cloudfill import fill_gaps
from tsextract.pipeline import ExtractConfig, extract

__all__ = ["ExtractConfig", "extract", "fill_gaps"]
__version__ = "0.1.0"
