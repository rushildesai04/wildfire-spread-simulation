"""Provider registry. Only providers with a verified, working implementation are listed;
planned providers are documented in docs/data_sources.md, not stubbed here."""

from __future__ import annotations

from typing import Any

from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest, LayerUnavailable, Provider
from wildfire.data.providers.copernicus_dem import CopernicusDemEarthSearch
from wildfire.data.providers.fire_history import NifcFireHistory
from wildfire.data.providers.fire_progression import FireProgression
from wildfire.data.providers.firms import Firms
from wildfire.data.providers.goes_fdc import GoesFdc
from wildfire.data.providers.gridmet import Gridmet
from wildfire.data.providers.hrrr import HrrrAws
from wildfire.data.providers.landfire import Landfire
from wildfire.data.providers.landsat import LandsatC2L2Planetary
from wildfire.data.providers.lfmc import Lfmc
from wildfire.data.providers.local_raster import LocalRaster
from wildfire.data.providers.planetary import Usgs3depPlanetary
from wildfire.data.providers.sentinel2 import Sentinel2EarthSearch
from wildfire.data.providers.smops import Smops
from wildfire.data.providers.wildland_almanac import WildlandAlmanac

PROVIDERS: dict[str, type[Provider[Any, Any]]] = {
    cls.name: cls
    for cls in (
        Sentinel2EarthSearch,
        CopernicusDemEarthSearch,
        Firms,
        FireProgression,
        LocalRaster,
        Gridmet,
        NifcFireHistory,
        GoesFdc,
        HrrrAws,
        Usgs3depPlanetary,
        LandsatC2L2Planetary,
        Landfire,
        WildlandAlmanac,
        Smops,
        Lfmc,
    )
}


def create_provider(name: str, cache: RawCache, http: HttpClient) -> Provider[Any, Any]:
    try:
        cls = PROVIDERS[name]
    except KeyError:
        raise ValueError(f"unknown provider '{name}'; available: {sorted(PROVIDERS)}") from None
    return cls(cache, http)


__all__ = ["PROVIDERS", "LayerRequest", "LayerUnavailable", "Provider", "create_provider"]
