from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from typing import Optional, Tuple

import numpy as np

# USGS 3DEP is published as PER-PROJECT Entwine Point Tiles, NOT one CONUS file
# (the old USGS_LPC_CONUS/ept.json 404s). Resolve the covering project(s) via the
# hobuinc boundary index, then read that project's EPT. All usgs-lidar-public EPTs
# are EPSG:3857, so the query bbox (lon/lat) is reprojected to web-mercator meters.
_INDEX_URL = "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson"
_INDEX_CACHE = "/tmp/usgs_lidar_resources.geojson"
_R = 20037508.342789244  # web-mercator half-extent


def _load_index() -> dict:
    if not os.path.exists(_INDEX_CACHE):
        urllib.request.urlretrieve(_INDEX_URL, _INDEX_CACHE)  # ~30 MB, cached
    return json.load(open(_INDEX_CACHE))


def _to_3857(lon: float, lat: float) -> Tuple[float, float]:
    x = lon * _R / 180.0
    y = math.log(math.tan((90.0 + lat) * math.pi / 360.0)) / (math.pi / 180.0) * _R / 180.0
    return x, y


def _covering_epts(lon: float, lat: float) -> list[dict]:
    """Project EPTs whose coverage polygon contains (lon, lat), newest first."""
    from shapely.geometry import Point, shape
    pt = Point(lon, lat)
    hits = []
    for f in _load_index().get("features", []):
        try:
            if shape(f["geometry"]).contains(pt):
                hits.append(f["properties"])
        except Exception:  # noqa: BLE001
            continue

    def year(p: dict) -> int:
        m = re.search(r"(\d{4})", p.get("name", ""))
        return int(m.group(1)) if m else 0

    return sorted(hits, key=year, reverse=True)


def fetch_3dep(bbox: Tuple[float, float, float, float]) -> Optional[np.ndarray]:
    """Fetch USGS 3DEP LiDAR for *bbox* (min_lon,min_lat,max_lon,max_lat, WGS-84).

    Returns an Nx3 float32 array of (lon, lat, z) points, or None if PDAL is
    unavailable, no project covers the point, or the read yields no points.
    """
    try:
        import pdal
    except ImportError:
        return None

    min_lon, min_lat, max_lon, max_lat = bbox
    cx, cy = (min_lon + max_lon) / 2.0, (min_lat + max_lat) / 2.0
    epts = _covering_epts(cx, cy)
    if not epts:
        return None

    xmin, ymin = _to_3857(min_lon, min_lat)
    xmax, ymax = _to_3857(max_lon, max_lat)
    bounds = f"([{xmin}, {xmax}], [{ymin}, {ymax}])"

    for proj in epts[:3]:  # try newest few in case one is unreadable
        pipeline_json = json.dumps({"pipeline": [
            {"type": "readers.ept", "filename": proj["url"], "bounds": bounds},
            {"type": "filters.reprojection", "in_srs": "EPSG:3857", "out_srs": "EPSG:4326"},
        ]})
        try:
            pipeline = pdal.Pipeline(pipeline_json)
            pipeline.execute()
            arrays = pipeline.arrays
            if arrays and len(arrays[0]) > 0:
                a = arrays[0]
                return np.column_stack([
                    a["X"].astype(np.float32),
                    a["Y"].astype(np.float32),
                    a["Z"].astype(np.float32),
                ])
        except Exception:  # noqa: BLE001
            continue
    return None
