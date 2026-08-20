"""Treetop detection and stand-level summary statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .chm import Grid


@dataclass
class Treetop:
    x: float
    y: float
    height: float


def detect_treetops(
    chm: Grid,
    min_height: float = 4.0,
    window: int = 3,
    smoothing_sigma: float = 1.0,
) -> list[Treetop]:
    """Local-maximum treetop detection on the CHM.

    The CHM is lightly Gaussian-smoothed first - the standard step that stops
    within-crown surface noise from splitting one crown into several peaks.
    A cell is then a treetop when it is the maximum within a
    (window x window) neighbourhood and taller than ``min_height`` metres,
    which separates trees from shrubs and ground noise; 4 m is a reasonable
    default for managed boreal forest. Reported heights come from the
    unsmoothed CHM so smoothing never biases them downward.
    """
    if window % 2 == 0 or window < 3:
        raise ValueError("window must be an odd integer >= 3")

    values = chm.values
    surface = (
        ndimage.gaussian_filter(values, sigma=smoothing_sigma)
        if smoothing_sigma > 0
        else values
    )
    local_max = ndimage.maximum_filter(surface, size=window, mode="nearest")
    is_peak = (surface == local_max) & (values >= min_height)

    # A flat crown can mark several adjacent cells; keep one treetop per
    # connected peak region.
    labels, count = ndimage.label(is_peak)
    tops: list[Treetop] = []
    for region in range(1, count + 1):
        rows, cols = np.nonzero(labels == region)
        best = np.argmax(values[rows, cols])
        row, col = int(rows[best]), int(cols[best])
        x, y = chm.cell_center(row, col)
        tops.append(Treetop(x=x, y=y, height=float(values[row, col])))

    return tops


def stand_summary(chm: Grid, treetops: list[Treetop], canopy_threshold: float = 2.0) -> dict:
    """Stand-level metrics of the kind forestry decision support runs on."""
    values = chm.values
    cell_area = chm.resolution ** 2
    area_m2 = values.size * cell_area
    area_ha = area_m2 / 10_000.0

    canopy_cells = values >= canopy_threshold
    heights = [t.height for t in treetops]

    return {
        "area_ha": round(area_ha, 4),
        "tree_count": len(treetops),
        "trees_per_ha": round(len(treetops) / area_ha, 1) if area_ha else 0.0,
        "canopy_cover_fraction": round(float(canopy_cells.mean()), 3),
        "mean_canopy_height_m": round(float(values[canopy_cells].mean()), 2)
        if canopy_cells.any()
        else 0.0,
        "max_height_m": round(float(values.max()), 2),
        "mean_treetop_height_m": round(float(np.mean(heights)), 2) if heights else 0.0,
    }


def treetops_geojson(treetops: list[Treetop]) -> dict:
    """Treetops as a GeoJSON FeatureCollection (coordinates in the tile CRS)."""
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [t.x, t.y]},
                "properties": {"height_m": round(t.height, 2)},
            }
            for t in treetops
        ],
    }
