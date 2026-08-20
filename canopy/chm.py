"""Canopy Height Model (CHM) computation.

DTM (ground) and DSM (surface) are gridded from the point cloud with simple
binned aggregation; the CHM is their difference. Gaps in the ground grid are
filled by nearest-neighbour so sparse ground returns under dense canopy do
not punch holes in the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .pointcloud import PointCloud


@dataclass
class Grid:
    values: np.ndarray  # 2D, row 0 = min y edge
    x_min: float
    y_min: float
    resolution: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape

    def cell_center(self, row: int, col: int) -> tuple[float, float]:
        return (
            self.x_min + (col + 0.5) * self.resolution,
            self.y_min + (row + 0.5) * self.resolution,
        )


def _bin_aggregate(
    cloud_x: np.ndarray,
    cloud_y: np.ndarray,
    cloud_z: np.ndarray,
    x_min: float,
    y_min: float,
    n_rows: int,
    n_cols: int,
    resolution: float,
    reducer: str,
) -> np.ndarray:
    cols = np.clip(((cloud_x - x_min) / resolution).astype(int), 0, n_cols - 1)
    rows = np.clip(((cloud_y - y_min) / resolution).astype(int), 0, n_rows - 1)
    flat = rows * n_cols + cols

    out = np.full(n_rows * n_cols, np.nan)
    order = np.argsort(flat)
    flat_sorted = flat[order]
    z_sorted = cloud_z[order]
    boundaries = np.flatnonzero(np.diff(flat_sorted)) + 1
    groups = np.split(z_sorted, boundaries)
    keys = flat_sorted[np.concatenate(([0], boundaries))] if len(flat_sorted) else []

    for key, group in zip(keys, groups):
        out[key] = group.max() if reducer == "max" else group.min()

    return out.reshape(n_rows, n_cols)


def _fill_nearest(values: np.ndarray) -> np.ndarray:
    mask = np.isnan(values)
    if not mask.any():
        return values
    if mask.all():
        raise ValueError("cannot fill a grid with no data at all")
    indices = ndimage.distance_transform_edt(
        mask, return_distances=False, return_indices=True
    )
    return values[tuple(indices)]


def compute_chm(cloud: PointCloud, resolution: float = 1.0) -> Grid:
    """Compute a canopy height model at the given cell resolution (metres)."""
    if len(cloud) == 0:
        raise ValueError("empty point cloud")

    x_min, y_min, x_max, y_max = cloud.bounds()
    n_cols = max(1, int(np.ceil((x_max - x_min) / resolution)))
    n_rows = max(1, int(np.ceil((y_max - y_min) / resolution)))

    ground = cloud.ground_mask()
    if not ground.any():
        raise ValueError("no ground points found")

    dtm = _bin_aggregate(
        cloud.x[ground], cloud.y[ground], cloud.z[ground],
        x_min, y_min, n_rows, n_cols, resolution, reducer="min",
    )
    dsm = _bin_aggregate(
        cloud.x, cloud.y, cloud.z,
        x_min, y_min, n_rows, n_cols, resolution, reducer="max",
    )

    dtm = _fill_nearest(dtm)
    dsm = _fill_nearest(dsm)

    chm = dsm - dtm
    # Negative cells are noise (e.g. ground outliers above surface returns).
    np.clip(chm, 0.0, None, out=chm)

    return Grid(values=chm, x_min=x_min, y_min=y_min, resolution=resolution)
