"""Synthetic forest point clouds for tests and demos.

Generates a classified point cloud with an undulating ground surface and
cone-shaped tree crowns at known positions, so detection quality can be
checked against ground truth without downloading real tiles.
"""

from __future__ import annotations

import numpy as np

from .pointcloud import GROUND_CLASS, PointCloud

HIGH_VEGETATION = 5


def synthetic_forest(
    extent: float = 100.0,
    tree_positions: list[tuple[float, float, float]] | None = None,
    ground_density: float = 1.0,
    crown_points: int = 400,
    seed: int = 42,
) -> tuple[PointCloud, list[tuple[float, float, float]]]:
    """Build a synthetic tile.

    ``tree_positions`` is a list of (x, y, height). When omitted, a regular
    plantation-like grid of trees with varying heights is used.
    Returns the cloud and the ground-truth tree list.
    """
    rng = np.random.default_rng(seed)

    if tree_positions is None:
        tree_positions = []
        step = 20.0
        heights = [12.0, 18.0, 24.0, 15.0, 21.0]
        i = 0
        for tx in np.arange(step / 2, extent, step):
            for ty in np.arange(step / 2, extent, step):
                tree_positions.append((float(tx), float(ty), heights[i % len(heights)]))
                i += 1

    def ground_elevation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Gentle rolling terrain, a few metres of relief across the tile.
        return 100.0 + 2.0 * np.sin(x / 30.0) + 1.5 * np.cos(y / 25.0)

    n_ground = int(extent * extent * ground_density)
    gx = rng.uniform(0, extent, n_ground)
    gy = rng.uniform(0, extent, n_ground)
    gz = ground_elevation(gx, gy) + rng.normal(0, 0.05, n_ground)

    xs, ys, zs, cls = [gx], [gy], [gz], [np.full(n_ground, GROUND_CLASS, dtype=np.uint8)]

    for tx, ty, height in tree_positions:
        crown_radius = max(1.5, height * 0.15)
        r = crown_radius * np.sqrt(rng.uniform(0, 1, crown_points))
        theta = rng.uniform(0, 2 * np.pi, crown_points)
        px = tx + r * np.cos(theta)
        py = ty + r * np.sin(theta)
        # Cone: tallest at the stem, tapering to the crown edge.
        rel = 1.0 - (r / crown_radius)
        pz = ground_elevation(px, py) + height * (0.35 + 0.65 * rel)
        xs.append(px)
        ys.append(py)
        zs.append(pz)
        cls.append(np.full(crown_points, HIGH_VEGETATION, dtype=np.uint8))

    cloud = PointCloud(
        x=np.concatenate(xs),
        y=np.concatenate(ys),
        z=np.concatenate(zs),
        classification=np.concatenate(cls),
    )
    return cloud, tree_positions
