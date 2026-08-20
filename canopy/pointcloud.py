"""Point-cloud loading and ground/vegetation separation.

Works with classified point clouds (ASPRS class 2 = ground, as delivered by
e.g. the Finnish NLS open LiDAR programme) and falls back to a percentile
ground estimate when the tile is unclassified.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GROUND_CLASS = 2
# ASPRS: 3 = low vegetation, 4 = medium, 5 = high.
VEGETATION_CLASSES = (3, 4, 5)


@dataclass
class PointCloud:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    classification: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = len(self.x)
        if not (len(self.y) == len(self.z) == n):
            raise ValueError("x, y and z must have equal length")
        if self.classification is not None and len(self.classification) != n:
            raise ValueError("classification length must match point count")

    def __len__(self) -> int:
        return len(self.x)

    @property
    def is_classified(self) -> bool:
        return (
            self.classification is not None
            and bool(np.any(self.classification == GROUND_CLASS))
        )

    def ground_mask(self) -> np.ndarray:
        """Boolean mask of ground returns.

        Classified tiles use ASPRS class 2. Unclassified tiles fall back to
        treating the lowest height percentile per tile as ground, which is
        crude but keeps the pipeline usable on raw exports.
        """
        if self.is_classified:
            return self.classification == GROUND_CLASS
        threshold = np.percentile(self.z, 5)
        return self.z <= threshold

    def bounds(self) -> tuple[float, float, float, float]:
        return (
            float(self.x.min()),
            float(self.y.min()),
            float(self.x.max()),
            float(self.y.max()),
        )


def load_las(path: str) -> PointCloud:
    """Load a LAS/LAZ file into a PointCloud. Requires laspy at runtime."""
    import laspy

    las = laspy.read(path)
    classification = np.asarray(las.classification, dtype=np.uint8)
    return PointCloud(
        x=np.asarray(las.x, dtype=np.float64),
        y=np.asarray(las.y, dtype=np.float64),
        z=np.asarray(las.z, dtype=np.float64),
        classification=classification if classification.size else None,
    )
