import numpy as np
import pytest

from canopy.chm import compute_chm
from canopy.pointcloud import PointCloud
from canopy.synthetic import synthetic_forest
from canopy.trees import detect_treetops, stand_summary, treetops_geojson


@pytest.fixture(scope="module")
def forest():
    return synthetic_forest(extent=100.0, seed=7)


def test_chm_heights_are_plausible(forest):
    cloud, truth = forest
    chm = compute_chm(cloud, resolution=1.0)
    tallest_truth = max(h for _, _, h in truth)
    assert chm.values.min() >= 0.0
    # CHM peak should be close to the tallest planted tree.
    assert abs(chm.values.max() - tallest_truth) < 2.0


def test_treetop_detection_recovers_planted_trees(forest):
    cloud, truth = forest
    chm = compute_chm(cloud, resolution=1.0)
    tops = detect_treetops(chm, min_height=4.0)

    # Every planted tree should have a detected top within its crown radius,
    # and the total count should be close to ground truth (no mass
    # over-segmentation).
    matched = 0
    for tx, ty, height in truth:
        radius = max(1.5, height * 0.15) + 1.0
        if any((t.x - tx) ** 2 + (t.y - ty) ** 2 <= radius**2 for t in tops):
            matched += 1
    assert matched == len(truth)
    assert len(tops) <= len(truth) * 1.3


def test_detected_heights_match_ground_truth(forest):
    cloud, truth = forest
    chm = compute_chm(cloud, resolution=1.0)
    tops = detect_treetops(chm, min_height=4.0)
    by_height = sorted(t.height for t in tops)[-3:]
    tallest_truth = sorted(h for _, _, h in truth)[-3:]
    for detected, actual in zip(by_height, tallest_truth):
        assert abs(detected - actual) < 2.5


def test_summary_fields(forest):
    cloud, truth = forest
    chm = compute_chm(cloud, resolution=1.0)
    tops = detect_treetops(chm)
    summary = stand_summary(chm, tops)
    assert summary["area_ha"] == pytest.approx(1.0, rel=0.05)
    assert summary["tree_count"] == len(tops)
    assert 0.0 < summary["canopy_cover_fraction"] < 1.0
    assert summary["max_height_m"] > summary["mean_canopy_height_m"]


def test_geojson_shape(forest):
    cloud, _ = forest
    chm = compute_chm(cloud, resolution=1.0)
    tops = detect_treetops(chm)
    gj = treetops_geojson(tops)
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == len(tops)
    feature = gj["features"][0]
    assert feature["geometry"]["type"] == "Point"
    assert feature["properties"]["height_m"] > 0


def test_unclassified_cloud_falls_back_to_percentile_ground():
    cloud, _ = synthetic_forest(extent=60.0, seed=3)
    unclassified = PointCloud(x=cloud.x, y=cloud.y, z=cloud.z, classification=None)
    chm = compute_chm(unclassified, resolution=1.0)
    assert chm.values.max() > 5.0  # trees still stand out above estimated ground


def test_empty_cloud_rejected():
    empty = PointCloud(
        x=np.array([]), y=np.array([]), z=np.array([]), classification=None
    )
    with pytest.raises(ValueError):
        compute_chm(empty)


def test_even_window_rejected(forest):
    cloud, _ = forest
    chm = compute_chm(cloud, resolution=1.0)
    with pytest.raises(ValueError):
        detect_treetops(chm, window=4)
