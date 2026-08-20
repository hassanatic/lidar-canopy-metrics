# lidar-canopy-metrics

Canopy height models and individual tree detection from airborne LiDAR point
clouds, with the stand-level metrics forestry decision support actually runs
on: trees per hectare, canopy cover, height distributions.

Built with the Finnish national open LiDAR programme in mind (NLS /
Maanmittauslaitos 5 p/m² tiles, ASPRS-classified), but any LAS/LAZ tile works,
classified or not.

## What it does

1. **Loads** LAS/LAZ point clouds (`laspy`), using ASPRS ground
   classification when present and falling back to a percentile ground
   estimate on unclassified tiles.
2. **Grids** a DTM (min of ground returns) and DSM (max of all returns) with
   nearest-neighbour gap filling, and derives the **canopy height model**.
3. **Detects treetops** by local maxima on a lightly Gaussian-smoothed CHM —
   the smoothing stops within-crown noise from splitting one crown into
   several peaks, while reported heights stay unsmoothed.
4. **Summarises the stand**: area, tree count and density, canopy cover
   fraction, mean/max canopy height. Treetops export as GeoJSON in the tile
   CRS for use in QGIS or any GIS pipeline.

Accuracy is checked against ground truth: the test suite generates a
synthetic forest with known tree positions and heights on undulating terrain,
and requires exact recovery of the planted trees (25/25 on the default
scene) with height error under 2.5 m.

## Usage

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"

# Synthetic demo, no data needed:
python -m canopy demo

# A real tile (e.g. an NLS Finland laz tile):
python -m canopy analyze tile.laz --resolution 1.0 --min-height 4 \
    --out-summary summary.json --out-treetops treetops.geojson
```

Example output:

```json
{
  "area_ha": 1.0,
  "tree_count": 25,
  "trees_per_ha": 25.0,
  "canopy_cover_fraction": 0.312,
  "mean_canopy_height_m": 9.4,
  "max_height_m": 24.1,
  "mean_treetop_height_m": 18.0
}
```

## Design notes

- Pure `numpy`/`scipy` gridding rather than a GIS framework dependency: the
  whole pipeline is a few hundred lines you can read, and it processes a
  1 km² tile in seconds.
- Negative CHM cells (ground outliers above surface returns) are clipped,
  and DTM gaps under dense canopy are filled by nearest neighbour so sparse
  ground returns do not punch holes in the model.
- The parameters that matter agronomically are explicit: cell resolution,
  minimum tree height, peak window, smoothing sigma.

## Tests

```bash
.venv/bin/python -m pytest
```

Covers CHM plausibility against ground truth, exact treetop recovery,
height accuracy, unclassified-tile fallback, summary fields, GeoJSON shape
and input validation.
