"""CLI: compute canopy metrics from a LAS/LAZ tile or the synthetic demo.

Usage:
    python -m canopy demo
    python -m canopy analyze tile.laz --resolution 1.0 --min-height 4 \
        --out-summary summary.json --out-treetops treetops.geojson
"""

from __future__ import annotations

import argparse
import json
import sys

from .chm import compute_chm
from .pointcloud import load_las
from .synthetic import synthetic_forest
from .trees import detect_treetops, stand_summary, treetops_geojson


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="canopy")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the pipeline on a synthetic forest")
    demo.add_argument("--resolution", type=float, default=1.0)
    demo.add_argument("--min-height", type=float, default=4.0)

    analyze = sub.add_parser("analyze", help="analyze a LAS/LAZ tile")
    analyze.add_argument("path")
    analyze.add_argument("--resolution", type=float, default=1.0)
    analyze.add_argument("--min-height", type=float, default=4.0)
    analyze.add_argument("--out-summary", default=None)
    analyze.add_argument("--out-treetops", default=None)

    args = parser.parse_args(argv)

    if args.command == "demo":
        cloud, truth = synthetic_forest()
        chm = compute_chm(cloud, resolution=args.resolution)
        tops = detect_treetops(chm, min_height=args.min_height)
        summary = stand_summary(chm, tops)
        summary["ground_truth_trees"] = len(truth)
        print(json.dumps(summary, indent=2))
        return 0

    cloud = load_las(args.path)
    chm = compute_chm(cloud, resolution=args.resolution)
    tops = detect_treetops(chm, min_height=args.min_height)
    summary = stand_summary(chm, tops)
    print(json.dumps(summary, indent=2))

    if args.out_summary:
        with open(args.out_summary, "w") as f:
            json.dump(summary, f, indent=2)
    if args.out_treetops:
        with open(args.out_treetops, "w") as f:
            json.dump(treetops_geojson(tops), f)

    return 0


if __name__ == "__main__":
    sys.exit(main())
