"""Time each available model on one square region of a slide, as the viewer would run it.

Usage: uv run python scripts/benchmark.py data/<slide> --x 20000 --y 15000 --mm 0.5 [--device cpu]
The region starts at (x, y) in full-resolution pixels and is mm millimetres on each side.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from slideviewer.__main__ import REPO, pick_device
from slideviewer.adapters import list_models, load_detector
from slideviewer.detection import detect_region
from slideviewer.images import ImageSource


def main() -> None:
    """Load every available model, run it twice on the region and print both times and the counts.

    The first run includes the card's one-time start-up work; the second is what a user waits for
    on every later run.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slide", type=Path)
    parser.add_argument("--x", type=int, required=True)
    parser.add_argument("--y", type=int, required=True)
    parser.add_argument("--mm", type=float, default=0.5, help="side of the square region in millimetres")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--models", type=Path, default=REPO / "models")
    args = parser.parse_args()

    source = ImageSource.open(args.slide)
    side = round(args.mm * 1000 / source.mpp)
    device = pick_device(args.device)
    print(f"slide {args.slide.name}: {source.width} x {source.height} px at {source.mpp} um/px; device {device}")
    print(f"region ({args.x}, {args.y}) {side} x {side} px = {args.mm} x {args.mm} mm")
    for spec in list_models(args.models):
        if not spec.available:
            print(f"- {spec.id}: skipped ({spec.error})")
            continue
        started = time.perf_counter()
        detector = load_detector(spec, device)
        loaded = time.perf_counter() - started
        first = detect_region(source, detector, args.x, args.y, side, side)
        result = detect_region(source, detector, args.x, args.y, side, side)
        counts = ", ".join(f"{name} {n}" for name, n in result["counts"].items())
        print(
            f"- {spec.id}: load {loaded:.1f} s, first run {first['seconds']:.1f} s, "
            f"second run {result['seconds']:.1f} s, {len(result['cells'])} cells ({counts})"
        )


if __name__ == "__main__":
    main()
