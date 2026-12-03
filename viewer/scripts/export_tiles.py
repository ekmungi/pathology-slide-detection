"""Copy labelled CoNIC development tiles into a task folder, as pictures the viewer can score.

Each tile becomes <name>.png, <name>.json (its resolution, 0.5 µm per pixel) and <name>.truth.json
(the cells the pathologists marked). The tiles with the most inflammatory cells are chosen, a few
from each source collection, so the demonstration shows varied tissue. Only the development split
is offered here; the release's test split is never opened.

    uv run python scripts/export_tiles.py --count 24 --out data/inflammation
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from slideviewer.labelled import INFLAMMATORY_GROUP, SPLIT_NOTES, LabelledTiles, training_modules

PER_SOURCE = 6  # at most this many tiles from one source collection (the part of the name before "_")


def chosen_tiles(tiles: LabelledTiles, count: int) -> list[str]:
    """The development tiles with the most inflammatory cells, at most PER_SOURCE per collection."""
    conic, _ = training_modules()
    group = [conic.CLASSES.index(c) for c in INFLAMMATORY_GROUP]
    ranked = sorted(tiles.names("dev"), key=lambda n: -int(np.isin(tiles.truth(n)[:, 2], group).sum()))
    picked, per_source = [], Counter()
    for name in ranked:
        source = name.split("_", 1)[0]
        if per_source[source] < PER_SOURCE:
            picked.append(name)
            per_source[source] += 1
        if len(picked) == count:
            break
    return picked


def export(tiles: LabelledTiles, names: list[str], out: Path) -> None:
    """Write each tile's picture, resolution and marked cells into out."""
    conic, _ = training_modules()
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        Image.fromarray(tiles.image(name)).save(out / f"{name}.png")
        (out / f"{name}.json").write_text(json.dumps({"mpp": 0.5}))
        cells = [{"x": float(x), "y": float(y), "cls": conic.CLASSES[int(c)]} for y, x, c in tiles.truth(name)]
        note = SPLIT_NOTES[tiles.split[name]]
        (out / f"{name}.truth.json").write_text(json.dumps({"note": note, "cells": cells}))


def main() -> None:
    """Parse the options, choose the tiles and write them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--count", type=int, default=24, help="how many tiles to copy")
    parser.add_argument("--out", type=Path, default=Path("data/inflammation"), help="the task folder to fill")
    parser.add_argument("--conic", type=Path, default=None, help="folder of the CoNIC release")
    args = parser.parse_args()
    tiles = LabelledTiles.find(args.conic)
    if tiles is None:
        raise SystemExit("The CoNIC release was not found; name its folder with --conic.")
    names = chosen_tiles(tiles, args.count)
    export(tiles, names, args.out)
    print(f"wrote {len(names)} development tiles to {args.out}: {', '.join(names)}")


if __name__ == "__main__":
    main()
