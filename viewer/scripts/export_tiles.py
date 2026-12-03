"""Copy labelled CoNIC tiles into a task folder, as pictures the viewer can score.

Each tile becomes <name>.png, <name>.json (its resolution, 0.5 µm per pixel), <name>.truth.json
(the cells the pathologists marked) and <name>.case.json (its source, its split, and which models
have seen it in training). The tiles with the most inflammatory cells are chosen, a few from each
source collection, so the demonstration shows varied tissue. The test split is exported only when
asked for by name, because it is held out: no tuning decision may be based on it.

    uv run python scripts/export_tiles.py --split test --count 24 --out data/inflammation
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
SPLIT_WORDS = {"dev": "development", "train": "training", "test": "test"}
SOURCE_NAMES = {"consep": "CoNSeP", "crag": "CRAG", "dpath": "DigestPath", "glas": "GlaS", "pannuke": "PanNuke"}


def seen_by(source: str, split: str) -> dict[str, str]:
    """Which models have seen a CoNIC tile in training, by model folder name.

    Our detector learned from the training split only. KongNet trained on the whole public CoNIC
    release (its paper's nucleus counts match the release exactly). HoVer-Net's PanNuke training
    re-uses PanNuke images and UHCW slides, whose lists are not published; DigestPath comes from
    hospitals that are not PanNuke sources.
    """
    ours = "seen" if split == "train" else "not seen"
    return {"exp-002-run-001": ours, "exp-003-run-001": ours, "kongnet-conic": "seen",
            "hovernet-pannuke": "not seen" if source == "dpath" else "may have been seen"}


def chosen_tiles(tiles: LabelledTiles, count: int, split: str = "dev") -> list[str]:
    """The split's tiles with the most inflammatory cells, at most PER_SOURCE per collection."""
    conic, _ = training_modules()
    group = [conic.CLASSES.index(c) for c in INFLAMMATORY_GROUP]
    ranked = sorted(tiles.names(split), key=lambda n: -int(np.isin(tiles.truth(n)[:, 2], group).sum()))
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
        split = tiles.split[name]
        (out / f"{name}.truth.json").write_text(json.dumps({"note": SPLIT_NOTES[split], "cells": cells}))
        source = name.split("_", 1)[0]
        case = {"source": source, "split": SPLIT_WORDS[split], "seen": seen_by(source, split),
                "note": f"CoNIC {SPLIT_WORDS[split]} tile from {SOURCE_NAMES.get(source, source)}."}
        (out / f"{name}.case.json").write_text(json.dumps(case, indent=1))


def main() -> None:
    """Parse the options, choose the tiles and write them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--count", type=int, default=24, help="how many tiles to copy")
    parser.add_argument("--split", choices=("dev", "test"), default="dev", help="the split to copy from")
    parser.add_argument("--out", type=Path, default=Path("data/inflammation"), help="the task folder to fill")
    parser.add_argument("--conic", type=Path, default=None, help="folder of the CoNIC release")
    args = parser.parse_args()
    tiles = LabelledTiles.find(args.conic, splits=(args.split,))
    if tiles is None:
        raise SystemExit("The CoNIC release was not found; name its folder with --conic.")
    names = chosen_tiles(tiles, args.count, args.split)
    export(tiles, names, args.out)
    print(f"wrote {len(names)} {SPLIT_WORDS[args.split]} tiles to {args.out}: {', '.join(names)}")


if __name__ == "__main__":
    main()
