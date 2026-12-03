"""Start the viewer: `uv run python -m slideviewer`, then open http://127.0.0.1:8000 in a browser."""

from __future__ import annotations

import argparse
import logging
import os
import threading
import webbrowser
from pathlib import Path

import uvicorn

from slideviewer.adapters import DEFAULT_TASK, list_models
from slideviewer.labelled import LabelledTiles
from slideviewer.server import LOADED_MODELS, create_app

REPO = Path(__file__).resolve().parent.parent


def pick_device(requested: str) -> str:
    """Use the graphics card when PyTorch can see one, unless a device was named."""
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


OWN_ADAPTER = "centre_map_unet"  # the adapter of the model folders this project's training writes


def models_to_warm(specs) -> tuple[str, ...]:
    """The ids to load at start-up: our first model and every community model, the slow ones last.

    That is the default line-up of the split view. When there is no community model, our next
    model takes its place. The classical finder is never warmed, and at most LOADED_MODELS are.
    Only the default task's models are warmed, so another task's model never takes a place in the line-up.
    """
    usable = [s for s in specs if s.available and s.id != "classic" and s.task == DEFAULT_TASK]
    own = [s.id for s in usable if s.adapter == OWN_ADAPTER and not s.slow]
    others = [s.id for s in sorted((s for s in usable if s.adapter != OWN_ADAPTER), key=lambda s: s.slow)]
    picked = own[:1] + others
    if len(picked) < 2:
        picked += own[1:2]
    return tuple(picked[:LOADED_MODELS])


def main() -> None:
    """Parse the command line, build the app and serve it on this computer only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "data", help="folder with slides and pictures")
    parser.add_argument("--models", type=Path, default=REPO / "models", help="folder with model folders")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    parser.add_argument("--device", default="auto", help="auto, cuda or cpu")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    parser.add_argument("--no-warm", action="store_true", help="do not load the first models at start-up")
    parser.add_argument("--conic", type=Path, default=None,
                        help="folder of the CoNIC release (default: the training code's data folder)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.data.mkdir(parents=True, exist_ok=True)
    args.models.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    logging.getLogger("slideviewer").info("data %s, models %s, device %s", args.data, args.models, device)

    # Two models are loaded and run once in the background, so the first run with either is fast
    warm = () if args.no_warm else models_to_warm(list_models(args.models))
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    labelled = LabelledTiles.find(args.conic)
    logging.getLogger("slideviewer").info(
        "labelled tiles: %s", "%d shown" % len(labelled.split) if labelled else "not found (ground truth is off)")
    app = create_app(args.data, args.models, device, warm=warm, labelled=labelled)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
