# Slide viewer

Run every command below in this `viewer` folder.

The viewer is a small web app that runs on your own computer. A Python server reads the slide
tile by tile and runs the model; the browser shows the slide with OpenSeadragon.

1. Install [uv](https://docs.astral.sh/uv/), then, in this `viewer` folder:

   ```powershell
   uv sync
   ```

   For the deep-learning models, which need PyTorch and a graphics card, add the extra:

   ```powershell
   uv sync --extra gpu
   ```

2. Put slides (`.svs`, `.ndpi`, `.tif` and the other OpenSlide formats) or ordinary pictures
   (`.png`, `.jpg`) in the `data/` folder. A picture carries no resolution, so the viewer assumes
   0.5 µm per pixel; a file `<picture>.json` holding `{"mpp": 0.25}` overrides it.
3. Put each model in its own folder under `models/` (see below).
4. Start it:

   ```powershell
   uv run python -m slideviewer
   ```

   A browser tab opens at `http://127.0.0.1:8000`. Choose an image and a model, press
   **Draw region** and drag a rectangle (or hold Shift and drag), or press **Use visible area**,
   then press **Count cells**. Each cell is marked by a dot coloured by class, and the panel shows
   the count per class and per mm². While a run goes on, the panel shows what it is doing and the
   button reads **Cancel** (Esc does the same).

   At start-up the server loads two fast models (ours and the first community model) and runs each
   once on a blank region, so the first count takes seconds rather than half a minute; the panel
   shows this preparation. The page remembers the last image and model.

   Options: `--data` and `--models` name other folders, `--port` another port (default 8000),
   `--device` chooses `auto`, `cuda` or `cpu`, `--no-browser` opens no tab, `--no-warm` skips the
   start-up preparation, and `--conic` names the folder of the labelled tiles (see below).

   The server has no accounts, so it listens on this computer only and answers only requests
   addressed to `127.0.0.1` or `localhost`. A web page that points its own domain name at this
   computer is refused.

The `data/` and `models/` folders are ignored by git, so no image or weights file is committed.

## Models

A built-in classical nucleus finder (no training, one class) is always available, so the viewer
can be tried without any weights. The community models appear in the list once their weights are
in place:

| Model | Folder and file | Source |
|---|---|---|
| KongNet trained on CoNIC (lymphocyte, plasma cell, neutrophil, eosinophil, epithelial, connective) | `models/kongnet-conic/KongNet_CoNIC_1.pth` | Hugging Face, `TIACentre/KongNet_pretrained_weights` |
| HoVer-Net trained on PanNuke (one inflammatory class for all immune cells) | `models/hovernet-pannuke/hovernet_fast-pannuke.pth` | Hugging Face, `TIACentre/TIAToolbox_pretrained_weights` |

Both sets of weights are licensed CC BY-NC-SA 4.0, for non-commercial research only.

A model trained by this project's training code plugs in as it is: copy the `model/` folder the
training run writes (`weights.pt` and a `model.json` whose adapter is `centre_map_unet`) to
`models/<name>/`. The viewer rebuilds the ResNet-34 U-Net, loads the weights and decodes the
centre maps with the training code's own rule, so it counts what the evaluation counted. A cell is
a peak at least `min_distance` pixels from a larger one (default 3) whose logit is above its class's
threshold: `class_threshold_logit` gives each class its own, `threshold_logit` covers the classes it
leaves out, and both default to 0, which is probability 0.5. A folder with tuned thresholds is
listed as "thresholds tuned per class", and the newest run is listed first.

On the CoNIC development split, the tuned thresholds raise the count of all nuclei from 76% to 98%
of the pathologists' count (epithelial cells from 65% to 98%), with the four-class F1 at 0.597. On
one 1 × 1 mm region of the colon demonstration slide, the tuned detector counts 5,045 nuclei where
KongNet counts 5,501 and the untuned detector 3,865.

At start-up the viewer warms our first model and the first community model, the pair a
demonstration compares.

Any other model plugs in without changing the viewer's code. Its folder holds the weights, a
`detector.py` and a `model.json`:

```json
{
  "name": "Our inflammatory-cell detector",
  "adapter": "detector.py:Detector",
  "mpp": 0.5,
  "classes": ["lymphocyte", "plasma", "neutrophil", "eosinophil"],
  "target_classes": ["lymphocyte", "plasma", "neutrophil", "eosinophil"]
}
```

`detector.py` defines a class with `load(folder, device)` and `detect(region)`. The region is an
RGB array at the model's µm per pixel, and `detect` returns one dictionary per cell:
`{"x": ..., "y": ..., "cls": ..., "score": ...}`, with the centre in region pixels.
`slideviewer.tiling.detect_in_patches` cuts a large region into patches for a model that takes a
fixed patch size.

A `detector.py` is Python code, and the viewer runs it with your rights the first time the model
is used. Add only model folders you trust. Weights files are safe on their own, because they are
loaded with `weights_only=True`, and `model.json` may name only files inside its own folder.

## Ground truth on the labelled tiles

When the CoNIC release is on this computer (the training code's data folder, or the folder that
`--conic` names), the Slide list also holds its development and training splits. A split opens at
its first tile; **Previous**, **Random** and **Next** move between tiles. Each tile is scored with
the chosen model as soon as it opens: the cells the pathologists marked are rings, drawn at the
3 µm pairing distance, and the model's cells are dots in the same class colours. **Show only
mistakes** leaves only the rings and dots without a partner.

The scores come from the training code's own `conic.py` and `scoring.py`, so the pairing (one to
one, within 6 pixels, by class when the model has the release's classes) and the numbers are those
of the training report. A class with fewer than 10 marked cells keeps its counts but has its
precision, recall and F1 greyed, because so few cells cannot support them. **Score all tiles**
pools the whole split; its mean F1 over the four inflammatory types is the number to quote (our
detector gives 0.596 on the development split, as the training report does, and 0.597 with
the tuned thresholds). The development
split chose the best training epoch, so its scores run slightly high, and the model learned from
the training split, so its scores are not a fair measure; the page says so beside each score.

The held-out test split is never listed or served: every tile route answers 404 for a test tile.

## Speed

On one 1 × 1 mm region of a colon slide, with an RTX 2080 Ti, KongNet takes 4 to 5.5 seconds
once the card has warmed up: about 2.5 seconds to read and resize the region on the processor
and about 1.5 seconds on the card. Without the start-up preparation, the first runs take 8 to 25
seconds and loading the model adds about 30 seconds; with it, the first count took 5.2 seconds. HoVer-Net takes about 66 seconds,
because it works at twice the resolution, and about 100 seconds to load. On a processor without
a graphics card, KongNet needs about 20 seconds for 0.25 × 0.25 mm. `scripts/benchmark.py`
measures this on your own slide:

```powershell
uv run python scripts/benchmark.py data/<slide> --x 20000 --y 15000 --mm 1.0
```

On the labelled tiles, with the same card, one tile takes a fraction of a second. Scoring all 772
development tiles takes about 5 seconds with our detector and about 20 seconds with KongNet.
HoVer-Net takes about a second per tile, so a whole split takes minutes.

## Tests

```powershell
uv run pytest -q
uv run pytest -q -m slow   # the community adapters with untrained networks, a few minutes
```
