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
   **Select region** and drag a rectangle (or hold Shift and drag), or use the visible area, then
   press **Run**. Each cell is marked by a dot coloured by class, and the panel shows the count per
   class and per mm². Pressing **Run** again cancels the run in progress.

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
centre maps with the training code's own rule, so it counts what the evaluation counted.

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

## Speed

On one 1 × 1 mm region of a colon slide, with an RTX 2080 Ti, KongNet takes 4 to 5.5 seconds
once the card has warmed up: about 2.5 seconds to read and resize the region on the processor
and about 1.5 seconds on the card. The first runs after starting or after a pause take 8 to 25
seconds, and loading the model adds about 30 seconds once. HoVer-Net takes about 66 seconds,
because it works at twice the resolution, and about 100 seconds to load. On a processor without
a graphics card, KongNet needs about 20 seconds for 0.25 × 0.25 mm. `scripts/benchmark.py`
measures this on your own slide:

```powershell
uv run python scripts/benchmark.py data/<slide> --x 20000 --y 15000 --mm 1.0
```

## Tests

```powershell
uv run pytest -q
uv run pytest -q -m slow   # the community adapters with untrained networks, a few minutes
```
