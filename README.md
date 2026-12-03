# Pathology Slide Detection

A research prototype for finding and counting specific objects in pathology images, such as
inflammatory cells in a stained tissue slide. It has two parts. The main one is the model: a
detector trained on public datasets until it matches the best results published on the same
data. The second is a clean application that loads the trained model, lets the user select a
region of a slide, and shows the objects found there and their count.

## The model

The first step is to find the best published results on each dataset, and those numbers
become the target. Accuracy alone says little when the objects are small and rare, so the
detector is judged by sensitivity (the share of real objects it finds), precision (the share
of its detections that are real) and the other measures the published work reports. Every
training run is recorded, so each result can be traced back to its data, code and settings.

A model can be trained for any kind of object an expert recognises, and the same application
loads it.

## The application

It opens an image of any size, up to a whole slide, in a viewer that zooms and pans. The user
picks a region and runs the detector on it. Each detected object is marked, and the count
appears beside the region.

The prototype is for research. It is not validated for diagnostic, regulated or commercial use.

## Targets, in order

1. Inflammatory cells in stained tissue images
2. Viral plaques in well plates
3. Bacterial colonies on agar plates
4. Virus particles in electron microscope images
5. Rat toxicology tissue

## Compute

Training runs on Google Colab. The application runs on a laptop with one consumer graphics
card.

## Data and licences

The project uses public datasets only. Several of them are licensed for non-commercial
research, so this repository is for research and learning and holds no data, model weights
or images. Each dataset's licence is recorded before the dataset is used.

## Running the viewer

The viewer is a small web app that runs on your own computer. A Python server reads the slide
tile by tile and runs the model; the browser shows the slide with OpenSeadragon.

1. Install [uv](https://docs.astral.sh/uv/), then, in this folder:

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

The `data/` and `models/` folders are ignored by git, so no image or weights file is committed.

### Models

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

### Speed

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

### Tests

```powershell
uv run pytest -q
uv run pytest -q -m slow   # the community adapters with untrained networks, a few minutes
```

## Status

Early research stage. The viewer runs; the detector is being trained.
