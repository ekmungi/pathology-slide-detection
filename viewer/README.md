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

2. Put each task's images in its own folder under `data/`, such as `data/inflammation/` (and later
   `data/viral-plaques/`). Slides (`.svs`, `.ndpi`, `.tif` and the other OpenSlide formats) and
   ordinary pictures (`.png`, `.jpg`) both work. A picture carries no resolution, so the viewer
   assumes 0.5 µm per pixel; a file `<picture>.json` holding `{"mpp": 0.25}` overrides it. A file
   `<picture>.truth.json` holding the cells pathologists marked makes the picture labelled (see
   "Ground truth" below), and a case file `<picture>.case.json` says which models have seen the
   picture in training (see "Cases and protocols" below).
3. Put each model in its own folder under `models/` (see below).
4. Start it. The simplest way is to double-click `start.bat` in this `viewer` folder in File
   Explorer. A window opens and shows the server's messages, and a browser tab opens at
   `http://127.0.0.1:8000` once the viewer is ready. To stop the viewer, close that window. For a
   desktop shortcut, right-click `start.bat`, choose **Show more options**, then **Send to** and
   **Desktop (create shortcut)**.

   The same from a PowerShell window in this folder:

   ```powershell
   uv run python -m slideviewer
   ```

   The viewer chooses the graphics card or the processor when it starts. After connecting or
   disconnecting the graphics card, close the window and start the viewer again; the first line of
   the window names the device (`device cuda` for the graphics card, `device cpu` for the processor).
   If another program already uses port 8000, the window says so; start it on another port with
   `start.bat --port 8010` and open `http://127.0.0.1:8010`.

   The page: The panel on the right has one tab per task and
   shows the task's images as thumbnails; one click opens an image. Only the image on screen and the
   two opened before it are kept open, so switching back is immediate and a large folder costs no
   memory. Thumbnails are made once and cached in `data/.thumbnails/`.

   **Panes** splits the view into one, two or four panes. Each pane has its own list of the task's
   models; the panes pan and zoom together. Press **Count cells** and every pane counts what is on
   screen with its own model. To count a smaller area, press **Draw region** and drag a rectangle on
   any pane (or hold Shift and drag). Drag the region to move it, or drag its edges and corners to
   resize it; counts made before such a change stay on screen, faded, until Count cells runs again.
   Count cells counts the region while at least 90% of it is on screen, and what is on screen
   otherwise, so zooming in on part of a region and pressing Count cells counts what you see. Delete
   removes the region. A new image opens at the zoom and position of the image before it when the
   two are the same size; an image opened before keeps its own view. The graphics card runs one model at a time, so the
   panes queue; each pane says whether its model is running or waiting, and fills in when its model
   finishes. Each cell is a dot coloured by class, and the card at the bottom of the pane gives the
   count of the model's target cells and their density; a click on the card opens the count per
   class, whose boxes show and hide each class. On a labelled picture the score table has the same
   boxes, which hide a class's dots and its rings together. Each pane keeps its own choice. While
   runs go on, the button reads **Cancel** (Esc does the same).

   **+** above the thumbnails adds images to the open task: choose **Add a folder…** or **Add
   pictures…**, and the server opens the Windows dialog on this computer. The images stay where they
   are and nothing is copied; a folder adds every picture and slide inside it. The list of added
   folders and pictures is kept in `data/.sources.json`, so it survives a restart. A folder or a
   picture that has moved since is skipped.

   **Class colours** at the foot of the panel has a colour picker per class for the models' dots
   and one for the pathologists' rings. The choices are kept in this browser, as are the task, the
   image and the number of panes.

   At start-up the server loads our first model and every community model, and runs each once on a
   blank region, so the first count takes seconds rather than half a minute; the panel shows this
   preparation, and a count asked for meanwhile waits for it.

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

Each `model.json` names its task (`"task": "inflammation"`), and a pane lists only the models of
the active task, so the inflammation models never appear beside the viral-plaque ones. A model
without a task belongs to `inflammation`, and so does an image at the top of `data/`, the layout
from before tasks existed. A task name is also a folder name, so it may hold only lower-case
letters, digits and hyphens. The default line-up of four panes is the pathologists'
marks, our tuned detector, KongNet and HoVer-Net.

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

Besides `"task"`, two more keys are optional. `"count_label"` is the word under the headline
count, such as `"plaques"`; without it the viewer names the count from the target classes
("inflammatory cells", "nuclei"). `"units": "pixels"` is for a task with no physical scale, such
as a photographed well plate: the pane then shows counts only, with no area and no density per
mm², and the page says nothing about a missing resolution. The default is `"micrometres"`, and any
other value marks the model folder as not usable. `"mpp"` is still required with pixel units: a
picture without a resolution file counts as 0.5 µm per pixel, so a model that says `"mpp": 0.5`
gets the picture at its own pixels.

A `detector.py` is Python code, and the viewer runs it with your rights the first time the model
is used. Add only model folders you trust. Weights files are safe on their own, because they are
loaded with `weights_only=True`, and `model.json` may name only files inside its own folder.

## Cases and protocols

The viewer is organised like a radiology worklist. Each image is a case, and a case file beside it
gives its source, its split and which models have seen it in training:

```json
{"source": "dpath", "split": "test", "note": "CoNIC test tile from DigestPath.",
 "seen": {"exp-003-run-001": "not seen", "kongnet-conic": "seen", "hovernet-pannuke": "not seen"}}
```

Each pane shows the case file's word for its model: **Seen in training** (the score is not a fair
test), **May have been seen** (the model's training data is not fully published), or **Not seen in
training**. A model the case file does not name gets no mark. The thumbnail shows the split.

Each task keeps a hanging protocol in `data/<task>/protocol.json`, the layout a case of that task
opens with: the number of panes, the model in each pane (`"truth"` is the pathologists' marks),
whether the marks show on the models' panes, and class colours, which the colours chosen on the
page override:

```json
{"panes": 4, "line_up": ["truth", "exp-003-run-001", "kongnet-conic", "hovernet-pannuke"], "marks": true,
 "colors": {"found": {"lymphocyte": "#22d3ee"}, "marked": {"lymphocyte": "#ffffff"}}}
```

The protocol applies when a case opens for the first time. A case opened again shows what it held
when it was left: the layout, each pane's model, results and hidden classes, the zoom, the region
drawn and the region counted. A model still running when the case was left says so, and **Count
cells** runs it again. The page keeps the last twelve cases this way until it is reloaded.

## Ground truth on labelled pictures

A labelled picture has a file `<picture>.truth.json` beside it: `{"note": "...", "cells": [{"x":
..., "y": ..., "cls": "lymphocyte"}, ...]}`, with the centres in picture pixels and the classes of
the CoNIC release. Its thumbnail is tagged **marked**. `scripts/export_tiles.py` copies CoNIC
tiles into a task folder this way, with a case file each, choosing the tiles with the most
inflammatory cells. The demonstration uses the held-out test split; KongNet trained on every CoNIC
tile, so on these tiles only our detector is a fair test:

```powershell
uv run python scripts/export_tiles.py --split test --count 24 --out data/inflammation
```

On a labelled picture the first pane can show **Pathologists' marks**: one ring per marked cell,
drawn at the 3 µm pairing distance, and the count of marked cells per class. A model's pane runs
the whole picture in one pass, as the training evaluation does, then keeps the cells inside the
region. Its card gives how many marked cells the model found and how many it found that no
pathologist marked; a click opens precision, recall and F1 per class. **Show the marks on the
models' panes** adds the rings to every pane, and **Show only mistakes** leaves only the rings and
dots without a partner. On an image without marks, a pane set to the marks shows a model instead.

The scores come from the training code's own `conic.py` and `scoring.py`, so the pairing (one to
one, within 6 pixels, by class when the model has the release's classes) and the numbers are those
of the training report. A class with fewer than 10 marked cells keeps its counts but has its
precision, recall and F1 greyed, because so few cells cannot support them. When the CoNIC release
is on this computer (the training code's data folder, or the folder that `--conic` names), a
model's card offers **Score all 772 development tiles**, which pools the whole split; its mean F1 over the four inflammatory types is the number to quote (our
detector gives 0.596 on the development split, as the training report does, and 0.597 with
the tuned thresholds). The development
split chose the best training epoch, so its scores run slightly high, and the model learned from
the training split, so its scores are not a fair measure; the page says so beside each score.

The server's own tile routes never list or serve the test split: every tile route answers 404 for
a test tile. Test tiles reach the viewer only as pictures that the export script copied on
purpose, and no tuning decision may be based on them.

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
