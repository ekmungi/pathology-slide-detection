# Changelog

All notable changes to the slide viewer. The version is in `pyproject.toml`.

## 0.3.0 (4 December 2026)

### Added

- The drawn region can be moved by dragging it and resized by dragging its edges and corners. Counts
  made before such a change stay on screen, faded, until Count cells runs again. Delete removes it.
- A plus button above the thumbnails adds a folder or pictures to the open task through the Windows
  dialog. The images are listed where they are, without copying, and the list survives a restart.
- `start.bat` starts the viewer with a double-click.

### Changed

- Count cells counts the region while at least 90% of it is on screen, and what is on screen
  otherwise. The "Use visible area" button is gone.
- A new image opens at the zoom and position of the image before it when both are the same size.
- The panel shows how many images the open task has.

### Fixed

- Panning and zooming stay smoother with many cells on screen: each pane draws its dots once per
  frame instead of twice, skips the redraw when only new tiles arrived, and draws each class's dots
  as one path, which halves the drawing time with 20,000 cells.

## 0.2.0 (3 December 2026)

### Added

- Tasks: one image folder per task under `data/`. Each `model.json` names its task, and a pane
  lists only the open task's models. A panel on the right shows the task's images as thumbnails.
- Split view of one, two or four panes that pan and zoom together. One region is counted by every
  pane's model, and the runs queue on the graphics card instead of cancelling each other.
- Case files beside each picture (source, split, and whether each model has seen the picture in
  training) and a hanging protocol per task (panes, model per pane, marks shown, colours).
- Each case keeps its view while the page is open: layout, models, results, hidden classes, zoom
  and regions. `snapshot()` holds the viewer's whole state in one place.
- A class filter on every pane that hides a class's dots and rings.
- Colour pickers per class for the models' dots and the pathologists' rings, kept in the browser.
- Optional `model.json` keys: `count_label`, and `units: "pixels"` for a task with no physical scale.
- `scripts/export_tiles.py --split dev|test` exports CoNIC tiles as pictures with marks and case files.

### Changed

- Only the image on screen is opened; the last three opened stay open, and thumbnails are cached
  on disk.
- Start-up warming loads only the inflammation line-up and never cancels a count.
- Images at the top of `data/` join the inflammation task.
- Each model's description shows as the model list's tooltip and in the pane's card.

### Fixed

- One unreadable marks file no longer breaks the listing of its task.
- A task with a few hundred images lists in seconds instead of minutes.
- Two thumbnails made at the same moment no longer collide on Windows.
- Quick clicks on images or tasks no longer damage the case left or open the wrong image.

## 0.1.0

- First version: open a slide or a picture, select a region, run a cell detector (our detector,
  KongNet, HoVer-Net or a classical nucleus finder) and see each cell as a dot by class, with
  counts per class and per mm².
- Scores against the pathologists' marks on CoNIC development tiles, and a warm start-up.
