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

The application lives in the [`viewer`](viewer/README.md) folder, with its own project file,
so its packages stay apart from the training code's. Its README explains how to install and
start it, which community models it runs, and how a model folder from a training run plugs in.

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

| Used here | Licence | Note |
|---|---|---|
| Lizard and CoNIC 2022 data | CC BY-NC-SA 4.0 | Non-commercial research only; anything derived is shared under the same terms. Downloaded at run time, never stored here |
| VACVPlaque (De et al., Scientific Data 2025; doi 10.14278/rodare.3003) | CC BY 4.0 | Attribution required. Downloaded at run time from RODARE and checked by MD5, never stored here |
| ResNet-34 encoder code (torchvision) | BSD 3-Clause | |
| ImageNet-pretrained ResNet-34 weights (torchvision) | Research use | Trained on ImageNet, whose terms allow non-commercial research only. Downloaded at run time |
| `tests/reference_tiatoolbox.py` | BSD 3-Clause | A copy of TIAToolbox's pairing function, kept with its notice, used only to test the scoring |

Trained model weights are kept in the artifacts folder, outside this repository, and fall under
the data's CC BY-NC-SA 4.0 terms.

## How results are judged, and the card of an experiment

`measures.toml` lists how a result is judged for three of the tasks: inflammatory cells, viral plaques and virus
particles. It is a draft that the owner has not confirmed yet, and it says so. The bacterial colonies are left out,
because their acceptance numbers are not decided.

Each experiment folder in the artifacts folder holds a `card.json` that says which question the experiment answers and
whether it is still open. `train.py` and `plaques/train.py` read the card before they load any data and refuse a run
whose experiment has no open card. A smoke run in `scratch/` needs none. A Colab machine without the mounted Drive has
no card either, so copy the experiment's `card.json` into its folder there before the run starts.

| File | What it does |
|---|---|
| `rungate.py`, `expcard.py`, `afterwards.py`, `measures.py` | The check before a run, and the rules of the card and of the measures file |
| `runformat.py`, `rundata.py`, `runstart.py`, `runanswers.py`, `runmaps.py`, `runtruths.py` | The template's format for a run folder. The two trainings here still write their older format |
| `splitting.py`, `splitfolder.py`, `splitreport.py`, `checks.py` | The template's data split, for the next dataset. The splits of the trained models stay as they are |
| `run_eval.py`, `evalrun.py`, `intervals.py`, `stopping.py` | The template's test script, its intervals and its rule for ending a training. `run_eval.py` needs functions that this project's `evaluation.py` does not have yet |

## The first detector: inflammatory cells in CoNIC

The first model finds and classifies nuclei in the CoNIC 2022 patches (4,981 patches of 256 x 256
pixels at 0.5 micrometres per pixel, drawn from the Lizard colon dataset). It is trained on all six
Lizard classes, and its headline score is the mean F1 of the four inflammatory classes: lymphocyte,
plasma cell, neutrophil and eosinophil.

**Scoring.** A detection counts as correct when it pairs with a labelled nucleus of the same class
within 6 pixels (3 micrometres). Pairing is one to one, as in TIAToolbox's `pair_coordinates`, and
true positives, false positives and misses are pooled over all patches before F1 is computed. The
target is KongNet (arXiv:2510.23559), whose four-class mean F1 under this rule is 0.601; StarDist
scores 0.570. Intervals come from a bootstrap over whole source images.

**Splits.** Each patch goes to training, development or held-out test, grouped by source image
so that no image contributes to two splits, and stratified by cohort (70/15/15, seed 0). The split
is rebuilt from the patch names on every run and checked against a recorded fingerprint, so every
run uses the same one. All tuning uses the development split. The test split is read once, at the end.

**Model.** A U-Net with an ImageNet ResNet-34 encoder predicts one centre map per class. Training
targets are small disks at each labelled centre; the loss is Dice plus focal loss; patches are drawn
with class-balanced sampling, with replacement; augmentation is flips, quarter turns and stain
jitter, drawn afresh for each draw, so a patch drawn twice in one epoch almost always looks
different (about 10 of an epoch's 3,431 draws still repeat a picture exactly).
Detections are the peaks of each map above 0.5.

### Files

| File | What it does |
|---|---|
| `conic.py` | Downloads the release, builds the splits, extracts nucleus centres and renders training targets |
| `scoring.py` | The scoring rule: pairing, pooled F1, count R squared and bootstrap intervals |
| `baseline.py` | The floor: haematoxylin peaks, every peak called a lymphocyte |
| `models.py`, `losses.py`, `sampler.py`, `augment.py`, `decode.py` | The detector and its training parts |
| `trainer.py`, `train.py` | The training loop with exact resume, and the command-line run used on Colab |
| `evaluation.py` | Scores a model on a split and exports it with a `model.json` for the application |
| `tune_decode.py` | Sweeps the detection threshold and peak spacing on the development split and writes a tuned `model.json` with one threshold per class |
| `specs/` | One specification per experiment: question, data, training settings and budget |

### Running it

```
pip install -e ".[local]"
pytest
python baseline.py
python train.py --spec specs/exp-002_slim-kongnet.toml --exp exp-002 --run-id run-001
```

Everything that is not code lives in one artifacts folder outside the repository, which holds
`data/`, `experiments/`, `exports/` and `scratch/`. Each dataset is a folder under `data/` with a
`source.md` recording where it came from, its licence and a checksum for every file; a run checks
every file against that note before it reads it. The CoNIC release (CC BY-NC-SA 4.0) is published as
one public Google Drive folder rather than one address per file, so its note carries that folder's
link and says that the project's own fetch function follows it: `conic.fetch_conic` refills the
dataset with gdown on a machine whose copy is empty, and a machine that already has the files reads
those instead of downloading them again. A run writes metrics, checkpoints, the best model
and a `DONE` marker to `experiments/cells/exp-NNN/run-NNN`, and its packaged model to
`exports/cells/models/cells-exp-NNN-run-NNN`. A run started again with the same run id resumes from
its newest checkpoint.

## The second detector: viral plaques in VACVPlaque

The second model finds and counts plaques in VACVPlaque, 211 phone photographs (3264 x 2448
pixels) of vaccinia-virus plaque assays in 6-well plates, with an outline for every plaque and every
well. A plaque is a clear patch where the virus has killed the cell layer; counting them gives the
virus titre.

**Scoring.** The headline score is the dataset paper's: per photo, AP(τ) = TP / (TP + FP + FN),
where a predicted outline matches a true one one-to-one when their intersection over union is at
least τ, averaged over photos. The paper's best plaque model, StarDist, scores 0.730 at τ = 0.1 and
0.538 at τ = 0.5. Two further scores describe counting: the per-well count error (mean absolute
error, ratio and correlation, with the true wells), and centre precision, recall and F1, where a
predicted centre counts when it lies within 10 photo pixels of a true plaque's centre.

**Splits.** The paper's 21 test photos are the held-out test. The paper's other photos include
several pairs taken of the same plate seconds apart, some across its holdouts, so photos of one
plate are grouped (by shooting time and per-well counts) and a plate never reaches two splits:
98 training photos, 36 development photos (the paper's validation photos), and 56 photos left out
because they show a test or development plate. The split is committed in `plaques/split.tsv` and
checked against its fingerprint on every run. The test photos are read once, by `plaques/report.py`.

**Model.** The rung-1 U-Net with three output maps: plaque centres (small disks, as for nuclei),
plaque area and well area. It sees each photo at half size, trained on 512-pixel crops with flips,
quarter turns and brightness, contrast and gamma jitter. Plaques are the peaks of the centre map;
each plaque's outline is the part of the area map nearest to its peak; wells are the large patches
of the well map. The peak threshold and spacing are chosen on the development photos.

| File | What it does |
|---|---|
| `plaques/vacv.py` | Downloads and checks the release, reads a photo and prepares it at the working scale |
| `plaques/splits.py`, `plaques/make_split.py`, `plaques/split.tsv` | The plate-grouped split and its fingerprint |
| `plaques/patches.py` | Training crops and their targets |
| `plaques/detector.py` | The network and its decoding; copied into the model folder as the viewer's adapter |
| `plaques/metrics.py`, `plaques/evaluate.py` | The paper's AP and IoU_R, centre F1 and per-well count errors |
| `plaques/train.py`, `plaques/export.py` | The training run (started through `train.py`) and the model folder for the viewer |
| `plaques/report.py` | Scores a model folder once on the held-out test photos, at half and at full resolution |
| `plaques/export_cases.py` | Copies photos into a viewer task folder with their case files (and, optionally, their true plaque centres) |

```
python train.py --spec specs/plaques-exp-001_centre-area-unet.toml --exp plaques/exp-001 --run-id run-001
python -m plaques.report --model <artifacts>/exports/plaques/models/plaques-exp-001-run-001
python -m plaques.export_cases --split test --out viewer/data/viral-plaques
```

The model folder declares `"task": "viral-plaques"`, `"units": "pixels"` and `"count_label":
"plaques"`, so the viewer lists it under the plaque task and shows counts without areas.

## Status

The scoring pipeline and the baseline run on the development split. The baseline's four-class
mean F1 is 0.078 (lymphocyte F1 0.31); it is the floor the trained detector must clear.

The detector was first trained three times, with seeds 0, 1 and 2 (100 epochs each, about 70
minutes on one Colab T4). Those runs gave a patch drawn several times in one epoch the same flip,
turn and stain each time, so about 43% of each epoch's draws were exact repeats. That share is now
about 0.3%, and the detector has been trained again with the same three seeds. On the development
split (mean ± standard deviation across the seeds):

| Four-class mean F1 | Before the fix | After the fix |
|---|---|---|
| Best epoch | 0.593 ± 0.004 | 0.604 ± 0.002 |
| Mean of epochs 50 to 100 | 0.582 ± 0.005 | 0.588 ± 0.006 |
| Last epoch | 0.584 ± 0.002 | 0.582 ± 0.007 |

Every run after the fix peaks above every run before it, but the late average rises by about one
seed spread and the last epoch not at all. The fix therefore stays, as correct behaviour, with no
claim that it raises the score: it makes the detector reach its level sooner, and with a constant
learning rate every run drifts back to about 0.58 by epoch 100. At the best epoch the fixed runs
score 0.729 for lymphocytes, 0.559 for plasma cells, 0.508 for neutrophils and 0.621 for
eosinophils. KongNet reports 0.601 on CoNIC's private test set, so the comparison is approximate:
the best epoch was chosen on the development split, and the held-out test split has not been
scored. Plasma cells hold almost the whole gap to KongNet, whose plasma F1 is 0.596, so they are
the next thing to improve, after a learning rate that falls over training is tried as a way to
hold the peak.

The plaque detector has been trained once (seed 0, 60 epochs, 52 minutes on one Colab T4). Its
held-out test photos, the paper's 21, were read once, at full resolution:

| Plaques, 21 test photos | This model | StarDist (paper) |
|---|---|---|
| AP at IoU 0.1 | 0.789 | 0.730 |
| AP at IoU 0.5 | 0.647 | 0.538 |
| IoU_R at 0.1 / 0.5 | 0.573 / 0.535 | 0.494 / 0.444 |
| Centre F1 within 10 pixels (precision, recall) | 0.797 (0.871, 0.734) | not reported |
| Per-well count: mean absolute error, median, Pearson | 16.5, 2.0, 0.946 (126 wells) | not reported |
| Wells, AP at IoU 0.5 | 1.000 | 1.000 |

The model was trained on 98 photos, because twins of test and development plates were left out,
and the StarDist figures are one published run. The model under-counts the densest plates by up
to a third, where touching plaques merge into one peak, so dense plates are the next thing to
improve.

The viewer runs on a laptop with one graphics card. It runs the community models KongNet and
HoVer-Net, and it opens a trained detector's model folder without code changes.
