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
| ResNet-34 encoder code (torchvision) | BSD 3-Clause | |
| ImageNet-pretrained ResNet-34 weights (torchvision) | Research use | Trained on ImageNet, whose terms allow non-commercial research only. Downloaded at run time |
| `tests/reference_tiatoolbox.py` | BSD 3-Clause | A copy of TIAToolbox's pairing function, kept with its notice, used only to test the scoring |

Trained model weights are kept in the artifacts folder, outside this repository, and fall under
the data's CC BY-NC-SA 4.0 terms.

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
with class-balanced sampling; augmentation is flips, quarter turns and stain jitter. Detections are
the peaks of each map above 0.5.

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

The first run downloads the CoNIC release (CC BY-NC-SA 4.0) to a cache folder outside the
repository. Run outputs go to an artifacts folder outside the repository: metrics, checkpoints,
the best model and a `DONE` marker. A run started again with the same run id resumes from its
newest checkpoint.

## Status

The scoring pipeline and the baseline run on the development split. The baseline's four-class
mean F1 is 0.078 (lymphocyte F1 0.31); it is the floor the trained detector must clear.

The detector has been trained three times, with seeds 0, 1 and 2 (100 epochs each, about 70
minutes on one Colab T4). On the development split its four-class mean F1 at the best epoch is
0.593, with a standard deviation of 0.004 across the seeds (0.584 at the last epoch). Per class it
scores 0.725 for lymphocytes, 0.546 for plasma cells, 0.501 for neutrophils and 0.600 for
eosinophils. KongNet reports 0.601 on CoNIC's private test set, so the comparison is approximate:
the best epoch was chosen on the development split, and the held-out test split has not been read.
Plasma cells hold almost the whole gap to KongNet, whose plasma F1 is 0.596, so they are the next
thing to improve.

The viewer runs on a laptop with one graphics card. It runs the community models KongNet and
HoVer-Net, and it opens a trained detector's model folder without code changes.
