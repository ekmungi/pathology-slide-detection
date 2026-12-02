# Pathology Slide Detection

A research prototype of a tool that an expert teaches to find and count objects in
microscope and laboratory images.

## What it does

The application has two modes.

- **Teaching mode.** An expert marks a kind of object on a small number of images. A detector
  that was already trained on other images is then trained further on those marks.
- **Inference mode.** The detector marks and counts that kind of object on each new image, and
  the expert confirms or rejects each finding.

A model taught this way supports rapid prototyping. It is not validated for diagnostic,
regulated or commercial use.

## Targets, in order

1. Inflammatory cells in stained tissue images
2. Viral plaques in well plates
3. Bacterial colonies on agar plates
4. Virus particles in electron microscope images
5. Rat toxicology tissue

## Compute

Training runs on Google Colab. Inference is meant to run on a laptop with one consumer
graphics card.

## Data and licences

The project uses public datasets only. Several of them are licensed for non-commercial
research, so this repository is for research and learning and holds no data, model weights
or images. Each dataset's licence is recorded before the dataset is used.

## Status

Early research stage. No code yet.
