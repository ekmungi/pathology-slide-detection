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

## Status

Early research stage. No code yet.
