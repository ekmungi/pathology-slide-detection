"""The viral-plaques task: a plaque and well detector for photos of plaque-assay plates, trained on VACVPlaque.

It reuses the shared U-Net, loss, training loop, checkpoints and run helpers of the repository root, and keeps its own
data, split, scoring, training script and export here, so the inflammation code paths stay as they are.
"""
