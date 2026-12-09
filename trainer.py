"""The one training loop shared by the notebooks and train.py, with exact resume and callbacks for checkpoints,
heartbeats and development scores.

Each epoch draws its patch order from the class-balanced weights with a generator fixed by (seed, epoch), so a run
resumed from a checkpoint trains on the same batches in the same order. The learning rate follows a cosine curve
computed from the step number alone, so nothing about the schedule needs saving.

Reads: the model, optimizer, training dataset, settings and callbacks passed to fit, and a TrainState when resuming.
Writes or returns: the trained model (changed in place), the history, the final TrainState and whether the run stopped
early; the callbacks write checkpoints, the heartbeat and the scores.
Used by: train.py, callbacks.py (TrainState and Callback), and tests/test_trainer.py.
"""
import dataclasses
import math
import time

import torch
from torch.utils.data import DataLoader, Subset

import sampler


@dataclasses.dataclass(frozen=True)
class TrainState:
    """Where training stands: the global step, the epoch counted from 0, and the batches already done in that epoch."""

    step: int = 0
    epoch: int = 0
    batch_in_epoch: int = 0


class Callback:
    """Base class for hooks; override the ones you need. Each hook receives the current TrainState."""

    def on_step(self, state, loss, model, optimizer):
        """Called after every optimizer step with the training loss of that step."""

    def on_epoch_end(self, state, metrics, model, optimizer):
        """Called after every epoch with a dict holding train_loss and, on scoring epochs, the development scores."""


def cosine_lr(base_lr, step, total_steps, warmup=100):
    """Returns the learning rate at `step`: a linear warm-up, then a cosine fall to 1% of base_lr at total_steps."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return base_lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress)))


def epoch_positions(n_items, weights, seed, epoch):
    """Returns the order of dataset positions for one epoch: drawn from `weights` when given, else a shuffle."""
    if weights is not None:
        return sampler.epoch_order(weights, n_items, seed, epoch)
    return torch.randperm(n_items, generator=torch.Generator().manual_seed(seed + epoch)).tolist()


def fit(model, optimizer, train_set, loss_fn, epochs, batch_size, device, seed=0, state=None, callbacks=(),
        weights=None, base_lr=1e-3, score_fn=None, score_every=1, max_steps=0, num_workers=0, amp=False, scaler=None):
    """Trains model up to `epochs` epochs, from `state` when resuming; returns (history, final state, stopped_early).

    Args:
        loss_fn: maps (logits, targets) to a scalar loss.
        weights: one sampling weight per draw position (class-balanced sampling), or None for a plain shuffle. A
            dataset that serves position p + len(train_set) as item p with other augmentation may give several
            positions per item (conic.ConicPatches.draw_weights); otherwise give one weight per item.
        score_fn: maps the model to a dict of development scores; called every `score_every` epochs and at the end.
        max_steps: stop after this global step (0 = no limit); used by smoke tests.
        amp: use mixed precision on a CUDA device, which roughly doubles the speed on a T4.
        scaler: the GradScaler to use, so the caller can checkpoint it; made here when None.
    """
    # 1. Start from the given state, or from step 0
    state = state or TrainState()
    steps_per_epoch = len(train_set) // batch_size
    total_steps = steps_per_epoch * epochs
    use_amp = amp and device.type == "cuda"
    scaler = scaler if scaler is not None else torch.amp.GradScaler("cuda", enabled=use_amp)
    history = {"step_loss": [], "epochs": []}
    stopped_early = False
    while state.epoch < epochs and not stopped_early:
        # 2. Fix this epoch's order and skip the batches already trained before a checkpoint
        if hasattr(train_set, "epoch"):
            train_set.epoch = state.epoch  # the dataset's augmentation draws depend on the epoch
        order = epoch_positions(len(train_set), weights, seed, state.epoch)[state.batch_in_epoch * batch_size:]
        loader = DataLoader(Subset(train_set, order), batch_size=batch_size, shuffle=False, drop_last=True,
                            num_workers=num_workers, pin_memory=device.type == "cuda")
        model.train()
        epoch_losses, started = [], time.time()
        for index, (x, y) in enumerate(loader, start=state.batch_in_epoch):
            # 3. One optimizer step at the learning rate the schedule gives for this step
            for group in optimizer.param_groups:
                group["lr"] = cosine_lr(base_lr, state.step, total_steps)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            state = dataclasses.replace(state, step=state.step + 1, batch_in_epoch=index + 1)
            history["step_loss"].append(loss.item())
            epoch_losses.append(history["step_loss"][-1])
            # 4. Let the callbacks act on the step: a checkpoint, a heartbeat
            for callback in callbacks:
                callback.on_step(state, history["step_loss"][-1], model, optimizer)
            if max_steps and state.step >= max_steps:
                stopped_early = True
                break
        if stopped_early:
            break
        # 5. At the end of the epoch, record the mean loss and, on scoring epochs, the development scores
        state = dataclasses.replace(state, epoch=state.epoch + 1, batch_in_epoch=0)
        metrics = {"train_loss": sum(epoch_losses) / max(1, len(epoch_losses)), "epoch_seconds": time.time() - started}
        if score_fn is not None and (state.epoch % score_every == 0 or state.epoch == epochs):
            metrics.update(score_fn(model))
        history["epochs"].append(metrics)
        for callback in callbacks:
            callback.on_epoch_end(state, metrics, model, optimizer)
    return history, state, stopped_early
