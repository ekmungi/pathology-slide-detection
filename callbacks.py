"""Callbacks for the shared training loop: rolling checkpoints with exact resume, and a heartbeat file for observers.

Reads: the training state, loss, model and optimizer that trainer.fit hands to each callback, and on resume a
checkpoint file from the run folder.
Writes or returns: checkpoint files in the run folder's checkpoints/ (the newest two kept), and heartbeat.json,
which `colabtool run-status` reads to show a run's progress.
Used by: train.py, and tests/test_callbacks.py and test_trainer.py.
"""
import random
import time

import torch

import runlib
from trainer import Callback, TrainState


class CheckpointCallback(Callback):
    """Saves a checkpoint every `every` steps into run_dir, keeping only the newest `keep`."""

    def __init__(self, run_dir, every=100, keep=2, scaler=None):
        """Takes the run folder, the number of steps between checkpoints, how many checkpoints to keep and, for
        mixed-precision training, the GradScaler whose loss scale must survive a resume."""
        self.run_dir = run_dir
        self.scaler = scaler
        self.every = every
        self.keep = keep
        self.last = None  # file name of the newest checkpoint written by this object

    def on_step(self, state, loss, model, optimizer):
        """Saves a checkpoint when the step number is a multiple of `every`; the loss is not used."""
        if state.step % self.every == 0:
            self.save(state, model, optimizer)

    def save(self, state, model, optimizer):
        """Writes a checkpoint for `state` atomically, prunes old ones and returns the new path."""
        # 1. Write everything an exact resume needs, including both random-number states, to a temporary file
        path = runlib.checkpoint_path(self.run_dir, state.step)
        tmp = path.with_name(path.name + ".tmp")
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "step": state.step, "epoch": state.epoch, "batch_in_epoch": state.batch_in_epoch,
            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            "scaler": self.scaler.state_dict() if self.scaler is not None else {},
        }, tmp)
        # 2. Rename it into place in one move, so a crash mid-write never leaves a half-written checkpoint
        tmp.replace(path)
        # 3. Keep only the newest checkpoints
        runlib.prune_checkpoints(self.run_dir, self.keep)
        self.last = path.name
        return path

    @staticmethod
    def load(path, model, optimizer, device, scaler=None):
        """Restores model, optimizer, random-number and loss-scale state from a checkpoint and returns its TrainState.

        weights_only=True refuses to unpickle arbitrary objects, so a tampered checkpoint cannot run code.
        """
        saved = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())  # the random state must live on the CPU, whatever the device
        if scaler is not None and saved.get("scaler"):
            scaler.load_state_dict(saved["scaler"])  # else the scale restarts high and the first steps after a resume overflow
        return TrainState(saved["step"], saved["epoch"], saved["batch_in_epoch"])


class HeartbeatCallback(Callback):
    """Writes the heartbeat file at most every `every_s` seconds, and once more when finish() is called."""

    def __init__(self, path, every_s=5.0, last_checkpoint=lambda: None, clock=time.time):
        """Takes the heartbeat file's path, the least number of seconds between writes, a function that names the
        newest checkpoint, and the clock to use."""
        self.path = path
        self.every_s = every_s
        self.last_checkpoint = last_checkpoint  # a function returning the newest checkpoint name
        self.clock = clock                      # replaced in tests
        self._last_write = float("-inf")         # minus infinity, so the first step always writes

    def on_step(self, state, loss, model, optimizer):
        """Writes a "running" heartbeat when at least `every_s` seconds have passed since the last one."""
        now = self.clock()
        if now - self._last_write >= self.every_s:
            runlib.write_heartbeat(self.path, state.step, state.epoch, loss, self.last_checkpoint(), "running", now=now)
            self._last_write = now

    def finish(self, state, loss, status="done"):
        """Writes the final heartbeat with status "done" or "failed"."""
        runlib.write_heartbeat(self.path, state.step, state.epoch, loss, self.last_checkpoint(), status, now=self.clock())
