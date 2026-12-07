"""Tests for trainer.py and train.py: a tiny run writes every file, resume is exact, the schedule and arguments behave."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import runlib  # noqa: E402
import train  # noqa: E402
import trainer  # noqa: E402


def synthetic_patches(n=8, size=64, seed=0):
    """Returns (images, centres, names): pale images with one dark nucleus of each of the six classes at random places.

    Every patch holds every class, so no class is absent from the development patches; an absent class has an
    undefined F1 that makes the mean undefined too, as it does in the published scoring.
    """
    rng = np.random.default_rng(seed)
    images = np.full((n, size, size, 3), 220, dtype=np.uint8)
    centres, names = [], []
    for i in range(n):
        points = np.column_stack([rng.integers(6, size - 6, (6, 2)), np.arange(6)]).astype(np.float32)
        for y, x, _ in points:
            images[i, int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3] = (80, 40, 120)  # a purple nucleus
        centres.append(points)
        names.append(f"crag_{i // 2}-{i:04d}")
    return images, centres, names


def tiny_args(tmp_path, *extra):
    """Returns parsed arguments for a CPU run of a few steps writing into tmp_path."""
    return train.parse_args(["--artifact-root", str(tmp_path), "--exp", "scratch", "--run-id", "smoke-001",
                             "--epochs", "2", "--batch-size", "2", "--pretrained", "false", "--num-workers", "0",
                             "--amp", "false", "--score-every", "1", "--bootstrap", "20", "--checkpoint-every", "2",
                             *extra])


def test_tiny_run_writes_scores_model_and_done(tmp_path):
    images, centres, names = synthetic_patches()
    metrics = train.run(tiny_args(tmp_path), images, centres, names, list(range(6)), [6, 7], say=lambda m: None)
    run_dir = tmp_path / "scratch" / "cells" / "smoke-001"
    for name in ("metrics.json", "DONE", "best.pt", "best.json", "heartbeat.json", "model/weights.pt", "model/model.json"):
        assert (run_dir / name).is_file(), name
    saved = json.loads((run_dir / "metrics.json").read_text())
    assert "dev_lymphocyte_f1" in saved and "dev_lymphocyte_f1_low" in saved
    assert metrics["epochs_completed"] == 2
    assert json.loads((run_dir / "model" / "model.json").read_text())["mpp"] == 0.5


def test_resumed_run_ends_with_the_same_weights(tmp_path):
    images, centres, names = synthetic_patches()
    straight = tiny_args(tmp_path / "a", "--max-steps", "4", "--epochs", "1")
    train.run(straight, images, centres, names, list(range(8)), [0], say=lambda m: None)
    first = tiny_args(tmp_path / "b", "--max-steps", "2", "--epochs", "1")
    train.run(first, images, centres, names, list(range(8)), [0], say=lambda m: None)
    (tmp_path / "b" / "scratch" / "cells" / "smoke-001" / "DONE").unlink()
    resumed = tiny_args(tmp_path / "b", "--max-steps", "4", "--epochs", "1")
    train.run(resumed, images, centres, names, list(range(8)), [0], say=lambda m: None)
    a = torch.load(runlib.checkpoint_path(tmp_path / "a" / "scratch" / "cells" / "smoke-001" / "checkpoints", 4), weights_only=True)
    b = torch.load(runlib.checkpoint_path(tmp_path / "b" / "scratch" / "cells" / "smoke-001" / "checkpoints", 4), weights_only=True)
    for key in a["model"]:
        assert torch.allclose(a["model"][key].float(), b["model"][key].float(), atol=1e-6), key


def test_cosine_schedule_warms_up_then_falls():
    assert trainer.cosine_lr(1e-3, 0, 1000) < trainer.cosine_lr(1e-3, 99, 1000) == pytest.approx(1e-3)
    assert trainer.cosine_lr(1e-3, 1000, 1000) == pytest.approx(1e-5)


def test_spec_values_become_defaults_and_unknown_keys_are_refused(tmp_path):
    spec = tmp_path / "spec.toml"
    spec.write_text("[train]\nepochs = 7\nbatch-size = 4\namp = false\n")
    args = train.parse_args(["--spec", str(spec)])
    assert (args.epochs, args.batch_size, args.amp) == (7, 4, False)
    assert train.parse_args(["--spec", str(spec), "--epochs", "3"]).epochs == 3
    spec.write_text("[train]\nepochz = 7\n")
    with pytest.raises(SystemExit):
        train.parse_args(["--spec", str(spec)])


def test_a_finished_run_is_not_trained_again(tmp_path):
    images, centres, names = synthetic_patches()
    first = train.run(tiny_args(tmp_path, "--max-steps", "2", "--epochs", "1"), images, centres, names,
                      list(range(8)), [0], say=lambda m: None)
    lines = []
    again = train.run(tiny_args(tmp_path, "--max-steps", "2", "--epochs", "1"), images, centres, names,
                      list(range(8)), [0], say=lines.append)
    assert again["steps"] == first["steps"] == 2
    assert "already finished" in lines[0]


def test_a_run_stopped_by_max_steps_continues_with_a_higher_limit(tmp_path):
    images, centres, names = synthetic_patches()
    train.run(tiny_args(tmp_path, "--max-steps", "2", "--epochs", "1"), images, centres, names,
              list(range(8)), [0], say=lambda m: None)
    lines = []
    more = train.run(tiny_args(tmp_path, "--max-steps", "4", "--epochs", "1"), images, centres, names,
                     list(range(8)), [0], say=lines.append)
    assert more["steps"] == 4 and more["resumed_from"] == runlib.checkpoint_path("x", 2).name
    assert lines[0].startswith("continuing")


def test_the_loss_scale_survives_a_checkpoint(tmp_path):
    import callbacks
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    scaler.scale(torch.tensor(1.0))  # the scale exists only once the scaler has been used
    scaler.update(512.0)  # as if overflows had halved the scale
    path = callbacks.CheckpointCallback(tmp_path, every=1, keep=1, scaler=scaler).save(trainer.TrainState(1, 0, 1),
                                                                                      model, optimizer)
    restored = torch.amp.GradScaler("cpu")
    callbacks.CheckpointCallback.load(path, model, optimizer, torch.device("cpu"), restored)
    assert restored.get_scale() == 512.0
