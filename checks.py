"""Logic checks: the whole-unit check of the split at stage 2, and the checks of stage 4 that show training is correct
and not only that it ran without a crash.

Reads: only what the caller passes in: a split folder, a model or a function that builds one, a data loader of
training images, or the history that trainer.fit returns. The split's part files are read with
splitfolder.read_part, which holds item ids and units and no image.
Writes or returns: one CheckResult per check, with its name, whether it passed and a sentence saying what was
measured; all_passed and format_results summarise a list of them. Nothing is saved.
Used by: notebooks/01_helpers.ipynb (the whole-unit check of the split), notebooks/02_pipeline.ipynb (the same
check, and the checks before and after training) and tests/test_checks.py.
"""
import dataclasses
import math

import torch
import torch.nn.functional as F

import splitfolder
import splitting


@dataclasses.dataclass(frozen=True)
class CheckResult:
    """The outcome of one check: its name, whether it passed, and a sentence saying what was measured."""

    name: str
    ok: bool
    detail: str


def check_initial_loss(model, loader, n_classes, device, tolerance=0.5):
    """An untrained classifier should score about ln(n_classes) on its first batch (2.30 for 10 classes)."""
    x, y = next(iter(loader))
    model.eval()
    with torch.no_grad():
        loss = F.cross_entropy(model(x.to(device)), y.to(device)).item()
    model.train()
    expected = math.log(n_classes)  # the loss of a model that gives every class the same chance
    return CheckResult("initial loss", abs(loss - expected) <= tolerance,
                       f"first-batch loss {loss:.3f}, expected about {expected:.3f}")


def check_overfit_batch(model_factory, loader, device, steps=80, lr=1e-3, target=0.05):
    """A fresh model trained repeatedly on one batch should drive its loss to almost zero; if not, the loop or data is broken."""
    # 1. Take one batch and a fresh model, so the caller's model stays untrained
    x, y = next(iter(loader))
    x, y = x.to(device), y.to(device)
    model = model_factory().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # 2. Train on that same batch again and again
    loss = None
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
    # 3. Compare the last loss with the target
    return CheckResult("overfit one batch", loss.item() < target,
                       f"loss after {steps} steps on one batch: {loss.item():.4f} (target below {target})")


def check_whole_units(split_dir):
    """Every unit of the split sits whole in one part, and no item is in two parts: the check that prints PASS.

    `split_dir` is the split folder. Each part file is read with splitfolder.read_part, which refuses a part file whose
    checksum differs from split.json. An item without a unit is a unit of its own, as when the units of MNIST cannot
    be identified. The detail gives counts only, never a unit or an item.
    """
    parts_of_unit, parts_of_item = {}, {}
    for part in splitting.PARTS:
        for row in splitfolder.read_part(split_dir, part):
            unit = ("unit", row.unit) if row.unit is not None else ("item", row.id)
            parts_of_unit.setdefault(unit, set()).add(part)
            parts_of_item.setdefault(row.id, set()).add(part)
    broken_units = sum(1 for parts in parts_of_unit.values() if len(parts) > 1)
    broken_items = sum(1 for parts in parts_of_item.values() if len(parts) > 1)
    return CheckResult("every unit in one part", not broken_units and not broken_items,
                       f"{len(parts_of_unit)} units in {len(splitting.PARTS)} parts; {broken_units} units and "
                       f"{broken_items} items are in more than one part")


def check_loss_decreases(history, min_drop=0.2):
    """The mean of the last tenth of the step losses should be at least `min_drop` below the mean of the first tenth."""
    losses = history["step_loss"]
    tenth = max(1, len(losses) // 10)  # at least one step, for a very short run
    first, last = sum(losses[:tenth]) / tenth, sum(losses[-tenth:]) / tenth
    return CheckResult("loss decreases", first - last >= min_drop, f"mean loss {first:.3f} at the start, {last:.3f} at the end")


def check_finite(history):
    """Every recorded loss and accuracy must be a finite number."""
    values = [v for series in history.values() for v in series]
    bad = sum(1 for v in values if not math.isfinite(v))
    return CheckResult("no NaN or infinity", bad == 0, f"{bad} of {len(values)} recorded values are not finite")


def check_above_chance(history, n_classes, margin=0.2):
    """The last validation accuracy should beat random guessing by at least `margin`."""
    accuracy = history["val_acc"][-1]
    chance = 1.0 / n_classes
    return CheckResult("validation above chance", accuracy >= chance + margin,
                       f"validation accuracy {accuracy:.3f}, chance is {chance:.3f}")


def all_passed(results):
    """True when every CheckResult in `results` passed."""
    return all(result.ok for result in results)


def format_results(results):
    """Returns one line per check, with PASS or FAIL, for printing in a notebook or a log."""
    return "\n".join(f"{'PASS' if r.ok else 'FAIL'}  {r.name}: {r.detail}" for r in results)
