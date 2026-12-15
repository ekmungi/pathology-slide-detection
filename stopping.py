"""The written rules that end a training run: the maximum number of epochs, and a wait for an improvement that does not come.

The rule holds no training code, so it can be checked with plain numbers. After each validation measurement it
receives the epoch, the step and the value, and it answers whether this is the best value so far and whether the
wait is over. A checkpoint keeps the rule's count, so a resumed run ends at the same epoch as one never interrupted.

Reads: only its arguments (the settings watch, wait and min_change, the epoch, the step and the measured value).
Writes or returns: a new StopRule after each measurement, the reason a run ends, and the rule's count as a dict
for a checkpoint.
Used by: trainer.py (fit updates the rule at the end of each measured epoch), callbacks.py (the checkpoint saves
and restores the count), train.py, and tests/test_stopping.py, test_trainer.py and test_callbacks.py.
"""
import dataclasses
import math

# The validation measures that trainer.fit calculates, and whether a lower or a higher value is better.
VALIDATION_MEASURES = {"val_loss": "lower", "val_acc": "higher"}

# The three reasons a run can end; the run folder saves one of them.
REASONS = ("maximum epochs", "no improvement", "step limit")


def check_watch(watch, measures):
    """Returns "lower" or "higher" for the measure named by the watch setting.

    Args:
        watch: the name of the validation measure that decides whether the model improved.
        measures: a dict from measure name to "lower" or "higher", normally VALIDATION_MEASURES.

    Raises SystemExit, which stops the run at its start, when the training loop does not calculate that measure;
    the message lists the known measures in alphabetical order.
    """
    if watch not in measures:
        known = ", ".join(sorted(measures))
        raise SystemExit(f"watch = {watch!r} names a measure the training loop does not calculate; known measures: {known}")
    return measures[watch]


def is_measured(epoch, epochs, val_every):
    """Returns True when the validation data is measured at the end of `epoch`, counted from 1.

    Every `val_every`-th epoch is measured, and so is the last one, the maximum, so that every run ends measured.
    """
    if val_every < 1:
        raise ValueError(f"val_every must be at least 1, got {val_every}")
    return epoch % val_every == 0 or epoch == epochs


@dataclasses.dataclass(frozen=True)
class StopRule:
    """The wait for an improvement: the settings, the best measurement so far and the measurements since then.

    watch names the measure, better says whether "lower" or "higher" is better, wait is how many measurements in a
    row may pass without an improvement (0 turns the rule off), and min_change is the smallest gain that counts.
    """

    watch: str
    better: str
    wait: int
    min_change: float
    best_value: float | None = None
    best_epoch: int | None = None
    best_step: int | None = None
    since_best: int = 0          # measurements since the best one; epochs without a measurement do not count
    last_was_best: bool = False  # True right after the measurement that set the best value

    def update(self, epoch, step, value):
        """Returns a new rule after a measurement of `value` at the end of `epoch`, at global step `step`.

        An improvement is a value better than the best by more than min_change; an equal value is not one, and the
        first measurement is always the best. Raises ValueError for a value that is not a finite number.
        """
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{self.watch} is {value} at epoch {epoch}, step {step}; it must be a finite number")
        if self._improves(value):
            return dataclasses.replace(self, best_value=value, best_epoch=epoch, best_step=step,
                                       since_best=0, last_was_best=True)
        return dataclasses.replace(self, since_best=self.since_best + 1, last_was_best=False)

    def _improves(self, value):
        """Returns True when `value` beats the best value by more than min_change, or when there is no best yet."""
        if self.best_value is None:
            return True
        gain = self.best_value - value if self.better == "lower" else value - self.best_value
        return gain > self.min_change

    @property
    def wait_over(self):
        """True when the rule is on and `wait` measurements in a row have passed without an improvement."""
        return self.wait > 0 and self.since_best >= self.wait

    def to_dict(self):
        """Returns the rule's count as plain numbers, for a checkpoint: the best value, epoch and step, the
        measurements since the best, and whether the last measurement was the best."""
        return {"best_value": self.best_value, "best_epoch": self.best_epoch, "best_step": self.best_step,
                "since_best": self.since_best, "last_was_best": self.last_was_best}

    def restored(self, saved):
        """Returns a new rule with these settings and the count from `saved` (a to_dict() result), or this rule
        unchanged when `saved` is None, as for a checkpoint written before the rule was saved."""
        if saved is None:
            return self
        return dataclasses.replace(
            self, best_value=saved["best_value"], best_epoch=saved["best_epoch"], best_step=saved["best_step"],
            since_best=int(saved["since_best"]), last_was_best=bool(saved["last_was_best"]))


def end_reason(epoch, epochs, rule):
    """Returns why the run ends after `epoch` epochs, or None when it goes on.

    The maximum wins when both are reached at the same epoch: "maximum epochs" when epoch >= epochs, otherwise
    "no improvement" when the rule's wait is over; a rule of None means only the maximum ends the run.
    """
    if epoch >= epochs:
        return "maximum epochs"
    if rule is not None and rule.wait_over:
        return "no improvement"
    return None
