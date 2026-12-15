"""The check before a run in an experiment folder: a valid card, an open experiment, and the measures it names.

Every run in an experiments/ folder belongs to an experiment that was planned and agreed, and its card says so. This
check runs in the main() of train.py and run_eval.py, before the run folder or its log exists, so a refused run
leaves no folder behind. It refuses a run when the experiment has no valid card, when the card belongs to another
experiment, project or task, when the experiment was closed, when the run does not fit the card's purpose, when the
code it runs from holds other measures than the card names, and when a test run's targets differ from the agreed
measures. A run in scratch/, such as a smoke run, is never checked. A project without measures.toml is not refused
unless its card names a fingerprint, and its test runs get a note that their targets were not compared.

Reads: card.json in the experiment folder and measures.toml in the code folder.
Writes or returns: nothing on disk; the notes for the run's log, or SystemExit with a message that says what to do.
Used by: train.py and run_eval.py, and tests/test_rungate.py.
"""
from pathlib import Path

import expcard
import measures
import paths

WRITE_CARD = ("write it on your computer with colabtool card write before the experiment's first run; when you have "
              "just written it, wait until Drive has synced the experiment folder, then start the run again")


def experiment_of(run_dir):
    """Returns (experiment folder, target level) of a run folder, or (None, None) for a run outside experiments/.

    The target level is the folder between experiments/ and exp-NNN, or "" when there is none.
    """
    experiment = Path(run_dir).parent
    above = experiment.parent
    if above.name == paths.EXPERIMENTS:
        return experiment, ""
    if above.parent.name == paths.EXPERIMENTS:
        return experiment, above.name
    return None, None


def _card(experiment, project, task, kind):
    """Returns the experiment's card after checking it and its fit with this run; refuses with every problem found."""
    try:
        card = expcard.read(experiment / expcard.FILE_NAME)
    except expcard.CardError as problem:
        raise SystemExit(f"this run is refused: {problem}. A run in an experiment folder needs the experiment's card; "
                         f"{WRITE_CARD}.") from problem
    found = expcard.problems(card)
    if not found:
        found = expcard.run_problems(card, experiment=experiment.name, task=task, kind=kind)
        if card["project"] != project:
            found.append(f"the card is for the project {card['project']!r}, and this code is {project!r}")
    if found:
        raise SystemExit(f"this run is refused, because the card of {experiment.name} does not allow it: "
                         + "; ".join(found) + ".")
    return card


def _measures(code_dir, card, task, target, kind, targets):
    """Checks the code's measures.toml against the card and a test run's targets; returns notes, or refuses."""
    path, wanted = Path(code_dir) / measures.FILE_NAME, card["measures_fingerprint"]
    if not path.is_file():
        if wanted is not None:
            raise SystemExit(f"this run is refused: the card names a version of the measures, and the code has no "
                             f"{measures.FILE_NAME}. Pull the code that holds it, then start the run again.")
        return [f"this project has no {measures.FILE_NAME}, so a test run's targets are not compared with agreed "
                f"measures"] if kind == "test" else []
    try:
        document = measures.read(path)
    except measures.MeasuresError as problem:
        raise SystemExit(f"this run is refused: {problem}.") from problem
    found = measures.problems(document)
    if found:
        raise SystemExit(f"this run is refused, because {measures.FILE_NAME} is not valid: " + "; ".join(found) + ".")
    agreed = measures.find_task(document, task, target)
    if agreed is None and (wanted is not None or kind == "test"):
        raise SystemExit(f"this run is refused: {measures.FILE_NAME} has no task {task!r} with the target "
                         f"{target or 'none'}. Add the task's agreed measures, or name the task the settings name.")
    if wanted is not None and measures.fingerprint(agreed) != wanted:
        raise SystemExit("this run is refused: the measures in this code differ from the version the card names. "
                         "Commit and push measures.toml on your computer if it is not pushed yet, then pull the newest "
                         "code here; when the measures changed on purpose after the card was written, correct the "
                         "card's measures_fingerprint with colabtool card correct before the experiment's first run, "
                         "or, once it has a run, start a new experiment with its own card.")
    if kind == "test":
        found = measures.target_differences(agreed, targets)
        if found:
            raise SystemExit("this test run is refused, because its targets are not the agreed measures: "
                             + "; ".join(found) + f". Copy the targets from {measures.FILE_NAME}.")
    return [] if wanted is not None or agreed is None else \
        ["the card names no version of the measures, and the code's measures.toml holds this task"]


def check(run_dir, *, task, kind, targets=(), project=None, code_dir=None):
    """Refuses a run that its experiment's card or the agreed measures do not allow; returns notes for the log.

    Args:
        run_dir: the run folder, which need not exist yet.
        task: the task the settings file names.
        kind: "training", "validation" or "test", the kind of run.
        targets: a test run's [[evaluate.targets]], compared with the agreed measures.
        project: the project name, paths.PROJECT unless a test gives another.
        code_dir: the folder that holds measures.toml, paths.project_root() unless a test gives another.
    """
    experiment, target = experiment_of(run_dir)
    if experiment is None:
        return []
    card = _card(experiment, paths.PROJECT if project is None else project, task, kind)
    code = paths.project_root() if code_dir is None else code_dir
    return _measures(code, card, task, target, kind, list(targets))
