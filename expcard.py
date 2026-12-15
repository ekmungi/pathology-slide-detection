"""The experiment card: card.json in each experiment folder, which says why the experiment runs and what came of it.

A card is written on this computer before the experiment's first run, from the journal entry the owner agreed or, in
quick mode, from the five lines told to the owner. Its outcome is written once, when the experiment's runs are all
back. Only the training tool judges a card: this check decides whether a run may start, and colabtool runs the same
check when it writes a card. The viewers show what they can read and never refuse. This file imports only Python's
standard library and measures.py, so the scripts on Colab and colabtool on this computer use the same code.

An experiment that ran before cards existed may get a card recorded afterwards, written closed by colabtool card
backfill. It holds the field recorded_afterwards, and afterwards.py holds the rules it is judged by, because nothing is
invented afterwards: a hypothesis, a pass mark or an expected change appears on it only with a source written before
the first run.

Reads: card.json, a path given by the caller.
Writes or returns: the card as a dict, its problems, and the problems of a card for a given run; it writes no file.
Used by: rungate.py (the check before a run) and colabtool on this computer (card write, close, correct, check).
"""
import datetime
import json
import re
from pathlib import Path

import afterwards
import measures

FILE_NAME = "card.json"
FORMAT = 1
MODES = ("quick", "systematic")
PURPOSES = ("first result", "reference measurement", "improvement", "test reading")
VERDICTS = ("fixed", "partly fixed", "not fixed", "measured")
ROLES = ("validation", "test")
QUICK_AGREER = "Claude"         # quick mode starts on the owner's words and Claude agrees its plan
FIELDS = ("format", "project", "task", "experiment", "mode", "purpose", "problem", "hypothesis", "change", "expected",
          "pass_mark", "agreed", "deck", "measures_fingerprint", "written", "outcome")
CORRECTABLE = tuple(f for f in FIELDS if f != "format")   # a card in another format is left to the tool that wrote it
AFTERWARDS = afterwards.FIELD    # the field of a card written after the experiment's runs, by card backfill
OPTIONAL = ("corrections", AFTERWARDS)    # the fields a card may hold beside FIELDS; neither can be corrected
EXPERIMENT = re.compile(r"^exp-\d{3}$")
RUN = re.compile(r"^run-\d{3}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
DECK_FOLDER = "/resources/Experiment journal/"   # a deck lies in this folder of a research project in the vault
SENTENCE_END = re.compile(r"[.!?](?=\s+[A-Z0-9\"'(]|\s*$)")
# Common abbreviations whose full stop ends no sentence, such as "approx. 0.95 vs. ResNet"
ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|vs|approx|etc|cf|ca|fig|incl|resp|et al)\.", re.IGNORECASE)
LONGEST = {"problem": 400, "hypothesis": 400, "change": 300, "summary": 600}   # characters of a short plain text


class CardError(ValueError):
    """The card cannot be read as one JSON object."""


def read(path):
    """Returns the card at `path` as a dict; raises CardError naming the file when it is missing or not one object."""
    try:
        card = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError as problem:
        raise CardError(f"{Path(path).parent.name} has no {FILE_NAME}") from problem
    except (OSError, ValueError) as problem:
        raise CardError(f"{FILE_NAME} of {Path(path).parent.name} cannot be read: {problem}") from problem
    if not isinstance(card, dict):
        raise CardError(f"{FILE_NAME} of {Path(path).parent.name} is not one JSON object")
    return card


def now_utc():
    """Returns the current time in UTC as an ISO 8601 text, to the second, as `written` and `closed` hold it."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _text(value):
    """Returns True for a text that holds more than spaces."""
    return isinstance(value, str) and bool(value.strip())


def _utc(value):
    """Returns True for an ISO 8601 time with a UTC offset of zero."""
    try:
        moment = datetime.datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return False
    return moment.utcoffset() == datetime.timedelta(0)


def _date(value):
    """Returns True for a date written YYYY-MM-DD."""
    return isinstance(value, str) and bool(measures.DATE.match(value))


def _number(value):
    """Returns True for a finite number that is not a bool."""
    return measures._is_number(value)


def _short(card, field, sentences):
    """Returns the problems of a short text field: empty, more than `sentences` sentences, or too long."""
    value = card.get(field)
    if not _text(value):
        return [f"{field} is missing or empty"]
    found = [] if len(value) <= LONGEST[field] else [f"{field} is longer than {LONGEST[field]} characters"]
    if len(SENTENCE_END.findall(ABBREVIATION.sub("", value).strip())) > sentences:
        found.append(f"{field} holds more than {sentences} sentence{'s' if sentences > 1 else ''}")
    return found


def _shape(value, field, keys, checks):
    """Returns the problems of an object field: other keys than `keys`, or a key whose check fails."""
    if not isinstance(value, dict):
        return [f"{field} must be an object with {', '.join(keys)}"]
    found = [f"{field} must hold exactly {', '.join(keys)}"] if set(value) != set(keys) else []
    return found + [f"{field}.{key} {words}" for key, (test, words) in checks.items() if not test(value.get(key))]


def _object_problems(card):
    """Returns the problems of expected, pass_mark, agreed, deck and outcome, each checked when it is not null."""
    text, number = (_text, "must be a text"), (_number, "must be a number")
    nullable = (lambda v: v is None or _number(v), "must be a number or null")
    found = []
    if card.get("expected") is not None:
        found += _shape(card["expected"], "expected", ("measure", "group", "role", "from", "to"), {
            "measure": text, "group": text, "role": (lambda v: v in ROLES, f"must be one of {', '.join(ROLES)}"),
            "from": nullable, "to": nullable})
    if card.get("pass_mark") is not None:
        found += _shape(card["pass_mark"], "pass_mark", ("measure", "group", "value", "better"), {
            "measure": text, "group": text, "value": number,
            "better": (lambda v: v in measures.BETTER, "must be higher or lower")})
    found += _shape(card.get("agreed"), "agreed", ("by", "date"), {"by": text, "date": (_date, "must be YYYY-MM-DD")})
    if card.get("deck") is not None:
        found += _shape(card["deck"], "deck", ("title", "vault_path"), {"title": text, "vault_path": (
            deck_path_ok, f"must be a path relative to the vault, with forward slashes, in a folder named "
                          f"'{DECK_FOLDER.strip('/')}', ending in .html")})
    if card.get("outcome") is not None:
        named = afterwards.FOLDER if AFTERWARDS in card else RUN    # an old run's folder keeps the name it had
        found += _shape(card["outcome"], "outcome", ("verdict", "summary", "runs", "closed"), {
            "verdict": (lambda v: v in VERDICTS, f"must be one of {', '.join(VERDICTS)}"),
            "summary": text, "closed": (_utc, "must be a UTC time"),
            "runs": (lambda v: isinstance(v, list) and v and all(isinstance(r, str) and named.match(r) for r in v),
                     "must list the run folders, such as run-001")})
        if isinstance(card["outcome"], dict) and _text(card["outcome"].get("summary")):
            found += _short(card["outcome"], "summary", 2)
    return found


def deck_path_ok(path):
    """Returns True for a deck path relative to the vault root, in an Experiment journal folder, ending in .html."""
    return (_text(path) and "\\" not in path and not path.startswith("/") and ":" not in path
            and ".." not in path.split("/") and path.endswith(".html") and DECK_FOLDER in "/" + path)


def _rule_problems(card):
    """Returns the problems of the rules that tie the mode, the purpose and the other fields together."""
    mode, purpose, found = card.get("mode"), card.get("purpose"), []
    systematic, improvement = mode == "systematic", purpose == "improvement"
    # A card recorded afterwards had no plan before its runs: no deck, and no judgement unless a source predates them.
    planned = AFTERWARDS not in card
    if mode == "quick" and purpose == "test reading":
        found.append("a quick experiment never reads test data, so its purpose cannot be a test reading")
    if card.get("hypothesis") is None and purpose != "reference measurement" and planned:
        found.append("hypothesis is null, which only a reference measurement may be")
    if card.get("change") is None and purpose not in ("reference measurement", "test reading"):
        found.append("change is null, which only a reference measurement or a test reading may be")
    if card.get("pass_mark") is None and systematic and purpose in ("improvement", "test reading") and planned:
        found.append(f"pass_mark is null; in the systematic mode {purpose} sets its pass mark before the first run")
    if card.get("deck") is None and systematic and improvement and planned:
        found.append("deck is null; in the systematic mode an improvement has a deck built from its journal entry")
    agreed = card.get("agreed") if isinstance(card.get("agreed"), dict) else {}
    if mode == "quick" and agreed.get("by") != QUICK_AGREER and planned:
        found.append(f"agreed.by is {QUICK_AGREER} in quick mode")
    if systematic and improvement and agreed.get("by") == QUICK_AGREER:
        found.append("agreed.by names the owner who agreed the journal entry, not Claude")
    expected = card.get("expected") if isinstance(card.get("expected"), dict) else {}
    if expected.get("role") == "test" and purpose != "test reading":
        found.append("expected.role is test, which only a test reading may be")
    verdict = card.get("outcome", {}).get("verdict") if isinstance(card.get("outcome"), dict) else None
    if verdict == "measured" and improvement and (planned or afterwards.source(card) is not None):
        found.append("an improvement closes as fixed, partly fixed or not fixed, not as measured")
    if verdict not in (None, "measured") and purpose in ("reference measurement", "test reading"):
        found.append(f"a {purpose} closes as measured")
    return found


def problems(card, folder=None):
    """Returns every problem of a card, each naming its field; an empty list means the card is valid.

    `folder` is the name of the experiment folder the card lies in, when known; the card must name the same one.
    """
    found = [f"{field} is missing" for field in FIELDS if field not in card]
    if folder is not None and card.get("experiment") != folder:
        found.append(f"the card names the experiment {card.get('experiment')!r} and lies in {folder}")
    found += [f"the card has the unknown field '{key}'" for key in sorted(set(card) - set(FIELDS) - set(OPTIONAL))]
    if card.get("format") != FORMAT or isinstance(card.get("format"), bool):
        found.append(f"format must be {FORMAT}")
    found += [f"{field} is missing or empty" for field in ("project", "task") if not _text(card.get(field))]
    if not isinstance(card.get("experiment"), str) or not EXPERIMENT.match(card["experiment"]):
        found.append("experiment must be the folder name, such as exp-003")
    if card.get("mode") not in MODES:
        found.append(f"mode must be one of {', '.join(MODES)}")
    if card.get("purpose") not in PURPOSES:
        found.append(f"purpose must be one of {', '.join(PURPOSES)}")
    found += _short(card, "problem", 1)
    found += [p for field in ("hypothesis", "change") if card.get(field) is not None for p in _short(card, field, 1)]
    fingerprint = card.get("measures_fingerprint")
    if fingerprint is not None and not (isinstance(fingerprint, str) and FINGERPRINT.match(fingerprint)):
        found.append("measures_fingerprint must be the 64-character fingerprint of the task, or null")
    if not _utc(card.get("written")):
        found.append("written must be the UTC time the card was written")
    found += _object_problems(card) + _rule_problems(card) + _correction_problems(card.get("corrections", []))
    return found + afterwards.problems(card) + measures.text_problems(afterwards.for_text_check(card), "the card")


def _correction_problems(corrections):
    """Returns the problems of the corrections list: each entry is {date, field, was} for a field that may change."""
    if not isinstance(corrections, list):
        return ["corrections must be a list"]
    return [f"corrections[{index}] must be {{date, field, was}} naming a field that may be corrected"
            for index, entry in enumerate(corrections)
            if not isinstance(entry, dict) or set(entry) != {"date", "field", "was"}
            or not _date(entry.get("date")) or entry.get("field") not in CORRECTABLE + (afterwards.SUMMARY,)]


def run_problems(card, *, experiment, task, kind):
    """Returns why a valid card does not allow this run, for a run of the kind "training", "validation" or "test".

    The reasons: the card belongs to another experiment or task, the experiment is closed, a test run under a card
    whose purpose is not a test reading, or a training run under a card whose purpose is one.
    """
    found = []
    if card["experiment"] != experiment:
        found.append(f"the card belongs to {card['experiment']}, and this run is in {experiment}")
    if card["task"] != task:
        found.append(f"the card is for the task {card['task']!r}, and the settings file names {task!r}")
    if card["outcome"] is not None and AFTERWARDS in card:
        found.append(f"the experiment was closed on {card['outcome']['closed'][:10]}, when its card was recorded "
                     f"afterwards, and it stays closed; start the run in a new experiment")
    elif card["outcome"] is not None:
        found.append(f"the experiment was closed on {card['outcome']['closed'][:10]}, and an outcome is set once; "
                     f"start the run in a new experiment, with its own card")
    if kind == "test" and card["purpose"] != "test reading":
        found.append(f"a test run needs a card whose purpose is a test reading, and this card's is {card['purpose']}")
    if kind == "training" and card["purpose"] == "test reading":
        found.append("the card is for a test reading, which only the test script makes")
    return found
