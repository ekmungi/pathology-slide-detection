"""The rules of a card recorded afterwards: the card colabtool card backfill writes for an experiment that ran before
cards existed.

Such a card holds the field recorded_afterwards. It lists, per run, whether the run had a run.json, the start its
files record and every number its result files hold, under the numbers' own names. A hypothesis, a pass mark, an
expected change or any verdict but measured appears on it only with a source dated before the date fourteen hours
before the first run's start, and only when every run records a start. A run is any folder of the experiment named
run-NNN or recording a start, whatever its name. These rules are checked on every read, so a card that disagrees
with itself fails, and colabtool card correct changes only the plain texts in CORRECTABLE. colabtool card check also
compares the card with the run folders on disk. What is not guaranteed: someone who edits the card and the run files
together by hand can make them agree, and the plain texts can state anything.
This file imports only Python's standard library and measures.py, so the scripts on Colab and colabtool on this
computer use the same rules and the same messages.

Reads: nothing; it judges a card given as a dict.
Writes or returns: the problems of a card recorded afterwards, and the helpers colabtool uses to build one.
Used by: expcard.py (every check of a card), and colabtool on this computer (card backfill, card correct, runcheck).
"""
import datetime
import math
import re

import measures

FIELD = "recorded_afterwards"
KEYS = ("recorded", "first_run_started", "written_before", "measures_fingerprint", "runs", "measured",
        "other_folders", "notes")
SOURCE_KEYS = ("source", "quote", "date")       # where the words were read, the words, the day they were written
START_KEYS = ("time", "file", "field")          # a start time, the run's file it was read from, and the field
RUN_KEYS = ("run", "had_run_json", "started", "files")
FILE_KEYS = ("file", "count", "numbers")        # numbers lists all, or only those measured names when they did not fit
MEASURED_KEYS = ("measure", "group", "run", "file", "name", "declared_part")    # as the values file gives them
PARTS = ("validation", "test", "train", "unknown")   # the owner's declaration of the data's part; nothing derives it
JUDGED = ("hypothesis", "pass_mark", "expected")
MEASURED = "measured"                           # the verdict that records a number without judging it
SUMMARY = "outcome.summary"
CORRECTABLE = ("problem", "change", SUMMARY)    # plain texts; every judgement on such a card stays as recorded
MAX_NUMBERS = 2000                              # numbers kept on one card; beyond it a file keeps only its count
CLAUDE = "claude"                               # agreed.by never holds it, once lowered and cut to its letters
# One unambiguous time: date, time and zone in ISO 8601's extended form, such as 2026-11-21T10:00:00+02:00
TIME = re.compile(r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,6}))?)?(Z|[+-]\d{2}:\d{2})$")
AGAIN = "remove its card.json and record it again with colabtool card backfill, from values the owner agreed"
FOLDER = re.compile(r"^[^./\\\s][^/\\]*$")      # a run's folder name: any name, as long as it is one folder
MARGIN = datetime.timedelta(hours=14)          # the farthest a time zone is ahead of UTC: a date names no zone
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
CALENDAR = re.compile(r"^\d{4}-\d{2}-\d{2}$")
NOT_FOUND = "measured[{index}] names {name!r} in {run}/{file}, which is not a number read from that file"
FROZEN = ("{field} cannot be corrected on a card recorded afterwards; only problem, change and outcome.summary can. A "
          "judgement on such a card is changed only by removing its card.json and recording it again with colabtool "
          "card backfill, from values the owner agreed")


def utc_time(value):
    """Returns a time text as a UTC datetime when it names one moment: YYYY-MM-DDTHH:MM[:SS[.ffffff]] with Z or an
    offset such as +02:00. A time without a zone, a compact or week form, or a date or time that does not exist gives
    None, because it does not say one moment."""
    match = TIME.match(value) if isinstance(value, str) else None
    if not match:
        return None
    zone = match[8]
    hours, minutes = (0, 0) if zone == "Z" else (int(zone[1:3]), int(zone[4:6]))
    sign = -1 if zone.startswith("-") else 1
    try:
        offset = datetime.timezone(sign * datetime.timedelta(hours=hours, minutes=minutes))
        moment = datetime.datetime(*(int(match[i]) for i in range(1, 6)), int(match[6] or 0),
                                   int((match[7] or "0").ljust(6, "0")), tzinfo=offset).astimezone(datetime.timezone.utc)
    except (ValueError, OverflowError):
        return None
    return moment if 1 < moment.year < 9999 else None     # a time at the edge of the calendar is no time


def latest_source_date(start):
    """Returns the last date, YYYY-MM-DD, that is too late for a source: the date fourteen hours before the start, so
    that a source dated earlier was written before the start in every time zone."""
    return (utc_time(start["time"]) - MARGIN).date().isoformat()


def real_date(value):
    """Returns True for a date written YYYY-MM-DD that exists in the calendar; 2026-02-31 does not."""
    try:
        return bool(isinstance(value, str) and CALENDAR.match(value) and datetime.date.fromisoformat(value))
    except ValueError:
        return False


def names_claude(value):
    """Returns True for a text that holds claude once it is lowered and cut to its letters, as ClaudeAI does."""
    return isinstance(value, str) and CLAUDE in "".join(ch for ch in value.lower() if ch.isalpha())


def source(card):
    """Returns the written_before source of a card recorded afterwards, or None."""
    marker = card.get(FIELD)
    return marker.get("written_before") if isinstance(marker, dict) else None


def for_text_check(card):
    """Returns the card with its recorded_afterwards cut to the source, the only part written in words: the names of
    numbers, files and folders are data, so a name in a result file that looks like a record number is never refused."""
    if not isinstance(card.get(FIELD), dict):
        return card
    return {**card, FIELD: {"written_before": card[FIELD].get("written_before")}}


def _text(value):
    """Returns True for a text that holds more than spaces."""
    return isinstance(value, str) and bool(value.strip())


def _utc(value):
    """Returns True for a time that utc_time reads and that is written in UTC, as now_utc() writes it."""
    return utc_time(value) is not None and value.endswith(("Z", "+00:00"))


def _finite(value):
    """Returns True for a finite number that is not a bool."""
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _start_ok(start, keys=START_KEYS):
    """Returns True for null or a start {time, file, field} whose time can be read."""
    return start is None or (isinstance(start, dict) and set(start) == set(keys) and utc_time(start.get("time"))
                             is not None and _text(start.get("file")) and _text(start.get("field")))


def _file_problems(where, entry):
    """Returns the problems of one result file entry {file, count, numbers} of a run."""
    if not (isinstance(entry, dict) and set(entry) == set(FILE_KEYS) and _text(entry.get("file"))
            and isinstance(entry.get("count"), int) and not isinstance(entry.get("count"), bool) and entry["count"] >= 0):
        return [f"{where} must be {{file, count, numbers}}: the file's name, how many numbers it holds, and its numbers"]
    numbers = entry["numbers"]
    if not (isinstance(numbers, list) and all(isinstance(n, dict) and set(n) == {"name", "value"} and _text(n["name"])
                                              and _finite(n["value"]) for n in numbers)):
        return [f"{where}.numbers must list {{name, value}}, each a name and a finite number"]
    names = [n["name"] for n in numbers]
    found = [] if len(numbers) <= entry["count"] else [f"{where}.count is {entry['count']}, and it lists {len(numbers)}"]
    return found + ([f"{where}.numbers names a number twice"] if len(set(names)) != len(names) else [])


def _runs_problems(runs):
    """Returns the problems of recorded_afterwards.runs: one entry per run folder with its start and its files."""
    where = f"{FIELD}.runs"
    if not isinstance(runs, list) or not runs:
        return [f"{where} must list one entry for each run folder, such as run-001"]
    found = []
    for index, run in enumerate(runs):
        if not (isinstance(run, dict) and set(run) == set(RUN_KEYS) and isinstance(run.get("run"), str)
                and FOLDER.match(run["run"]) and isinstance(run.get("had_run_json"), bool) and _start_ok(run["started"])
                and isinstance(run.get("files"), list)):
            found.append(f"{where}[{index}] must be {{run, had_run_json, started, files}}: a run folder such as "
                         f"run-001, true or false, null or {{time, file, field}} with a readable time, and a list")
            continue
        found += [p for i, entry in enumerate(run["files"]) for p in _file_problems(f"{where}[{index}].files[{i}]", entry)]
    names = [run.get("run") for run in runs if isinstance(run, dict)]
    if len(set(names)) != len(names):
        found.append(f"{where} lists a run twice")
    stored = sum(len(f["numbers"]) for run in runs if isinstance(run, dict) and isinstance(run.get("files"), list)
                 for f in run["files"] if isinstance(f, dict) and isinstance(f.get("numbers"), list)
                 and len(f["numbers"]) == f.get("count"))       # a file that did not fit keeps only measured numbers
    return found + ([f"{where} keeps {stored} numbers, more than the {MAX_NUMBERS} a card keeps"]
                    if stored > MAX_NUMBERS else [])


def _measured_problems(measured, runs):
    """Returns the problems of recorded_afterwards.measured: each entry the owner agreed names a number on the card."""
    where = f"{FIELD}.measured"
    if not isinstance(measured, list):
        return [f"{where} must be a list"]
    files = {(r["run"], f["file"]): f for r in runs for f in r["files"]}    # the runs were checked first
    found, seen, named = [], set(), set()
    for index, entry in enumerate(measured):
        if not (isinstance(entry, dict) and set(entry) == set(MEASURED_KEYS) | {"value"}
                and entry.get("declared_part") in PARTS and all(_text(entry.get(k)) for k in MEASURED_KEYS)
                and _finite(entry.get("value"))):
            found.append(f"{where}[{index}] must be {{measure, group, run, file, name, declared_part, value}}, with "
                         f"declared_part one of {', '.join(PARTS)}")
            continue
        numbers = (files.get((entry["run"], entry["file"])) or {"numbers": []})["numbers"]
        if {"name": entry["name"], "value": entry["value"]} not in numbers:
            found.append(f"{FIELD}." + NOT_FOUND.format(index=index, **entry))
        named.add((entry["run"], entry["file"], entry["name"]))
        key = (entry["measure"], entry["group"], entry["run"], entry["declared_part"])
        if key in seen:
            found.append(f"{where} lists {key[0]} ({key[1]}) for {key[2]} and the declared part {key[3]} twice")
        seen.add(key)
    return found + [f"{FIELD}.runs keeps {run}/{file} {n['name']}, but a file whose numbers did not fit keeps only the "
                    f"numbers that measured names" for (run, file), entry in files.items()
                    if len(entry["numbers"]) < entry["count"] for n in entry["numbers"] if (run, file, n["name"]) not in named]


def _shape(marker):
    """Returns the problems of the recorded_afterwards field itself, each naming the part that is wrong."""
    if not isinstance(marker, dict):
        return [f"{FIELD} must be an object with {', '.join(KEYS)}"]
    found = [] if set(marker) == set(KEYS) else [f"{FIELD} must hold exactly {', '.join(KEYS)}"]
    if not _utc(marker.get("recorded")):
        found.append(f"{FIELD}.recorded must be a UTC time")
    if not _start_ok(marker.get("first_run_started"), START_KEYS + ("run",)):
        found.append(f"{FIELD}.first_run_started must be null or {{run, time, file, field}} with a readable time")
    given = marker.get("written_before")
    if given is not None and not (isinstance(given, dict) and set(given) == set(SOURCE_KEYS)
                                  and _text(given.get("source")) and _text(given.get("quote"))):
        found.append(f"{FIELD}.written_before must be null or {{source, quote, date}}: where the words were read, the "
                     f"words, and the date they were written as YYYY-MM-DD")
    elif given is not None and not real_date(given.get("date")):
        found.append(f"{FIELD}.written_before.date {given.get('date')!r} is not a date of the calendar, written "
                     f"YYYY-MM-DD")
    fingerprint = marker.get("measures_fingerprint")
    if fingerprint is not None and not (isinstance(fingerprint, str) and FINGERPRINT.match(fingerprint)):
        found.append(f"{FIELD}.measures_fingerprint must be the 64-character fingerprint of the task, or null")
    for part in ("other_folders", "notes"):
        if not (isinstance(marker.get(part), list) and all(_text(item) for item in marker[part])):
            found.append(f"{FIELD}.{part} must be a list of texts")
    runs = _runs_problems(marker.get("runs"))
    return found + runs + ([] if runs else _measured_problems(marker.get("measured"), marker["runs"]))


def earliest(runs):
    """Returns the earliest start among the runs as {run, time, file, field}, compared as UTC times, or None when no
    run records one; the first run in order wins a tie."""
    starts = [{"run": r["run"], **r["started"]} for r in runs if isinstance(r, dict) and isinstance(r.get("started"), dict)]
    return min(starts, key=lambda start: utc_time(start["time"])) if starts else None


def _invariant_problems(card, marker):
    """Returns the problems of a card whose recorded_afterwards no longer agrees with the rest of it, as a card edited
    by hand would."""
    found = []
    outcome = card.get("outcome") if isinstance(card.get("outcome"), dict) else None
    if outcome is None:
        found.append("a card recorded afterwards is closed: outcome must be set")
    if card.get("measures_fingerprint") is not None:
        found.append(f"measures_fingerprint is null on a card recorded afterwards; the version its numbers were "
                     f"matched against is {FIELD}.measures_fingerprint")
    if card.get("written") != marker["recorded"] or (outcome and outcome.get("closed") != marker["recorded"]):
        found.append(f"written and outcome.closed are the time the card was recorded, {FIELD}.recorded")
    if outcome and outcome.get("runs") != [run["run"] for run in marker["runs"]]:
        found.append(f"outcome.runs must list the runs of {FIELD}.runs, in the same order")
    first = marker["first_run_started"]
    if first != earliest(marker["runs"]):
        found.append(f"{FIELD}.first_run_started must be the earliest start among its runs, or null when none has one")
    elif first and not utc_time(marker["recorded"]) > utc_time(first["time"]):
        found.append(f"{FIELD}.recorded is {marker['recorded']}, not later than the first run's start {first['time']}; "
                     f"a card recorded afterwards is written after its runs, so {AGAIN}")
    agreed = card.get("agreed") if isinstance(card.get("agreed"), dict) else {}
    if names_claude(agreed.get("by")):
        found.append(f"agreed.by is {agreed['by']!r}; a card recorded afterwards is agreed by the owner, so name the "
                     f"owner and not Claude")
    corrections = card.get("corrections", [])
    corrected = [c.get("field") for c in corrections if isinstance(c, dict)] if isinstance(corrections, list) else []
    found += [f"corrections names {field}, which a card recorded afterwards never changes" for field in corrected
              if field not in CORRECTABLE]
    return found


def _judgement_problems(card, marker):
    """Returns the problems of the judgement on a card recorded afterwards: none without a source written before the
    day of the first run's start, and none unless every run records a start."""
    outcome = card.get("outcome") if isinstance(card.get("outcome"), dict) else {}
    given, verdict = marker["written_before"], outcome.get("verdict")
    if given is None:
        found = [f"{field} must be null on a card recorded afterwards without a written_before source"
                 for field in JUDGED if card.get(field) is not None]
        return found + ([f"the verdict is {verdict}, but a card recorded afterwards without a written_before source "
                         f"closes as {MEASURED}"] if verdict not in (None, MEASURED) else [])
    if card.get("hypothesis") is None and card.get("pass_mark") is None:
        return ["written_before is given, but neither hypothesis nor pass_mark is set; cite a source only for the "
                "hypothesis or pass mark it holds"]
    without = [run["run"] for run in marker["runs"] if run["started"] is None]
    if without:
        return [f"{', '.join(without)} record{'s' if len(without) == 1 else ''} no start time, so no judgement is "
                f"accepted on this card: a source can be shown to be older than the runs only when every run records "
                f"when it started; set hypothesis, pass_mark and expected to null, leave out written_before and close as "
                f"{MEASURED}"]
    first = marker["first_run_started"]
    if not given["date"] < latest_source_date(first):
        return [f"written_before is dated {given['date']}, not before {latest_source_date(first)}, the date fourteen "
                f"hours before the first run's start {first['time']} ({first['run']}/{first['file']}, {first['field']}); "
                f"a source's date names no time zone, so only a date before that one is before the start in every "
                f"time zone"]
    return []


def problems(card):
    """Returns every problem of a card recorded afterwards, or none for a card without the field."""
    if FIELD not in card:
        return []
    marker = card[FIELD]
    found = _shape(marker)
    if found:
        return found
    return _invariant_problems(card, marker) + _judgement_problems(card, marker)
