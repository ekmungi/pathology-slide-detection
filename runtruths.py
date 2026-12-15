"""The true values of a picture, beside what a model gave for it, as the lines of a run's predictions file hold them.

A predictions line holds the true class of its picture. A model that also gives objects, numbers or areas (runanswers.py)
can be scored on them only when the line says what is true there, and a dashboard that reads nothing but the run folder,
such as Lineage, looks for it. The data set gives the true values, as it gives the pictures: the data set that data.py
loads defines the method `truths(position)`, which returns one mapping for the picture at that position, or None for a
picture whose true values nobody knows. A data set without the method is saved as before. An example of a mapping:

    {"objects": [{"x": 12, "y": 3, "cls": "dot"}], "distance": 2, "numbers": {"age": 40},
     "areas": {"tissue": {"map": <a whole class number for each pixel, 0 for no class>, "classes": ["tumour", "stroma"]}}}

`objects` lists every object a person marked, in the same pixels and with the same class names as the model's; an empty list
says that a person looked and marked nothing. `box` [x0, y0, x1, y1] is optional, anything else is not saved, and `distance` is how many pixels an object
may lie from its mark and still count as found. `numbers` holds the true value of each output, None for one nobody measured.
`areas` holds a map in the full size of the picture, and its class names in the order of their numbers, starting with 1.

Objects and numbers go into the line under `truths`. Of the areas only the counted pixels are kept, under `overlaps`:
{"tissue": {"tumour": {"both": 812, "answer": 900, "truth": 1000}}}, so nobody has to open a map to score them.

Reads: the data set's `truths` method, and the rows with the model's answers. Writes or returns: the rows with both keys.
Used by: runanswers.py (the trial before a training), trainformat.py and evaluation.py, and tests/test_runtruths.py.
"""
import bisect
import math

import numpy
from torch.utils.data import ConcatDataset, Dataset, Subset

import runanswers
import runmaps

KEY = "truths"             # the method of the data set, and the key of a predictions line
COUNTS = "overlaps"        # the key of a line that holds the counted pixels of the areas
KINDS = ("objects", "distance", "numbers", "areas")   # what a mapping may hold
SAVED = ("x", "y", "cls", "box")                      # what a line keeps of each true object
ROUNDING = 1e-6            # what rounding may add: to a score of 1, and to the cells of a scale such as 50 / 29


def _method(images, position):
    """Returns (the method, the position it knows the picture by), or (None, None) for a data set without the method.

    Subset and ConcatDataset hold positions of the data sets below them, so the search goes down through both.
    """
    while not callable(getattr(images, KEY, None)):
        if isinstance(images, Subset):
            images, position = images.dataset, images.indices[position]
        elif isinstance(images, ConcatDataset):
            place = bisect.bisect_right(images.cumulative_sizes, position)
            images, position = images.datasets[place], position - (images.cumulative_sizes[place - 1] if place else 0)
        else:
            return None, None
    return getattr(images, KEY), int(position)


def _hidden(images):
    """Returns the name of a data set's class that holds one with the method and does not pass it on, or None."""
    if callable(getattr(images, KEY, None)):
        return None
    for held in getattr(images, "__dict__", {}).values():
        for below in held if isinstance(held, list) else [held]:
            if isinstance(below, Dataset):
                known = isinstance(images, (Subset, ConcatDataset))       # _method goes through these by itself
                found = _hidden(below) or (type(images).__name__ if not known and callable(getattr(below, KEY, None)) else None)
                if found:
                    return found
    return None


def _is_number(value):
    """Returns whether a value is a finite number; True and False are none."""
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:          # a whole number that no decimal number of the computer can hold
        return False


def _is_name(value):
    """Returns whether a value is a text that names something."""
    return isinstance(value, str) and bool(value.strip())


def _check_objects(objects, stop):
    """Stops for a list of objects of which one has no place or class name, another box, or a score that is no confidence."""
    if not isinstance(objects, list):
        stop(f"hold {objects!r:.80} as objects, and they are a list")
    for found in objects:
        if not (isinstance(found, dict) and all(_is_number(found.get(key)) for key in ("x", "y")) and _is_name(found.get("cls"))):
            stop(f"hold the object {found!r:.80}; each has x and y as numbers and its class's name under cls")
        box, score = found.get("box"), found.get("score")
        if box is not None and not (isinstance(box, list) and len(box) == 4 and all(map(_is_number, box))
                                    and box[0] <= box[2] and box[1] <= box[3]):
            stop(f"hold an object with the box {box!r:.80}; a box is [x0, y0, x1, y1], its left, top, right and bottom edge")
        if score is not None and not (_is_number(score) and 0 <= score <= 1 + ROUNDING):
            stop(f"hold an object with the score {score!r:.40}; a score is a confidence from 0 to 1, so turn the raw output of a "
                 f"network into one first, for example with a sigmoid")


def _check_numbers(numbers, stop):
    """Stops for a mapping of numbers that holds anything but one number, or None, under each output's name."""
    if not isinstance(numbers, dict):
        stop(f"hold {numbers!r:.80} as numbers, and they are a mapping from an output's name to its value")
    for name, value in numbers.items():
        if not _is_name(name):
            stop(f"hold a number without a name of its output: {name!r}")
        if not (value is None or _is_number(value)):
            stop(f"hold {value!r:.40} as the number {name!r}; it is one number, such as float(value), or None for a value that "
                 f"nobody knows")


def _check_answers(answers, stop):
    """Stops for a model's objects or numbers that could not be compared with the true ones."""
    if "objects" in answers:
        _check_objects(answers["objects"], stop)
    if "numbers" in answers:
        numbers = answers["numbers"]
        values = {name: held.get("value", held) if isinstance(held, dict) else held for name, held in numbers.items()
                  } if isinstance(numbers, dict) else numbers            # a model that gives a range saves its number as "value"
        _check_numbers(values, stop)


def _area(name, given, stop):
    """Returns (the true map as an array, its class names), or stops for what is no such map."""
    classes = runanswers.plain(given.get("classes")) if isinstance(given, dict) else None
    if not isinstance(classes, list) or not classes or not all(map(_is_name, classes)) or len(set(classes)) < len(classes):
        stop(f'hold the areas {name!r} without their own list of classes; give {{"map": <the map>, "classes": ["tumour"]}}')
    held = given.get("map")
    try:
        array = numpy.asarray(held.detach().cpu() if hasattr(held, "detach") else held)
    except ValueError:             # lists of different lengths
        stop(f"hold the areas {name!r} with a map whose rows differ in length")
    if array.ndim != 2 or not array.size or array.dtype.kind not in "biu":
        stop(f"hold the areas {name!r} with a map that is no grid of whole class numbers")
    if array.min() < 0 or array.max() > len(classes):
        stop(f"hold the areas {name!r} with the class numbers {array.min()} to {array.max()}, and it names {len(classes)} classes, "
             f"numbered from 1")
    return array.astype(numpy.uint8 if len(classes) < 256 else numpy.int64), classes


def _lines(cells, pixels, scale):
    """Returns, for each of `pixels` rows or columns of the picture, the one of the map's `cells` that covers it."""
    places = numpy.arange(pixels) / scale if scale != "picture" else (numpy.arange(pixels) + 0.5) * cells / pixels
    return numpy.minimum((places + (ROUNDING if scale != "picture" else 0)).astype(int), cells - 1)


def _laid(answer, scale, shape, name, stop):
    """Returns the model's map in the full size of the picture, laid on it as the Inferra export lays it.

    `scale` is what the model stated: the picture's pixels that one pixel of the map covers, "picture" for a map that covers
    the picture exactly, or None. Without it only a map that is smaller by one whole factor, or that no cells could
    give, has one clear place; stops for any other.
    """
    (rows, columns), (height, width) = answer.shape, shape

    def cut(side):
        """Whether cells of `side` pixels cut the picture into the map's rows and columns."""
        return (math.ceil(width / side - ROUNDING), math.ceil(height / side - ROUNDING)) == (columns, rows)

    if scale is None:
        simply_smaller = width * rows == height * columns and width % columns == 0
        smallest = max(math.ceil(width / columns), math.ceil(height / rows))     # the only side worth trying
        if not simply_smaller and cut(smallest):
            stop(f"hold areas {name!r} of {width} by {height} pixels, and the model gave {columns} by {rows}, which can lie on them in "
                 f"two ways. Have the model give {{\"map\": <the map>, \"scale\": {smallest}}} when each of its pixels covers "
                 f"{smallest} of the picture's, or \"scale\": \"picture\" when the map covers the picture exactly")
        scale = "picture"
    elif scale != "picture" and not cut(scale):
        stop(f"hold areas {name!r} of {width} by {height} pixels, and the model's map of {columns} by {rows} with the scale {scale!r} "
             f"does not cut them into that many columns and rows; the true map has the full size of the picture")
    return answer[_lines(rows, height, scale)][:, _lines(columns, width, scale)]


def _counts(areas, answered, stop):
    """Returns the counted pixels of each output that both sides have: {output: {class: {"both", "answer", "truth"}}}.

    `areas` are the true ones, and `answered` those of the model as runanswers.given packs them.
    """
    if not isinstance(areas, dict):
        stop(f"hold {type(areas).__name__} as areas, and they are a mapping from an output's name to its map and classes")
    counted = {}
    for name, given in ((str(name), given) for name, given in areas.items()):
        truth, classes = _area(name, given, stop)
        if name not in answered:
            continue
        answer = runmaps.pixels(answered[name]["png"])
        if answer.max() > len(classes):
            stop(f"hold {len(classes)} classes for the areas {name!r}, and the model gave the number {answer.max()} there")
        answer = _laid(answer, answered[name].get("scale"), truth.shape, name, stop)
        counted[name] = {label: {"both": int(((answer == number) & (truth == number)).sum()),
                                 "answer": int((answer == number).sum()), "truth": int((truth == number).sum())}
                         for number, label in enumerate(classes, 1)}
    return counted


def _stopper(what, item):
    """Returns the function that stops the run and says whose values are meant and for which picture."""
    def stop(problem):
        """Stops the run."""
        raise SystemExit(f"{what} for the picture {item} {problem}.")
    return stop


def _keys(given, answers, item):
    """Returns the keys that one picture's true values add to its line: `truths`, `overlaps`, both or none."""
    _check_answers(answers, _stopper("the model's answers", item))
    stop = _stopper(f"the true values from the data set's {KEY}()", item)
    if given is None:
        return {}
    if not isinstance(given, dict) or set(given) - set(KINDS):
        stop(f"hold {sorted(map(str, given)) if isinstance(given, dict) else given!r:.80}; they are a mapping of {', '.join(KINDS)}")
    truths, distance = {}, runanswers.plain(given.get("distance"))
    if distance is not None and not (given.get("objects") is not None and _is_number(distance) and distance > 0):
        stop(f"hold the distance {distance!r:.40}; it is a number of pixels above 0, beside objects")
    if given.get("objects") is not None:
        objects = runanswers.plain(given["objects"])
        _check_objects(objects, stop)
        truths["objects"] = [{key: marked[key] for key in SAVED if marked.get(key) is not None} for marked in objects]
        truths.update({"distance": distance} if distance is not None else {})
    if given.get("numbers") is not None:
        numbers = runanswers.plain(given["numbers"])
        _check_numbers(numbers, stop)
        known = {name: value for name, value in numbers.items() if value is not None}
        truths.update({"numbers": known} if known else {})
    counted = _counts(given["areas"], answers.get("areas") or {}, stop) if given.get("areas") is not None else {}
    return {**({KEY: truths} if truths else {}), **({COUNTS: counted} if counted else {})}


def joined(rows, images, positions):
    """Returns the prediction rows, each with the true values of its picture; the same rows when `images` gives none.

    Args:
        rows: rows as runanswers.joined returns them, before their maps go into a file.
        images: the data set the pictures came from; positions: the place in it of each row's picture, in the rows' order.

    A row without answers stays as it is, because there is nothing to compare. Raises SystemExit, with the picture's item
    key, for true values of another form, for an areas map that does not fit the picture, and for objects and numbers of
    the model that could not be compared with true ones.
    """
    if not any(runanswers.KEY in row for row in rows) or _method(images, positions[0])[0] is None:
        return rows
    found = []
    for row, position in zip(rows, positions):
        if runanswers.KEY in row:
            truths, place = _method(images, position)
            row = {**row, **_keys(truths(place), row[runanswers.KEY], row["item"])}
        found.append(row)
    return found


def tried(rows, images, positions):
    """Joins a few rows before a training, as `joined` does after it, and returns nothing.

    It also stops the run for two mistakes that would leave every line without a truth and say nothing: a data set that
    wraps the one with the method and does not pass it on, and output names that the model and the data set spell differently.
    """
    if not any(runanswers.KEY in row for row in rows):
        return
    joined(rows, images, positions)
    hidden = _hidden(images)
    if hidden:
        raise SystemExit(f"the data set {hidden} wraps one that has the method {KEY}() and does not pass it on, so no answer could "
                         f"be compared with a true value. Give {hidden} a method {KEY}(position) that asks the data set below it.")
    for kind in ("numbers", "areas"):
        ours, theirs = set(), set()
        for row, position in zip(rows, positions):
            truths, place = _method(images, position)
            ours |= set(map(str, (row.get(runanswers.KEY) or {}).get(kind) or ()))
            theirs |= set(map(str, ((truths(place) if truths else None) or {}).get(kind) or ()))
        if ours and theirs and not ours & theirs:
            raise SystemExit(f"the model gives the {kind} {sorted(ours)} and the data set's {KEY}() gives {sorted(theirs)}, and no name "
                             f"is in both, so nothing could be compared. Use the same names.")
