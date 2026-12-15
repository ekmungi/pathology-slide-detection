"""What a model gives for a picture beside its classes, as the lines of a run's predictions file hold it.

A predictions line holds the classes a model gave with their confidences. A model that finds things, such as the dots
in a picture, has more to say, and the viewer Inferra can show it picture by picture. Such a model defines the method
`answers(batch)`, which returns one mapping for each picture of the batch; a model without the method is saved as
before. The mapping goes into the picture's line under the key `answers`:

    {"objects": [{"x": 12.5, "y": 3.0, "cls": "dot", "score": 0.93}], "numbers": {"age": 41.5}}

Places are in the pixels of the picture as the project wrote it, not of the smaller picture a model may be shown: a model
whose input was resized multiplies each place by the picture's size over the input's size.

`objects` lists what the model found: `x` and `y` are the place of its centre in the pixels of the picture, counted
as the project's export_cases.py says with POINTS; `cls` is its class, with the spelling the adapter uses; `score` is
a confidence from 0 to 1; `box` [x0, y0, x1, y1] and `outline`, a list of [x, y], are optional. An empty list says the
model looked and found nothing. `numbers` holds one value for the whole picture under each output's name, or
{"value", "low", "high"} for a model that gives a range with its value; the names are those of PICTURE_NUMBERS in
export_cases.py. `landmarks` holds the places of named points, such as {"hand": {"wrist": [120.5, 88], "thumb tip":
None}}, None for a point the model did not find, or the places alone in the order of PICTURE_LANDMARKS. `heat` and `areas` hold maps that cover the whole picture, each a 2-D tensor or array under its
output's name, of any size; a coarse one, such as 64 by 64, keeps the run small:

    {"heat": {"attention": <numbers from 0 to 1, or whole strengths from 0 to 255>},
     "areas": {"tissue": <whole class numbers, 1 for the first class of PICTURE_AREAS, 0 for no class>}}

A map covers the whole picture. Areas that are coarser than the picture say how they lie on it, because they are scored:
{"map": <the map>, "scale": 64} when each pixel of the map covers 64 by 64 pixels of the picture, or "scale": "picture"
when the map covers the picture exactly. Values of a heat map on another scale, such as a dose, are first scaled to 0 to 1.

The maps of a run are kept in one file beside its predictions (runmaps.py), and the line names them. The scores of a run never read `answers`: they come from the classes and confidences.

Reads: the model's `answers` method. Writes or returns: one checked mapping per picture, holding plain numbers and text,
and maps as PNG bytes.
Used by: train.py, trainformat.py and evaluation.py, and tests/test_runanswers.py.
"""
import json

import runmaps

KEY = "answers"            # the key of a predictions line
KINDS = ("objects", "numbers", "landmarks", "heat", "areas")   # what a mapping may hold

MAPS = runmaps.KINDS       # those of them that are maps
FORMAT = 1                 # marks the mapping in a line as written here; an older project may use the key for its own
SLACK = 1e-3               # how far past 0 and 1 rounding may carry a heat map's value
REHEARSED = 2              # pictures that rehearse() asks about


def plain(value):
    """Returns a value as JSON holds it: an array, a tensor or a number of either becomes lists and numbers."""
    if isinstance(value, dict):
        return {str(key): plain(held) for key, held in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(held) for held in value]
    return plain(value.tolist()) if hasattr(value, "tolist") else value


def _array(kind, name, held):
    """Returns a map as a NumPy array, or stops the run for what is no map of numbers with rows and columns."""
    import numpy
    if hasattr(held, "detach"):
        held = held.detach().cpu()
        # NumPy knows no bfloat16, which a model under autocast gives
        held = held.float() if held.is_floating_point() else held
    try:
        array = numpy.asarray(held)
    except (TypeError, ValueError):
        array = numpy.asarray(None)
    if array.ndim != 2 or array.size == 0 or array.dtype.kind not in "iufb":
        raise SystemExit(f"the model's {KEY}() gave the {kind} map {name!r} for a picture with the shape {array.shape} and the "
                         f"type {array.dtype}; it is a map of numbers with rows and columns.")
    return array


def _strengths(name, array):
    """Returns a heat map as strengths from 0 to 255: whole numbers as they are, other numbers from 0 to 1 scaled, and
    true as the strongest. Stops the run for a value outside, which would be drawn as full strength without a word."""
    import numpy
    if array.dtype.kind == "b":
        return array.astype(numpy.uint8) * 255
    whole, values = array.dtype.kind in "iu", array.astype(numpy.float64)
    top, slack = (255, 0) if whole else (1, SLACK)
    if not (numpy.isfinite(values).all() and values.min() >= -slack and values.max() <= top + slack):
        raise SystemExit(f"the model's {KEY}() gave the heat map {name!r} with values from {values.min():g} to {values.max():g}; "
                         f"{'whole numbers are strengths from 0 to 255' if whole else 'numbers with decimals go from 0 to 1'}. "
                         f"Scale a map of other values first, as (value - low) / (high - low), with the low and high that "
                         f"PICTURE_HEAT in export_cases.py gives.")
    return values.astype(numpy.uint8) if whole else numpy.rint(255 * numpy.clip(values, 0, 1)).astype(numpy.uint8)


def _map(kind, name, given):
    """Returns one map as the run keeps it: its PNG file's bytes under "png", and the "scale" the model gave with it.

    `given` is the map, or {"map": the map, "scale": how many of the picture's pixels one of its pixels covers, or
    "picture" for a map that covers the picture exactly}. Stops the run for what is no such map, and for areas that are
    not whole class numbers from 0 to 255. The map is packed at once, so a large validation set fits in memory.
    """
    import numpy
    stated = given.get("scale") if isinstance(given, dict) else None
    number = isinstance(stated, (int, float)) and not isinstance(stated, bool) and 0 < stated < float("inf")
    if stated is not None and stated != "picture" and not number:
        raise SystemExit(f"the model's {KEY}() gave the {kind} map {name!r} with the scale {stated!r}; it is a number above 0 "
                         f"or \"picture\".")
    array = _array(kind, name, given.get("map") if isinstance(given, dict) else given)
    if kind == "heat":
        array = _strengths(name, array)
    elif array.dtype.kind == "f" or array.min() < 0 or array.max() > 255:
        raise SystemExit(f"the model's {KEY}() gave the areas map {name!r} for a picture, which holds other values than whole "
                         f"class numbers from 0 to 255.")
    return {"png": runmaps.png(array.astype(numpy.uint8)), **({"scale": stated} if stated is not None else {})}


def _objects(given):
    """Returns a picture's objects as plain values, or stops the run for one without a place or a class name."""
    objects = plain(given)
    for found in objects if isinstance(objects, list) else [None]:
        placed = isinstance(found, dict) and all(isinstance(found.get(key), (int, float)) for key in ("x", "y"))
        if not placed or not isinstance(found.get("cls"), str):
            raise SystemExit(f"the model's {KEY}() gave {found if isinstance(objects, list) else objects!r:.80} where an object "
                             f"belongs; objects are a list, and each has x, y and its class's name under cls.")
    return objects


def _entry(entry):
    """Returns one picture's mapping as the run keeps it: maps packed, everything else as plain values."""
    kept = {}
    for key, held in entry.items():
        if key == "objects":
            kept[key] = _objects(held)
        elif key not in MAPS:
            kept[key] = plain(held)
        elif isinstance(held, dict):
            kept[key] = {str(name): _map(key, name, given) for name, given in held.items()}
        else:
            raise SystemExit(f"the model's {KEY}() gave {key} that are no mapping from an output's name to a map.")
        if key not in MAPS:
            try:
                json.dumps(kept[key], allow_nan=False)
            except (TypeError, ValueError):
                raise SystemExit(f"the model's {KEY}() gave {key} with a value that cannot be saved, such as one that is not a "
                                 f"number or is infinite: {kept[key]!r:.120}.") from None
    return kept


def _method(model):
    """Returns the model's answers method, or None: a layer of the network that has the name is no such method."""
    method = getattr(model, KEY, None)
    return method if callable(method) and not hasattr(method, "forward") else None


def given(model, batch):
    """Returns what `model` gives for each picture of `batch` beside its classes, as a list of mappings of plain
    values and packed maps, or None for a model without an `answers` method.

    Raises SystemExit, naming what is wrong, when the method does not return one mapping per picture or a mapping
    holds a key that KINDS does not list, because such a run could not be shown later.
    """
    method = _method(model)
    if method is None:
        return None
    found = list(method(batch))
    if len(found) != len(batch):
        raise SystemExit(f"the model's {KEY}() returned {len(found)} entries for a batch of {len(batch)} pictures; it "
                         f"returns one mapping per picture, in the batch's order.")
    for entry in found:
        if not isinstance(entry, dict) or set(entry) - set(KINDS):
            raise SystemExit(f"the model's {KEY}() returned {entry!r:.80} for a picture; it returns a mapping with any "
                             f"of the keys {', '.join(KINDS)}.")
    return [_entry(entry) for entry in found]


def rehearse(model, images, device):
    """Asks the model for its answers on the first pictures of `images` once and throws them away, so that a method
    that returns something wrong stops the run before the training and not after it.

    The pictures come as a batch of the same kind as in evaluation.py, and the model predicts their classes first, because a
    method may use what the prediction left behind, such as its attention. The model and the random numbers are left as
    they were.
    """
    import random

    import numpy
    import torch
    from torch.utils.data import DataLoader, Subset

    import runtruths      # it reads this module, so it cannot be imported above
    if _method(model) is None or not len(images):
        return
    was_training, states = model.training, (random.getstate(), numpy.random.get_state())
    model.eval()
    try:
        with torch.no_grad(), torch.random.fork_rng():
            count = min(REHEARSED, len(images))
            for batch, _ in DataLoader(Subset(images, range(count)), batch_size=count):
                batch = batch.to(device)
                model(batch)
                rows = joined([{"item": f"at position {place}"} for place in range(count)], given(model, batch))
                runtruths.tried(rows, images, range(count))
    finally:
        model.train(was_training)
        random.setstate(states[0])
        numpy.random.set_state(states[1])


def joined(rows, answers):
    """Returns the prediction rows, each with its picture's mapping under `answers`; the same rows without any."""
    return rows if answers is None else [{**row, KEY: {"format": FORMAT, **entry}} for row, entry in zip(rows, answers)]
