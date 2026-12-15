"""The maps a model gives for a picture, kept in one file beside the run's predictions.

A map is a small picture that covers the model's whole input picture: a heat map, such as how much the model looked at
each place, or areas, the number of a class for each place. Thousands of them as single files would be slow to copy
through Google Drive, so every map of a predictions file goes into one zip file beside it, as an 8-bit grey PNG:
`predictions/validation.model.jsonl.gz` has its maps in `predictions/validation.model.maps.zip`, and the line of a
picture names each of its maps there. The zip file is written before the lines that name its maps.

Reads: the rows of a predictions file, whose `answers` may hold maps as PNG bytes. Writes or returns: the zip file,
and the rows with each map replaced by its name and checksum.
Used by: trainformat.py and run_eval.py, which save their predictions with write_predictions, runanswers.py, runtruths.py and
tests/test_runmaps.py.
"""
import hashlib
import os
import struct
import zipfile
import zlib
from pathlib import Path

import rundata

KINDS = ("heat", "areas")                  # the keys of `answers` that hold maps, one under each output's name
SUFFIX = ".maps.zip"                       # in place of .jsonl.gz
STAMP = (1980, 1, 1, 0, 0, 0)              # one fixed time for every entry, so the same maps give the same file


def path_for(predictions):
    """Returns the path of the maps file that belongs to a predictions file."""
    return predictions.with_name(predictions.name.removesuffix(".jsonl.gz") + SUFFIX)


def png(array):
    """Returns a 2-D array of whole numbers from 0 to 255 as the bytes of an 8-bit grey PNG."""
    height, width = array.shape

    def chunk(name, data):
        """One part of a PNG file: its length, name, data and checksum."""
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    # Each row starts with a 0, which says that it is stored without a filter
    rows = b"".join(b"\0" + array[line].tobytes() for line in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def pixels(content):
    """Returns the 2-D array that `png` packed into these bytes. It reads only what `png` writes: one block of rows, each
    stored without a filter."""
    import numpy
    width, height = struct.unpack(">II", content[16:24])
    (length,) = struct.unpack(">I", content[33:37])          # the picture data follows the 33 bytes of the header
    rows = numpy.frombuffer(zlib.decompress(content[41:41 + length]), dtype=numpy.uint8)
    return rows.reshape(height, width + 1)[:, 1:]            # without the 0 that starts each row


def separated(row, place, keep):
    """Returns a prediction row with each map replaced by {"file": its name, "sha256", "scale" when it has one}, and calls
    keep(name, the map's PNG bytes) for each.

    `place` is the row's place in the file; a name is that place, the kind and the map's place, such as
    000012.heat.1.png. The checksum ties the line to its map: a run with other maps has another predictions file. A row
    without maps is returned as it is, and the given row is not changed.
    """
    answers, named = row.get("answers") or {}, {}
    for kind in KINDS:
        for number, (output, held) in enumerate((answers.get(kind) or {}).items(), 1):
            name, content = f"{place:06d}.{kind}.{number}.png", held["png"]
            keep(name, content)
            rest = {key: value for key, value in held.items() if key != "png"}
            named.setdefault(kind, {})[output] = {"file": name, "sha256": hashlib.sha256(content).hexdigest(), **rest}
    return {**row, "answers": {**answers, **named}} if named else row


def write_predictions(path, rows):
    """Writes a predictions file as rundata.write_predictions does, after the file of the maps its rows hold, if any.

    Both files are written beside their place first and then renamed, so a reader never sees half a file, and the maps
    go to the disk one by one. The same rows give the same files. The given rows are not changed.
    """
    path = Path(path)
    place = path_for(path)
    temporary, written = place.with_name(place.name + ".tmp"), []
    place.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED) as archive:     # a PNG is compressed already
            def keep(name, content):
                """Adds one map to the file."""
                archive.writestr(zipfile.ZipInfo(name, STAMP), content)
                written.append(name)

            ordered = [separated(row, number, keep) for number, row in enumerate(sorted(rows, key=lambda row: row["item"]))]
        if written:
            os.replace(temporary, place)
    finally:
        temporary.unlink(missing_ok=True)
    rundata.write_predictions(path, ordered)
    if not written:
        place.unlink(missing_ok=True)      # the maps of earlier lines belong to no line any more
