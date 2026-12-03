"""Opens the standard dialog to choose a folder or pictures and prints the chosen paths as JSON.

The server runs this in its own process (slideviewer.sources.choose_paths), so the dialog's window
never shares a thread with the server. Usage: python -m slideviewer.dialog folder|files
"""

from __future__ import annotations

import json
import sys

KINDS = ("folder", "files")
# The suffixes the viewer opens (slideviewer.images); repeated here so the dialog starts without OpenSlide.
PATTERNS = "*.png *.jpg *.jpeg *.svs *.tif *.tiff *.ndpi *.mrxs *.scn *.bif *.vms *.svslide"


def choose(kind: str) -> list[str]:
    """Show the dialog in front of other windows and return the paths chosen, or [] when cancelled."""
    import tkinter
    from tkinter import filedialog

    root = tkinter.Tk()
    root.withdraw()  # no empty main window, only the dialog
    root.attributes("-topmost", True)  # in front of the browser that asked for it
    root.update()
    try:
        if kind == "folder":
            chosen = filedialog.askdirectory(parent=root, title="Add a folder of images", mustexist=True)
            return [chosen] if chosen else []
        chosen = filedialog.askopenfilenames(
            parent=root, title="Add images", filetypes=[("Pictures and slides", PATTERNS), ("All files", "*.*")]
        )
        return list(chosen)
    finally:
        root.destroy()


def main(argv: list[str]) -> int:
    """Print the chosen paths as a JSON list; exit with 2 for an unknown kind."""
    if len(argv) != 1 or argv[0] not in KINDS:
        print(f"usage: python -m slideviewer.dialog {'|'.join(KINDS)}", file=sys.stderr)
        return 2
    print(json.dumps(choose(argv[0])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
