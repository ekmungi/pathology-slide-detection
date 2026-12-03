"""Runs a notebook on a local Jupyter kernel one cell at a time, printing each cell's output, so problems show up before the notebook goes to Colab.

Reads: the notebook named on the command line, and the project's paths.py for the artifacts folder.
Writes or returns: each code cell's output, printed as it runs; the executed copy of the notebook in the artifacts
folder's scratch/notebook-out/ (never in the code folder, so no output is committed); exit code 1 when a cell fails.
Used by: Anant or Claude at stage 2 and stage 4, with `uv run --extra local python tools/run_notebook_local.py
notebooks/<name>.ipynb`, and tests/test_run_notebook_local.py.
"""
import argparse
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so the project's paths.py can be imported
import paths  # noqa: E402


def default_out_path(notebook, label="local", root=None):
    """Returns <artifact root>/scratch/notebook-out/<name>.<label>.ipynb, where the artifact root is paths.artifact_root()."""
    base = Path(root) if root else paths.artifact_root()
    return base / "scratch" / "notebook-out" / f"{Path(notebook).stem}.{label}.ipynb"


def render_output(output):
    """Returns the printable text of one notebook cell output (stream text, a result, or an error message)."""
    kind = output.get("output_type")
    if kind == "stream":
        return output.get("text", "")
    if kind in ("execute_result", "display_data"):
        return output.get("data", {}).get("text/plain", "")  # a picture prints only its text form
    if kind == "error":
        return f"{output.get('ename')}: {output.get('evalue')}\n"
    return ""


def run_notebook(path, cwd, out_path=None, timeout=300, echo=print):
    """Executes every code cell of the notebook at `path` in order on one kernel and returns 0, or 1 when a cell fails.

    Args:
        path: notebook file to run.
        cwd: working directory of the kernel (relative imports and data paths resolve from here).
        out_path: where to write the executed copy; defaults to default_out_path(path).
        timeout: seconds allowed per cell.
        echo: function used to print progress; replaced in tests.
    """
    # 1. Read the notebook and prepare the kernel in the given working directory
    path = Path(path)
    out_path = Path(out_path) if out_path else default_out_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(cwd)}})
    status = 0
    # 2. Run the code cells in order, printing each one's output, and stop at the first that fails
    with client.setup_kernel():
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            echo(f"--- cell {index + 1}")
            try:
                client.execute_cell(cell, index)
            except CellExecutionError:
                status = 1
            for output in cell.outputs:
                echo(render_output(output).rstrip("\n"))
            if status:
                break
    # 3. Save the executed copy, outputs included, even after a failure
    nbformat.write(notebook, out_path)
    echo(f"wrote {out_path}")
    return status


def main(argv=None):
    """Command line entry point: run_notebook_local.py notebook.ipynb [--cwd DIR] [--out FILE]."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook")
    parser.add_argument("--cwd", default=None, help="kernel working directory; defaults to the notebook's folder")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    cwd = args.cwd or str(Path(args.notebook).resolve().parent)
    return run_notebook(args.notebook, cwd, args.out)


if __name__ == "__main__":
    sys.exit(main())
