"""Where things live: one function per folder, so code, notebooks and tools never build paths by hand.

Three places hold one project: the vault (notes), this code folder (synced with GitHub) and the artifacts folder
(synced with Google Drive). Artifacts are everything that is not code, in four folders and one map:

    project.md                            written by `colabtool map`, never by hand
    data/<dataset>/{source.md,raw,prepared}
    experiments/[<target>/]exp-NNN/run-NNN
    exports/[<target>/]{models/<model id>,inferra}
    scratch/[<target>/]                   smoke runs, notebook output, throwaway figures

On this computer that folder is C:\\Users\\<you>\\ResearchArtifacts\\<project>; on Colab it is the same folder as
seen through the mounted Drive. A target is one detection task in a project that has several (cells, plaques,
colonies); a project with one task leaves TARGETS empty and has no target level.

Reads: the environment variables ARTIFACT_ROOT, DRIVE_ARTIFACTS_DIR and WORK_DATA_DIR when set, whether /content
exists (only a Colab machine has it), and which folders exist on Drive and in the home folder.
Writes or returns: folder paths only; it creates no folder and writes no file.
Used by: train.py, run_eval.py, data.py, datastore.py, both notebooks, tools/run_notebook_local.py, and
tests/test_paths.py, test_notebook_setup.py and test_parity.py.
"""
import os
import re
from pathlib import Path

# Name of this project; the code folder, the artifacts folder and the Drive folder all use it.
PROJECT = "pathology-slide-detection"

# The parent folder of all projects' artifacts, on this computer and on Drive.
ARTIFACTS_PARENT = "ResearchArtifacts"

# Where the mounted Drive appears on a Colab machine.
DRIVE_MOUNT = Path("/content/drive")

# The detection tasks of this project, as lowercase names. Each one is a folder level inside experiments/,
# exports/ and scratch/. Cells and plaques have code here; colonies and viruses are built on their own branches
# and already have runs in the artifacts folder, so their names are listed for the paths to resolve.
TARGETS = ("cells", "plaques", "colonies", "viruses")

# The four folders directly below the artifacts root, plus the generated map; `colabtool lint` reports anything else.
DATA, EXPERIMENTS, EXPORTS, SCRATCH = "data", "experiments", "exports", "scratch"
PROJECT_MAP = "project.md"
# The folder of a dataset that holds its splits, one folder per split; a split folder is written once and never changed.
SPLITS = "splits"
TOP_LEVEL = (PROJECT_MAP, DATA, EXPERIMENTS, EXPORTS, SCRATCH)

# Experiment folders are exp-NNN or the throwaway "scratch"; run folders are run-NNN or smoke-NNN.
EXP_PATTERN = re.compile(r"^(exp-\d{3}|scratch)$")
RUN_PATTERN = re.compile(r"^(run|smoke)-\d{3}$")
# A target is one lowercase folder name. Checked even for a target the project lists, because these names become
# path parts and a name such as ".." would build a path outside the artifacts folder.
TARGET_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$", re.ASCII)
# A dataset name or a model id is one plain folder name: it may hold letters, digits, dots, hyphens and
# underscores, but not a separator, a drive letter, a leading dot (so "." and ".." are refused) or a space at
# either end.
PLAIN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", re.ASCII)


def is_colab():
    """Tells whether this is a Colab machine: only one has /content.

    The one place that answers the question, so the data store and the entry points never disagree about which
    machine they are on. A rented machine works on its own disk and never writes the Drive copy of data/.
    """
    return os.path.isdir("/content")


def project_root():
    """Returns the folder that holds this file: the code folder on this computer, the git clone on Colab."""
    return Path(__file__).resolve().parent


def drive_artifacts_dir(environ=None, mount=DRIVE_MOUNT):
    """Finds this project's artifacts folder on the mounted Drive, or returns None.

    Order: the DRIVE_ARTIFACTS_DIR environment variable; then, for a computer folder synced by the Drive desktop app,
    Othercomputers/<computer name>/ResearchArtifacts/<project> (computer names in alphabetical order); then
    MyDrive/ResearchArtifacts/<project>. The synced computer folder comes first because that is where this computer's
    own copy of the artifacts lives, and the stage scripts and the status probe look there first too.
    """
    environ = os.environ if environ is None else environ
    if environ.get("DRIVE_ARTIFACTS_DIR"):
        return Path(environ["DRIVE_ARTIFACTS_DIR"])
    candidates = sorted((Path(mount) / "Othercomputers").glob(f"*/{ARTIFACTS_PARENT}/{PROJECT}"))
    candidates.append(Path(mount) / "MyDrive" / ARTIFACTS_PARENT / PROJECT)
    return next((c for c in candidates if c.is_dir()), None)  # the first candidate that exists


def artifact_root(environ=None, on_colab=None, mount=DRIVE_MOUNT, home=None):
    """Returns the artifacts folder for this machine.

    Order: the ARTIFACT_ROOT environment variable; on Colab the Drive artifacts folder when Drive is mounted,
    otherwise /content/artifacts (lost when the machine ends); on this computer <home>/ResearchArtifacts/<project>
    when that folder exists, otherwise <project>/artifacts. The arguments exist so tests can set the situation.
    """
    environ = os.environ if environ is None else environ
    # 1. An explicit folder wins
    if environ.get("ARTIFACT_ROOT"):
        return Path(environ["ARTIFACT_ROOT"])
    # 2. On Colab: the Drive folder, or the machine's own disk when Drive is not mounted
    on_colab = is_colab() if on_colab is None else on_colab
    if on_colab:
        synced = drive_artifacts_dir(environ, mount)
        return synced if synced else Path("/content/artifacts")
    # 3. On this computer: the shared folder that Drive syncs, or a git-ignored folder inside the code folder
    shared = Path(home or Path.home()) / ARTIFACTS_PARENT / PROJECT
    return shared if shared.is_dir() else project_root() / "artifacts"


def is_synced(root):
    """Tells whether an artifacts folder is one that Google Drive keeps: false for the two places artifact_root falls
    back to, /content/artifacts (a Colab machine's own disk, lost when it ends) and <code folder>/artifacts (the
    git-ignored folder on this computer), and true for every other folder.

    A test run refuses an unsynced folder unless it was named on purpose, because a reading saved where no other
    computer sees it could not be counted by the next test run.
    """
    if Path(root).as_posix().rstrip("/") == "/content/artifacts":
        return False
    return Path(root).resolve() != (project_root() / "artifacts").resolve()


def work_data_dir(environ=None, on_colab=None, mount=DRIVE_MOUNT, home=None):
    """Returns the folder a session reads and writes datasets in.

    Order: the WORK_DATA_DIR environment variable; /content/data on Colab, the machine's own disk; otherwise the
    artifacts folder's data/. This computer keeps its only copy of a dataset in the artifacts folder, so that one
    organised place holds everything a project produces and nothing sits in an unsynced cache elsewhere; a Colab
    machine still works on its own disk and never writes Drive's data/ (datastore.py enforces that).
    """
    environ = os.environ if environ is None else environ
    if environ.get("WORK_DATA_DIR"):
        return Path(environ["WORK_DATA_DIR"])
    on_colab = is_colab() if on_colab is None else on_colab
    if on_colab:
        return Path("/content/data")
    return artifact_root(environ, on_colab, mount, home) / DATA


def check_target(target):
    """Returns `target` unchanged, or raises ValueError saying why it is not a usable target.

    None means "no target level". Any other value is refused when the project lists no targets, when it is not one
    lowercase plain name, and when the project's TARGETS does not hold it, in that order.
    """
    if target is None:
        return None
    if not TARGETS:
        raise ValueError(f"this project has no targets, so target {target!r} cannot be used; "
                         f"list the project's targets in TARGETS in paths.py, or leave the target out")
    if not isinstance(target, str) or not TARGET_PATTERN.match(target):
        raise ValueError(f"target {target!r} must be one name of lowercase letters, digits and hyphens, "
                         f"starting with a letter or digit, because it becomes a folder name")
    if target not in TARGETS:
        raise ValueError(f"target {target!r} is not one of this project's targets {TARGETS}")
    return target


def check_plain_name(name, what):
    """Returns `name` unchanged, or raises ValueError unless it is one plain folder name; `what` names it in the message."""
    if not isinstance(name, str) or not PLAIN_NAME.match(name):
        raise ValueError(f"{what} {name!r} must be one plain folder name of letters, digits, dots, hyphens and "
                         f"underscores, starting with a letter or digit (no separator, drive letter or outer space)")
    return name


def check_names(exp, run_id):
    """Raises ValueError unless exp looks like exp-NNN (or scratch) and run_id like run-NNN (or smoke-NNN)."""
    if not EXP_PATTERN.match(exp):
        raise ValueError(f"experiment folder {exp!r} must be exp-NNN or scratch")
    if not RUN_PATTERN.match(run_id):
        raise ValueError(f"run id {run_id!r} must be run-NNN or smoke-NNN")
    # A smoke run and the scratch folder belong together, and so do a real run and an exp-NNN folder
    if run_id.startswith("smoke") != (exp == "scratch"):
        raise ValueError("smoke runs live in scratch, and real runs live in an exp-NNN folder")


def _level(folder, root, target):
    """Returns <root>/<folder>[/<target>] after checking the target. The one place the target level is added."""
    base = Path(root or artifact_root()) / folder
    checked = check_target(target)
    return base / checked if checked else base


def experiments_dir(root=None, *, target=None):
    """Returns <root>/experiments[/<target>], which holds the exp-NNN folders."""
    return _level(EXPERIMENTS, root, target)


def exports_dir(root=None, *, target=None):
    """Returns <root>/exports[/<target>], which holds models/ and inferra/."""
    return _level(EXPORTS, root, target)


def scratch_dir(root=None, *, target=None):
    """Returns <root>/scratch[/<target>], which holds smoke runs, notebook output and throwaway figures."""
    return _level(SCRATCH, root, target)


def data_dir(root=None):
    """Returns <root>/data, the parent of every dataset folder. It has no target level: a dataset is shared."""
    return Path(root or artifact_root()) / DATA


def exp_dir(exp, root=None, *, target=None):
    """Returns the folder of one experiment: <root>/experiments[/<target>]/<exp>, or <root>/scratch[/<target>].

    `exp` is kept as the caller's word for "which experiment", so "scratch" still means the throwaway folder, which
    now sits at the top level beside experiments/ instead of inside it.
    """
    if exp == SCRATCH:
        return scratch_dir(root, target=target)
    return experiments_dir(root, target=target) / exp


def run_dir(exp, run_id, root=None, *, target=None):
    """Returns <exp folder>/<run_id> after checking that the two names are valid and fit together."""
    check_names(exp, run_id)
    return exp_dir(exp, root, target=target) / run_id


def figure_dir(notebook, root=None, *, target=None):
    """Returns <root>/scratch[/<target>]/figures/<notebook>, where an exploration notebook saves its pictures."""
    return scratch_dir(root, target=target) / "figures" / notebook


def notebook_out_dir(root=None, *, target=None):
    """Returns <root>/scratch[/<target>]/notebook-out, where a notebook run locally saves its executed copy."""
    return scratch_dir(root, target=target) / "notebook-out"


def model_export_dir(model_id, root=None, *, target=None):
    """Returns <root>/exports[/<target>]/models/<model id>, where a trained model is packaged for use elsewhere.

    A model id is <exp>-<run>, prefixed with the target in a project that has targets, as in plaques-exp-001-run-001.
    """
    return exports_dir(root, target=target) / "models" / check_plain_name(model_id, "model id")


def inferra_export_dir(root=None, *, target=None):
    """Returns <root>/exports[/<target>]/inferra: the pictures, case files and ground truth an Inferra project reads."""
    return exports_dir(root, target=target) / "inferra"


def dataset_dir(name, root=None):
    """Returns <root>/data/<name>, which holds source.md, raw/ and prepared/."""
    return data_dir(root) / check_plain_name(name, "dataset name")


def raw_dir(name, root=None):
    """Returns <root>/data/<name>/raw: the files exactly as downloaded or delivered, and what source.md records."""
    return dataset_dir(name, root) / "raw"


def prepared_dir(name, root=None):
    """Returns <root>/data/<name>/prepared: the unpacked or converted copy, rebuilt from raw/ and never recorded."""
    return dataset_dir(name, root) / "prepared"


def split_dir(root, dataset, name):
    """Returns <root>/data/<dataset>/splits/<name>: the folder of one split, which splitfolder.py writes and reads.

    A `root` of None means this machine's artifacts folder. The dataset name and the split name must each be one
    plain folder name, so a name such as ".." cannot build a path outside the dataset's folder.
    """
    return dataset_dir(dataset, root) / SPLITS / check_plain_name(name, "split name")
