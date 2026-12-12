
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_path(path):
    resolved = Path(path).resolve()
    try:
        return f"./{resolved.relative_to(REPO_ROOT)}"
    except ValueError:
        return str(resolved)


def get_results_dir(subdir=None):
    root = Path(__file__).parent.parent.parent
    results = root / "results"
    if subdir:
        results = results / subdir
    results.mkdir(parents=True, exist_ok=True)
    return results
