
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.energy.run_ltr_cpr import _load_state_dict


ROOT = Path(__file__).resolve().parents[2]


def array_sha256(array):
    import hashlib

    value = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
    digest = hashlib.sha256()
    digest.update(str(value.shape).encode("utf-8"))
    digest.update(value.tobytes())
    return digest.hexdigest()


def one_manifest(results_dir, predicate, label):
    matches = []
    for path in sorted(Path(results_dir).glob("*_manifest.json")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if "summary" in manifest and predicate(manifest):
            matches.append((path, manifest))
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one {label} manifest in {results_dir}; "
            f"found {len(matches)}")
    return matches[0]


def resolve_artifact(manifest_path, value):
    raw = str(value).replace("\\", "/")
    path = Path(raw)
    candidates = [path] if path.is_absolute() else [
        ROOT / path,
        manifest_path.parent / path.name,
        manifest_path.parent / "models" / path.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        f"cannot resolve artifact {value!r} from {manifest_path}")


def load_linear(path, feature_dim):
    state = _load_state_dict(path)
    model = nn.Linear(feature_dim, 1)
    if state["weight"].dtype == torch.float64:
        model = model.double()
    model.load_state_dict(state)
    return model


def base_cpr_checkpoints(method, load, seed):
    source_dir = ROOT / "results" / f"energy_load{load}_cpr"
    manifest_path, manifest = one_manifest(
        source_dir,
        lambda value: (
            value.get("method") == method
            and value.get("config", {}).get("load") == load
            and value.get("config", {}).get("seed") == seed
            and not value.get("cpr", {}).get("skipped", False)
        ),
        f"{method}+CPR load={load} seed={seed}",
    )
    return manifest_path, {
        "base": resolve_artifact(
            manifest_path, manifest["artifacts"]["base_checkpoint"]),
        "cpr": resolve_artifact(
            manifest_path, manifest["artifacts"]["cpr_checkpoint"]),
    }


def spo_base_cpr_checkpoints(results_dir, load, seed):
    manifest_path, manifest = one_manifest(
        results_dir,
        lambda value: (
            value.get("method") == "spo"
            and value.get("config", {}).get("load") == load
            and value.get("config", {}).get("seed") == seed
            and not value.get("cpr", {}).get("skipped", False)
        ),
        f"SPO+CPR load={load} seed={seed}",
    )
    return manifest_path, manifest, {
        "base": resolve_artifact(
            manifest_path, manifest["artifacts"]["base_checkpoint"]),
        "cpr": resolve_artifact(
            manifest_path, manifest["artifacts"]["cpr_checkpoint"]),
    }
