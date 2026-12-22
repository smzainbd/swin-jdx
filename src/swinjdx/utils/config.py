"""
Config loader — src/swinjdx/utils/config.py

Loads configs/default.yaml and configs/class_taxonomy.yaml into plain dicts.
Resolves the repository root cleanly regardless of whether this module lives at
`src/swinjdx/utils/config.py` (4 levels deep) or `src/utils/config.py` (3 levels deep).
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs" / "default.yaml").is_file() or (parent / "configs" / "class_taxonomy.yaml").is_file():
            return parent
    # Fallback: <root>/src/swinjdx/utils/config.py -> parents[3]
    return here.parents[3] if len(here.parents) > 3 else here.parent


def load_config(path: str | os.PathLike[str] | None = None) -> dict:
    if path is None:
        path = _find_repo_root() / "configs" / "default.yaml"

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Config not found at {path}. Create configs/default.yaml first "
            "before running any script or notebook."
        )

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    return cfg


def load_class_taxonomy(path: str | os.PathLike[str] | None = None) -> dict:
    """Loads the fixed 14-class taxonomy (SwinJDX plan Section 1.2a)."""
    if path is None:
        path = _find_repo_root() / "configs" / "class_taxonomy.yaml"

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Class taxonomy not found at {path}. This must be written verbatim "
            "from Section 1.2a — it is NOT derived from the CSV."
        )

    with open(path, "r", encoding="utf-8") as f:
        taxonomy = yaml.safe_load(f)

    assert len(taxonomy["local_classes"]) == 14, (
        f"Expected 14 local classes per the fixed taxonomy, found "
        f"{len(taxonomy['local_classes'])} — check configs/class_taxonomy.yaml."
    )

    mapped = set(taxonomy.get("chexpert_mapping", {}).keys())
    expected = set(taxonomy["local_classes"])
    assert mapped == expected, (
        f"chexpert_mapping keys don't match local_classes exactly — "
        f"missing: {expected - mapped}, extra: {mapped - expected}. "
        "Fix configs/class_taxonomy.yaml before running M7."
    )
    return taxonomy
