"""Pytest fixtures loading the target mini_dsl_family directory from KOLMOLIB_CANDIDATE_DIR."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_FAMILY_DIR = ROOT / "archive" / "gen0_uncompressed"
MEMBER_NAMES = (
    "kv_stencil",
    "tag_filter",
    "cron_span",
    "ver_constraint",
    "csv_schema",
    "route_tmpl",
)


def load_family(family_dir: pathlib.Path) -> types.SimpleNamespace:
    """Load `basis.py` and the 6 member modules from `family_dir` cleanly."""
    fdir = family_dir.resolve()
    basis_path = fdir / "basis.py"
    if not basis_path.is_file():
        raise FileNotFoundError(f"Missing basis.py in {fdir}")

    for name in ("basis", *MEMBER_NAMES):
        sys.modules.pop(name, None)

    basis_spec = importlib.util.spec_from_file_location("basis", str(basis_path))
    if basis_spec is None or basis_spec.loader is None:
        raise ImportError(f"Cannot load basis spec from {basis_path}")
    basis_mod = importlib.util.module_from_spec(basis_spec)
    sys.modules["basis"] = basis_mod
    basis_spec.loader.exec_module(basis_mod)

    loaded: dict[str, types.ModuleType] = {"basis": basis_mod}
    for name in MEMBER_NAMES:
        mod_path = fdir / f"{name}.py"
        if not mod_path.is_file():
            raise FileNotFoundError(f"Missing member module {name}.py in {fdir}")
        spec = importlib.util.spec_from_file_location(name, str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load member spec from {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        loaded[name] = mod

    return types.SimpleNamespace(**loaded)


@pytest.fixture(scope="session")
def family() -> types.SimpleNamespace:
    env_dir = os.environ.get("KOLMOLIB_CANDIDATE_DIR")
    target_dir = pathlib.Path(env_dir) if env_dir else DEFAULT_FAMILY_DIR
    return load_family(target_dir)
