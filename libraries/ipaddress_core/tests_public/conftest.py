"""Pytest fixtures loading the target ipaddress_core module from KOLMOLIB_CANDIDATE_DIR."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CANDIDATE_DIR = ROOT / "archive" / "gen0_stdlib"


def _resolve_module_file(target: pathlib.Path) -> pathlib.Path:
    target = target.resolve()
    if target.is_file():
        return target
    candidate = target / "ipaddress_core.py"
    if candidate.is_file():
        return candidate
    py_files = sorted(p for p in target.glob("*.py") if p.name != "__init__.py")
    if len(py_files) == 1:
        return py_files[0]
    raise FileNotFoundError(f"Could not locate ipaddress_core.py under {target}")


def load_candidate(target_dir: pathlib.Path, mod_name: str = "_ipaddress_core_target") -> types.ModuleType:
    """Dynamically load an isolated ipaddress_core candidate module."""
    mod_file = _resolve_module_file(target_dir)
    sys.modules.pop(mod_name, None)
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {mod_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def mod() -> types.ModuleType:
    env_dir = os.environ.get("KOLMOLIB_CANDIDATE_DIR")
    target = pathlib.Path(env_dir) if env_dir else DEFAULT_CANDIDATE_DIR
    return load_candidate(target)


@pytest.fixture(scope="session")
def pkg(mod: types.ModuleType) -> types.ModuleType:
    return mod
