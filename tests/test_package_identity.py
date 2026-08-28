from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path


def test_routeinfra_is_the_only_public_python_namespace() -> None:
    root = Path(__file__).resolve().parent.parent
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))

    assert metadata["project"]["name"] == "routeinfra"
    assert importlib.util.find_spec("routeinfra") is not None
    assert importlib.util.find_spec("aiframework") is None
