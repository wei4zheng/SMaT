"""Resolve the source checkout without installing it."""
import sys
from importlib import import_module
from pathlib import Path

PACKAGE = "neighbor_evidence"
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
sys.modules.setdefault("rich", None)


def module(name):
    return import_module(f"{PACKAGE}.{name}")
