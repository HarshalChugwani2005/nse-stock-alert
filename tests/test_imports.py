"""Every module must import. Some are imported lazily inside functions (reports at 09:05 and 15:35),
so a syntax error there would otherwise only show up in the running engine."""
import importlib
import pkgutil
import py_compile
from pathlib import Path

import pytest

import src

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("name", sorted(m.name for m in pkgutil.iter_modules(src.__path__)))
def test_module_imports(name):
    importlib.import_module(f"src.{name}")


@pytest.mark.parametrize("path", ["app.py", "dashboard.py"])
def test_scripts_compile(path):
    py_compile.compile(str(ROOT / path), doraise=True)
