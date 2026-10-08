"""data / modeling / evaluation may depend on core, never on each other."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "wildfire"
FORBIDDEN = {
    "core": {"wildfire.data", "wildfire.modeling", "wildfire.evaluation"},
    "data": {"wildfire.modeling", "wildfire.evaluation"},
    "modeling": {"wildfire.data", "wildfire.evaluation"},
    "evaluation": {"wildfire.data", "wildfire.modeling"},
}


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize("package", sorted(FORBIDDEN))
def test_package_boundaries(package: str) -> None:
    violations = []
    for f in (SRC / package).rglob("*.py"):
        for imp in _imports(f):
            if any(imp == bad or imp.startswith(bad + ".") for bad in FORBIDDEN[package]):
                violations.append(f"{f.relative_to(SRC)} imports {imp}")
    assert not violations, violations
