"""The 7 pyramidal axial groups G3 x {+x4} (Rastanawi-Rote Table 15): orders, the fixed axis, and the UI picker."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from four_d_vertex_generator.library import PYRAMIDAL_GROUPS, fundamental_chamber_roots, named_symmetry

ORDERS = {
    "pyramidal_icosahedral": 120, "pyramidal_icosahedral_chiral": 60, "pyramidal_octahedral": 48,
    "pyramidal_octahedral_chiral": 24, "pyramidal_pyritohedral": 24, "pyramidal_tetrahedral": 24,
    "pyramidal_tetrahedral_chiral": 12,
}


def _elements(name: str) -> list[np.ndarray]:
    gens = [np.asarray(g) for g in named_symmetry(name).generators]
    seen: dict[tuple, np.ndarray] = {}
    todo = [np.eye(4)]
    while todo:
        x = todo.pop()
        key = tuple(np.round(x, 6).ravel())
        if key not in seen:
            seen[key] = x
            todo += [g @ x for g in gens]
    return list(seen.values())


@pytest.mark.parametrize("name", sorted(PYRAMIDAL_GROUPS))
def test_pyramidal_group(name: str) -> None:
    els = _elements(name)
    assert len(els) == ORDERS[name] == PYRAMIDAL_GROUPS[name][2]
    roots = fundamental_chamber_roots(name)
    axis = np.linalg.solve(roots, np.array([0.0, 0.0, 0.0, 1.0]))       # the point off the first three mirrors only
    assert all(np.allclose(m @ axis, axis) for m in els)                 # one fixed axis: no element flips it
    dets = {round(float(np.linalg.det(m))) for m in els}
    assert dets == ({1} if name.endswith("chiral") else {1, -1})
    inversion = any(np.allclose(m @ m, np.eye(4)) and np.isclose(np.trace(m), -2.0) for m in els)
    assert inversion == (name in ("pyramidal_icosahedral", "pyramidal_octahedral", "pyramidal_pyritohedral"))


def test_pyramidal_in_prism_picker() -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=300)
    at.run()
    next(w for w in at.selectbox if w.label == "Symmetry family").set_value("prism").run()
    assert not at.exception
    sub = next(w for w in at.selectbox if w.label == "Subgroup")
    assert "Pyramidal [5,3] = ±I × {+x4} (flat orbits)" in sub.options
    sub.set_value("pyramidal_octahedral").run()
    assert not at.exception
    assert any("group order 48" in c.value for c in at.caption)
