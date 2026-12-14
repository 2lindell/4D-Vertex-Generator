"""The mirror images of the enantiomorphic polyhedral groups (Rastanawi and Rote, Table 10)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from four_d_vertex_generator.generation import group_elements
from four_d_vertex_generator.library import MIRROR_POLYHEDRAL_GROUPS, named_symmetry

ORDERS = {"ixitic_mirror": 1440, "ixoic_mirror": 2880, "oxitic_mirror": 576}


def _keys(name: str) -> set[tuple]:
    return {tuple(np.round(m, 5).ravel()) for m in group_elements(named_symmetry(name))}


@pytest.mark.parametrize("name", sorted(MIRROR_POLYHEDRAL_GROUPS))
def test_mirror_group(name: str) -> None:
    mirror, base = _keys(name), _keys(MIRROR_POLYHEDRAL_GROUPS[name])
    assert len(mirror) == len(base) == ORDERS[name]
    assert mirror != base                       # a different group: the other one of the enantiomorphic pair


def test_mirror_groups_in_picker() -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=300)
    at.run()
    family = next(w for w in at.selectbox if w.label == "Symmetry family")
    for fam, name, order in (("f4", "oxitic_mirror", 576), ("h4", "ixitic_mirror", 1440)):
        family.set_value(fam).run()
        sub = next(w for w in at.selectbox if w.label == "Subgroup")
        sub.set_value(name).run()
        assert not at.exception
        assert any(f"group order {order}" in c.value for c in at.caption)
        assert not any("chamber" in w.value and "not" in w.value for w in at.warning)
        family = next(w for w in at.selectbox if w.label == "Symmetry family")
