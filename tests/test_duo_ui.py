"""The duoprism and duoantiprism pickers offer every group of the families, in both tabs."""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app.py"


def _family(at: AppTest, key: str | None = None):
    return next(w for w in at.selectbox if w.label == "Symmetry family" and (key is None or w.key == key))


def test_main_tab_duoprism_and_duoantiprism_pickers() -> None:
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    _family(at).set_value("duoprism").run()
    assert not at.exception
    labels = next(w for w in at.selectbox if w.label == "Subgroup").options     # (the labels shown)
    assert "Kidippic [3,2,3]+ (chiral)" in labels and "Prodippic [3+,2,3]" in labels
    assert "Dukipic [3+,2,3+] (rotations only)" in labels and "Chiral exdippic [[3,2,3]]+" in labels
    _family(at).set_value("duoantiprism").run()
    assert not at.exception
    sub = next(w for w in at.selectbox if w.label == "Subgroup")
    assert sub.options == ["Dappic [10,2+,10]", "Prodappic (mirrors in the 10-gon's plane only)",
                           "Dukappic (rotations only)", "Iodappic (half-turns and glides)", "Exdappic [[10,2+,10]]",
                           "Exadapic (the grand antiprism's symmetry at 5-5)", "Exiodappic"]
    for name, order in (("duoantiprism_5_5_glide_extended", 400), ("duoantiprism_5_5_io", 100)):
        sub.set_value(name).run()
        assert not at.exception
        assert any(f"group order {order}" in c.value for c in at.caption)
        sub = next(w for w in at.selectbox if w.label == "Subgroup")


def test_nonconvex_tab_duoantiprism_family() -> None:
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    at.selectbox(key="nc_family").set_value("duoantiprism").run()
    assert not at.exception
    sub = next(w for w in at.selectbox if w.label == "Subgroup" and (w.key or "").startswith("nc_subgroup_duoantiprism"))
    assert "Exadapic (the grand antiprism's symmetry at 5-5)" in sub.options


def test_toroidal_family_in_both_tabs() -> None:
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    _family(at).set_value("toroidal").run()
    assert not at.exception
    klass = next(w for w in at.selectbox if w.key == "main_toroidal_class")
    assert len(klass.options) == 25
    klass.set_value("fullswap_p2gg").run()
    at.number_input(key="main_toroidal_fullswap_p2gg_m").set_value(3).run()
    at.number_input(key="main_toroidal_fullswap_p2gg_n").set_value(2).run()
    assert not at.exception
    assert any("toroidal_fullswap_p2gg_3_2" in c.value and "group order 48" in c.value for c in at.caption)
    assert any("kingdom 5" in c.value for c in at.caption)
    # out of range: the paper's range is shown and a default used
    at.selectbox(key="main_toroidal_class").set_value("swapturn").run()
    at.number_input(key="main_toroidal_swapturn_a").set_value(2).run()
    at.number_input(key="main_toroidal_swapturn_b").set_value(0).run()
    assert not at.exception and any("outside the class's range" in w.value for w in at.warning)
    at.selectbox(key="nc_family").set_value("toroidal").run()
    assert not at.exception
    assert len(at.selectbox(key="nc_toroidal_class").options) == 25


def test_tubical_right_hopf_bundle_in_both_tabs() -> None:
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    _family(at).set_value("h4_tubical").run()
    at.radio(key="main_tubical_side").set_value("right").run()
    assert not at.exception
    assert any("h4_tubical_right_" in c.value and "group order" in c.value for c in at.caption)
    at.selectbox(key="nc_family").set_value("h4_tubical").run()
    at.radio(key="nc_tubical_side").set_value("right").run()
    assert not at.exception
