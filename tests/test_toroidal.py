"""Rastanawi and Rote's 25 classes of toroidal groups (Table 6): each class's order, directional group and pattern of
mirrors and glide reflections, as built in four_d_vertex_generator.toroidal."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from four_d_vertex_generator.generation import group_elements, group_order
from four_d_vertex_generator.library import named_symmetry
from four_d_vertex_generator.toroidal import CLASSES, toroidal_name, torus_closure, torus_signature

M, G = "mirror", "glide"
# class -> (size of the directional group, pattern of reflections), as the paper defines the class
EXPECTED = {
    "trans": (1, {}), "flip": (2, {}),
    "swapm_pm": (2, {"S-": M}), "swapm_pg": (2, {"S-": G}), "swapm_cm": (2, {"S-": M}),
    "swapp_pm": (2, {"S+": M}), "swapp_pg": (2, {"S+": G}), "swapp_cm": (2, {"S+": M}),
    "fullswap_p2mm": (4, {"S+": M, "S-": M}), "fullswap_p2mg": (4, {"S+": M, "S-": G}),
    "fullswap_p2gm": (4, {"S+": G, "S-": M}), "fullswap_p2gg": (4, {"S+": G, "S-": G}),
    "fullswap_c2mm": (4, {"S+": M, "S-": M}),
    "refl_pm": (2, {"H": M}), "refl_pg": (2, {"H": G}), "refl_cm": (2, {"H": M}),
    "fullrefl_p2mm": (4, {"H": M, "V": M}), "fullrefl_p2mg": (4, {"H": M, "V": G}),
    "fullrefl_p2gg": (4, {"H": G, "V": G}), "fullrefl_c2mm": (4, {"H": M, "V": M}),
    "swapturn": (4, {}),
    "full_p4mmu": (8, {"H": M, "V": M, "S+": M, "S-": M}), "full_p4gmu": (8, {"H": G, "V": G, "S+": M, "S-": M}),
    "full_p4mms": (8, {"H": M, "V": M, "S+": M, "S-": M}), "full_p4gms": (8, {"H": M, "V": M, "S+": G, "S-": G}),
}
CHIRAL = {"trans", "flip", "swapm_pm", "swapm_pg", "swapm_cm", "swapp_pm", "swapp_pg", "swapp_cm", "fullswap_p2mm",
          "fullswap_p2mg", "fullswap_p2gm", "fullswap_p2gg", "fullswap_c2mm"}


def test_there_are_25_classes() -> None:
    assert set(CLASSES) == set(EXPECTED) and len(CLASSES) == 25


def _cases(key: str, top: int = 6):
    c = CLASSES[key]
    for params in itertools.product(*[range(-3, top) if p == "s" else range(0, top) for p in c.params]):
        if c.valid(*params):
            yield params


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_class_matches_the_paper(key: str) -> None:
    c = CLASSES[key]
    cases = list(_cases(key))
    assert cases, key
    for params in cases:
        order, ndir, pattern = torus_signature(torus_closure(c.build(*params)))
        assert (order, ndir, pattern) == (c.order(*params), *EXPECTED[key]), (key, params)


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_matrix_group(key: str) -> None:
    c = CLASSES[key]
    params = next(_cases(key))
    action = named_symmetry(toroidal_name(key, *params))
    assert group_order(action) == c.order(*params)
    dets = {round(np.linalg.det(g)) for g in group_elements(action, 5000)}
    assert dets == ({1} if key in CHIRAL else {1, -1})


def test_named_duo_groups_are_these_classes() -> None:
    same = [("duoprism_3_4", "fullrefl_p2mm", (4, 3)), ("duoprism_5_5_extended", "full_p4mmu", (5,)),
            ("duoantiprism_5_5_glide_extended", "full_p4gms", (5,)), ("duoantiprism_5_5_extended", "full_p4mms", (5,)),
            ("duoantiprism_3_3_io_extended", "full_p4gmu", (3,))]
    for name, key, params in same:
        assert group_order(named_symmetry(name)) == CLASSES[key].order(*params)


def test_out_of_range_parameters_are_refused() -> None:
    with pytest.raises(ValueError):
        named_symmetry("toroidal_fullrefl_p2mm_1_1")
    with pytest.raises(ValueError):
        named_symmetry("toroidal_swapturn_2_0")


def test_right_tubical_groups_are_the_mirror_images() -> None:
    # (Rastanawi and Rote's 22 tubical families: the 11 left ones and their mirror images, keeping a right Hopf bundle)
    from four_d_vertex_generator.library import _quaternion_left_matrix, _quaternion_right_matrix
    units = ((0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    rights = [_quaternion_right_matrix(q) for q in units]
    lefts = [_quaternion_left_matrix(q) for q in units]

    def pure(elements, others):
        return sum(all(np.allclose(g @ x, x @ g) for x in others) for g in elements)
    for family, n in (("icosahedral_cyclic", 2), ("octahedral_dihedral", 2), ("tetrahedral_cyclic_index3", 1)):
        left = group_elements(named_symmetry(f"h4_tubical_{family}_{n}"), 100_000)
        right = group_elements(named_symmetry(f"h4_tubical_right_{family}_{n}"), 100_000)
        assert len(left) == len(right)
        assert (pure(left, rights), pure(left, lefts)) == (pure(right, lefts), pure(right, rights))
        assert pure(left, rights) != pure(left, lefts)


def test_bowers_kingdoms() -> None:
    from four_d_vertex_generator.toroidal import bowers_kingdom

    assert bowers_kingdom("toroidal_trans_3_6_0") == 4          # dukipic-type: axis-aligned lattice
    assert bowers_kingdom("toroidal_trans_3_4_0") == 6          # kigyroic: oblique
    assert bowers_kingdom("toroidal_swapturn_3_0") == 4         # iodippic
    assert bowers_kingdom("toroidal_swapturn_3_3") == 4         # iodugypic
    assert bowers_kingdom("toroidal_swapturn_3_2") == 6         # bigyroic G3,2: the 13,5-bigyro
    assert CLASSES["swapturn"].order(3, 2) == 4 * 13
    assert bowers_kingdom("toroidal_swapm_pm_3_4") == 5
    assert bowers_kingdom("toroidal_fullrefl_p2mm_3_4") == 4
    kingdoms = {bowers_kingdom(toroidal_name("trans", m, n, s)) for m in range(1, 7) for n in range(1, 7)
                for s in range(-3, 4) if CLASSES["trans"].valid(m, n, s)}
    assert kingdoms == {4, 5, 6}                                 # kigyroic: the oblique translation groups
