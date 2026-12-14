"""The duoprism and duoantiprism groups (Bowers's ortho-toroidal kingdom): orders, and the polytopes they keep."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.spatial import cKDTree

from four_d_vertex_generator.generation import group_elements, group_order
from four_d_vertex_generator.library import available_symmetries, named_symmetry

ORDERS = {
    # duoprism p, q (p = 3, q = 4; p = q = 3 for the swap extensions)
    "duoprism_3_4": 48,                  # dippic [3,2,4]
    "duoprism_3_4_ki": 24,               # kidippic [3,2,4]+
    "duoprism_3_4_pro1": 24,             # prodippic [3+,2,4]
    "duoprism_3_4_pro2": 24,             # prodippic [3,2,4+]
    "duoprism_3_4+": 12,                 # dukipic [3+,2,4+]
    "duoprism_3_3_extended": 72,         # exdippic [[3,2,3]]
    "duoprism_3_3_ki_extended": 36,      # [[3,2,3]]+
    "duoprism_3_3_chiral_extended": 18,  # [[3+,2,3+]]
    # duoantiprism m, n
    "duoantiprism_3_4": 96,              # dappic [6,2+,8]
    "duoantiprism_3_4_pro1": 48,         # prodappic
    "duoantiprism_3_4_pro2": 48,
    "duoantiprism_3_4_duki": 24,         # dukappic
    "duoantiprism_3_4_io": 48,           # iodappic
    "duoantiprism_5_5_extended": 400,    # exdappic [[10,2+,10]]
    "duoantiprism_5_5_glide_extended": 400,  # exadapic
    "duoantiprism_5_5_io_extended": 200,     # exiodappic
}


@pytest.mark.parametrize("name, order", sorted(ORDERS.items()))
def test_orders(name: str, order: int) -> None:
    assert group_order(named_symmetry(name)) == order


def test_chiral_groups_are_rotations() -> None:
    for name in ("duoprism_3_4_ki", "duoprism_3_4+", "duoprism_3_3_ki_extended", "duoantiprism_3_4_duki"):
        assert all(np.linalg.det(g) > 0 for g in group_elements(named_symmetry(name), 1000))


def test_all_listed_duo_groups_build() -> None:
    names = [n for n in available_symmetries() if n.startswith(("duoprism_", "duoantiprism_"))]
    assert {"duoantiprism_2_2_extended", "duoantiprism_6_6_io_extended", "duoprism_6_6_ki_extended"} <= set(names)
    for name in names:
        assert group_order(named_symmetry(name)) is not None


def _keeps(name: str, V: np.ndarray) -> bool:
    t = cKDTree(V)
    return all(t.query(V @ g.T)[0].max() < 1e-8 for g in group_elements(named_symmetry(name), 1000))


def _duoantiprism(m: int, n: int) -> np.ndarray:
    return np.array([[np.cos(i * np.pi / m), np.sin(i * np.pi / m), np.cos(j * np.pi / n), np.sin(j * np.pi / n)]
                     for i in range(2 * m) for j in range(2 * n) if (i + j) % 2 == 0])


def test_duoantiprism_groups_keep_the_duoantiprism() -> None:
    V = _duoantiprism(3, 4)
    for suffix in ("", "_pro1", "_pro2", "_duki", "_io"):
        assert _keeps(f"duoantiprism_3_4{suffix}", V)
    # exdappic is the n,n-duoantiprism's whole symmetry; exadapic is another group of the same order
    assert _keeps("duoantiprism_4_4_extended", _duoantiprism(4, 4))
    assert not _keeps("duoantiprism_4_4_glide_extended", _duoantiprism(4, 4))


def test_grand_antiprism_has_exadapic_symmetry() -> None:
    # the 600-cell minus two completely orthogonal rings of 10, the rings put in the coordinate planes
    phi = (1 + 5 ** 0.5) / 2
    V = {tuple(v) for i in range(4) for s in (1, -1) for v in [np.eye(4)[i] * s]}
    V |= set(itertools.product((0.5, -0.5), repeat=4))
    base = (phi / 2, 0.5, 1 / (2 * phi), 0.0)
    even = [p for p in itertools.permutations(range(4))
            if sum(p[i] > p[j] for i in range(4) for j in range(i + 1, 4)) % 2 == 0]
    for p in even:
        for sg in itertools.product((1, -1), repeat=4):
            v = [0.0] * 4
            for k in range(4):
                v[p[k]] = base[k] * sg[k]
            V.add(tuple(np.round(v, 12)))
    V = np.array(sorted(V))
    e1 = np.array([1.0, 0, 0, 0])
    e2 = np.array(base) - base[0] * e1
    e2 /= np.linalg.norm(e2)
    Q, _ = np.linalg.qr(np.column_stack([e1, e2, np.eye(4)]))
    X = V @ np.column_stack([e1, e2, Q[:, 2], Q[:, 3]])
    on2 = np.isclose(np.hypot(X[:, 2], X[:, 3]), 1)
    th = np.arctan2(X[on2, 3], X[on2, 2]).min()
    c, s = np.cos(-th), np.sin(-th)
    X[:, 2:] = X[:, 2:] @ np.array([[c, -s], [s, c]]).T
    ga = X[~(np.isclose(np.hypot(X[:, 0], X[:, 1]), 1) | on2)]
    assert len(ga) == 100
    assert _keeps("duoantiprism_5_5_glide_extended", ga)
    assert not _keeps("duoantiprism_5_5_extended", ga)
