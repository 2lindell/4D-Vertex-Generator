from __future__ import annotations

from functools import lru_cache

import itertools

import numpy as np

from .generation import _finite_group_elements
from .symmetry import SymmetryAction


def _identity() -> np.ndarray:
    return np.eye(4)


def _quaternion_left_matrix(quaternion: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = quaternion
    return np.array(
        [[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]],
        dtype=float,
    )


def _quaternion_right_matrix(quaternion: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = quaternion
    return np.array(
        [[w, -x, -y, -z], [x, w, z, -y], [y, -z, w, x], [z, y, -x, w]],
        dtype=float,
    )


def _quaternion_pair_matrix(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> np.ndarray:
    """Matrix for the quaternion action [left, right]: x -> conjugate(left) x right."""
    conjugate_left = (left[0], -left[1], -left[2], -left[3])
    return _quaternion_right_matrix(right) @ _quaternion_left_matrix(conjugate_left)


def _h4_icosian_chiral_generators() -> list[np.ndarray]:
    """Rotation subgroup (order 7200) of H4 on standard 600-cell icosian coordinates."""
    binary_icosahedral = (
        (-0.809016994374947, -0.309016994374947, 0.0, 0.5),
        (0.809016994374947, -0.309016994374947, 0.0, -0.5),
    )
    return [_quaternion_left_matrix(q) for q in binary_icosahedral] + [
        _quaternion_right_matrix(q) for q in binary_icosahedral
    ]


def _h4_icosian_generators() -> list[np.ndarray]:
    """Full H4 (order 14400) on standard 600-cell icosian coordinates.

    This is a different basis/embedding than "h4" (built from Coxeter simple
    roots), so a vertex set using the classic (0,+-1,+-phi,+-1/phi)-style
    600-cell coordinates matches this candidate rather than "h4" directly.
    """
    return _h4_icosian_chiral_generators() + [np.diag([1.0, -1.0, -1.0, -1.0])]


def _h4_polyhedral_product_generators(
    left: tuple[tuple[float, float, float, float], ...],
    right: tuple[tuple[float, float, float, float], ...],
) -> list[np.ndarray]:
    """Generate a quaternion-pair subgroup in the standard icosian basis."""
    return [_quaternion_left_matrix(q) for q in left] + [
        _quaternion_right_matrix(q) for q in right
    ]


# A genuine order-10 element of the binary icosahedral group 2I (a 5-fold
# icosahedral rotation lifted to its double cover, so its quaternion order is
# 10 rather than 5). Verified by BFS closure: 2I has exactly 24 such elements.
_ICOSIAN_ORDER_TEN = (0.809016994374947, -0.309016994374947, 0.0, -0.5)


def _h4_icosahedral_tubical_generators(n: int, *, dihedral: bool) -> list[np.ndarray]:
    """Return the icosahedral cyclic/dihedral tubical group generators."""
    if n < 1 or (dihedral and n < 2):
        raise ValueError("Cyclic tubical groups require n >= 1; dihedral groups require n >= 2")

    binary_icosahedral = (
        (-0.809016994374947, -0.309016994374947, 0.0, 0.5),
        (0.809016994374947, -0.309016994374947, 0.0, -0.5),
    )
    axis = np.asarray(_ICOSIAN_ORDER_TEN[1:], dtype=float)
    axis /= np.linalg.norm(axis)
    angle = np.pi / n
    step = (float(np.cos(angle)), *(np.sin(angle) * axis))
    generators = [_quaternion_left_matrix(q) for q in binary_icosahedral]
    generators.append(_quaternion_right_matrix(step))
    if dihedral:
        generators.append(_quaternion_right_matrix((0.0, 0.0, 1.0, 0.0)))
    return generators


def _h4_polyhedral_tubical_generators(family: str, n: int) -> list[np.ndarray]:
    """Return tetrahedral or octahedral tubical group generators from Table 2."""
    minimum_n = {
        "tetrahedral_cyclic": 1,
        "tetrahedral_cyclic_index3": 1,
        "tetrahedral_dihedral": 2,
        "octahedral_cyclic": 1,
        "octahedral_cyclic_index2": 1,
        "octahedral_dihedral": 2,
        "octahedral_dihedral_index2_4n": 2,
        "octahedral_dihedral_index2_2n": 2,
        "octahedral_dihedral_index6_6n": 1,
    }
    if family not in minimum_n:
        raise ValueError(f"Unknown tetrahedral/octahedral tubical family '{family}'")
    if n < minimum_n[family]:
        raise ValueError(f"{family} requires n >= {minimum_n[family]}")

    one = (1.0, 0.0, 0.0, 0.0)
    i = (0.0, 1.0, 0.0, 0.0)
    j = (0.0, 0.0, 1.0, 0.0)
    omega = (-0.5, 0.5, 0.5, 0.5)
    inverse_sqrt_two = 1.0 / np.sqrt(2.0)
    i_octahedral = (0.0, 0.0, inverse_sqrt_two, inverse_sqrt_two)

    def e(order: int) -> tuple[float, float, float, float]:
        angle = np.pi / order
        return (float(np.cos(angle)), float(np.sin(angle)), 0.0, 0.0)

    def pair(
        left: tuple[float, float, float, float],
        right: tuple[float, float, float, float] = one,
    ) -> np.ndarray:
        return _quaternion_pair_matrix(left, right)

    if family == "tetrahedral_cyclic":
        return [pair(i), pair(omega), pair(one, e(n))]
    if family == "tetrahedral_cyclic_index3":
        return [pair(i), pair(one, e(n)), pair(omega, e(3 * n))]
    if family == "tetrahedral_dihedral":
        return [pair(i), pair(omega), pair(one, e(n)), pair(one, j)]
    if family == "octahedral_cyclic":
        return [pair(i_octahedral), pair(omega), pair(one, e(n))]
    if family == "octahedral_cyclic_index2":
        return [pair(i), pair(omega), pair(one, e(n)), pair(i_octahedral, e(2 * n))]
    if family == "octahedral_dihedral":
        return [pair(i_octahedral), pair(omega), pair(one, e(n)), pair(one, j)]
    if family == "octahedral_dihedral_index2_4n":
        return [
            pair(i),
            pair(omega),
            pair(one, e(n)),
            pair(one, j),
            pair(i_octahedral, e(2 * n)),
        ]
    if family == "octahedral_dihedral_index2_2n":
        return [pair(i), pair(omega), pair(one, e(n)), pair(i_octahedral, j)]
    return [
        pair(i),
        pair(j),
        pair(one, e(n)),
        pair(i_octahedral, j),
        pair(omega, e(3 * n)),
    ]


def _pentagonal_swirl_generators() -> list[np.ndarray]:
    """Z10 x Z10 pentagonal swirl subgroup of H4 (icosian basis, order 50).

    Independent left/right multiplication by an order-10 element of 2I. This
    is a genuine subgroup of h4/h4_icosian. Splitting a 600-cell-derived
    vertex set by this action traces its pentagonal swirl rings.
    """
    return [
        _quaternion_left_matrix(_ICOSIAN_ORDER_TEN),
        _quaternion_right_matrix(_ICOSIAN_ORDER_TEN),
    ]


def _pentagonal_swirl_ring_generators() -> list[np.ndarray]:
    """Single Z10 (order 10) one-sided icosian multiplication.

    This is the subgroup whose orbits are exactly the 12 rings of 10 vertices
    that partition the classic 600-cell (right-coset decomposition of 2I by
    a Z10 subgroup).
    """
    return [_quaternion_right_matrix(_ICOSIAN_ORDER_TEN)]


def _h4_swirlprism_chiral_generators() -> list[np.ndarray]:
    """Order-600 chiral "small swirlprism" subgroup of H4 (icosian basis).

    Left multiplication by the full 2I (icosahedral rotation double cover)
    combined with right multiplication by a single genuine 2I order-10
    element. Vertex-transitive on the classic 600-cell -- i.e. it genuinely
    shares the 600-cell's vertices, matching the "small swirlprism" [5,3:5]
    construction.
    """
    return _h4_icosahedral_tubical_generators(5, dihedral=False)


def _h4_swirlprism_generators() -> list[np.ndarray]:
    """Full order-1200 "small swirlprism" subgroup of H4 (icosian basis)."""
    return _h4_icosahedral_tubical_generators(5, dihedral=True)


def h4_swirlprism_anchor_seed() -> np.ndarray:
    """Return a verified seed that aligns exactly with a classic 600-cell vertex.

    This seed generates all 120 vertices of the 600-cell under h4_icosian,
    and is the anchor point used by `h4_swirlprism_predefined_seed` to
    explore the small swirlprism's main-ring/cross-ring structure.
    """
    return np.array([1.0, 0.0, 0.0, 0.0])


@lru_cache(maxsize=1)
def _h4_swirlprism_ring_basis() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cross_ring_one, cross_ring_two, main_ring) directions at the anchor seed.

    The main ring is the pentagonal-swirl ring through the anchor (its Z10
    Hopf fibre), so points on it have the order-5 stabilizer and give 240
    vertices under h4_swirlprism, returning to a 600-cell every 18 degrees.

    The cross rings are the great circles fixed pointwise by the five
    half-turns in the anchor's stabilizer. They lie perpendicular to the main
    ring, 36 degrees apart around it, so every point on them has a stabilizer
    of order 2 and gives 600 vertices under h4_swirlprism. The two returned
    are adjacent, ordered so that (anchor, main_ring, cross_ring_one,
    cross_ring_two) is positively oriented; with that orientation, moving
    forward on one is the symmetry image of moving backward on the other.
    """
    seed = h4_swirlprism_anchor_seed()
    fibre_step = _quaternion_right_matrix(_ICOSIAN_ORDER_TEN) @ seed
    main_ring = fibre_step - np.dot(fibre_step, seed) * seed
    main_ring /= np.linalg.norm(main_ring)

    generator_data = tuple(g.tobytes() for g in _h4_swirlprism_generators())
    elements = _finite_group_elements(generator_data, 5000)
    if elements is None:
        raise RuntimeError("h4_swirlprism closure did not converge")

    axes: list[np.ndarray] = []
    for element in elements:
        if (
            np.allclose(element @ seed, seed, atol=1e-8)
            and not np.allclose(element, np.eye(4), atol=1e-8)
            and np.allclose(element @ element, np.eye(4), atol=1e-8)
        ):
            eigvals, eigvecs = np.linalg.eigh((element + element.T) / 2.0)
            fixed = eigvecs[:, np.isclose(eigvals, 1.0)].T
            fixed = fixed - np.outer(fixed @ seed, seed)
            axis = fixed[np.argmax(np.linalg.norm(fixed, axis=1))]
            axes.append(axis / np.linalg.norm(axis))
    if len(axes) != 5:
        raise RuntimeError(f"Expected 5 half-turn cross rings at the anchor, found {len(axes)}")

    cross_one = max(axes, key=lambda axis: abs(axis[2]))
    cross_one = cross_one * np.sign(cross_one[2])
    cos_step = np.cos(np.deg2rad(36.0))
    cross_two = next(
        sign * axis
        for axis in axes
        for sign in (1.0, -1.0)
        if np.isclose(np.dot(cross_one, sign * axis), cos_step)
        and np.linalg.det(np.array([seed, main_ring, cross_one, sign * axis])) > 0
    )
    return cross_one, cross_two, main_ring


def h4_swirlprism_predefined_seed(
    cross_ring_one_degrees: float,
    cross_ring_two_degrees: float,
    main_ring_degrees: float,
) -> np.ndarray:
    """Move the verified 120-point anchor seed along its cross rings and main ring.

    Each angle rotates the seed within the plane of the anchor and one ring
    direction, applied in the order cross ring 1, cross ring 2, main ring.
    """
    anchor = h4_swirlprism_anchor_seed()
    cross_ring_one, cross_ring_two, main_ring = _h4_swirlprism_ring_basis()
    seed = anchor.copy()

    for angle_degrees, direction in (
        (cross_ring_one_degrees, cross_ring_one),
        (cross_ring_two_degrees, cross_ring_two),
        (main_ring_degrees, main_ring),
    ):
        angle = np.deg2rad(angle_degrees)
        cosine, sine = np.cos(angle), np.sin(angle)
        seed_component = float(np.dot(seed, anchor))
        direction_component = float(np.dot(seed, direction))
        seed = (
            seed
            + (cosine - 1.0) * (seed_component * anchor + direction_component * direction)
            + sine * (seed_component * direction - direction_component * anchor)
        )

    seed = seed / np.linalg.norm(seed)
    # Rotations by multiples of 90 degrees leave ~1e-16 floating-point residue.
    seed[np.abs(seed) < 1e-12] = 0.0
    return seed


def _swap(i: int, j: int) -> np.ndarray:
    m = np.eye(4)
    m[[i, j]] = m[[j, i]]
    return m


def _sign_flip(i: int) -> np.ndarray:
    m = np.eye(4)
    m[i, i] = -1.0
    return m


def _cycle() -> np.ndarray:
    m = np.zeros((4, 4))
    m[0, 3] = 1.0
    m[1, 0] = 1.0
    m[2, 1] = 1.0
    m[3, 2] = 1.0
    return m


def _reverse_coordinates() -> np.ndarray:
    m = np.zeros((4, 4))
    m[0, 3] = 1.0
    m[1, 2] = 1.0
    m[2, 1] = 1.0
    m[3, 0] = 1.0
    return m


def _planar_rotation(order: int) -> np.ndarray:
    angle = 2.0 * np.pi / order
    cosine, sine = np.cos(angle), np.sin(angle)
    matrix = np.eye(4)
    matrix[:2, :2] = ((cosine, -sine), (sine, cosine))
    return matrix


def _planar_reflection(start: int) -> np.ndarray:
    matrix = np.eye(4)
    matrix[start + 1, start + 1] = -1.0
    return matrix


def _duoprism_generators(p: int, q: int, extended: bool) -> list[np.ndarray]:
    generators = [_identity(), _planar_rotation(p), np.block([
        [np.eye(2), np.zeros((2, 2))],
        [np.zeros((2, 2)), _planar_rotation(q)[:2, :2]],
    ])]
    if extended:
        generators.extend((_planar_reflection(0), _planar_reflection(2)))
    return generators


def _with_inversion(generators: list[np.ndarray]) -> list[np.ndarray]:
    return [*generators, -_identity()]


def _duoprism_factor_swap() -> np.ndarray:
    matrix = np.zeros((4, 4))
    matrix[0, 2] = 1.0
    matrix[1, 3] = 1.0
    matrix[2, 0] = 1.0
    matrix[3, 1] = 1.0
    return matrix


def _duoprism_orders() -> tuple[tuple[int, int], ...]:
    return tuple((p, q) for p in range(3, 7) for q in range(p, 7))


def _duoantiprism_orders() -> tuple[tuple[int, int], ...]:
    return tuple((m, n) for m in range(2, 7) for n in range(m, 7))


def _torus_element(e: int, d: int, swap: bool, a: float, b: float) -> np.ndarray:
    """(alpha, beta) -> (e alpha + a, d beta + b) on the planes (x1, x2) and (x3, x4), after swapping them if `swap`.

    alpha and beta are the angles in the two planes (the duoprism's torus); e, d = +-1 reflect them."""
    matrix = np.zeros((4, 4))
    for k, (sign, angle) in enumerate(((e, a), (d, b))):
        c, s_ = np.cos(angle), np.sin(angle)
        matrix[2 * k:2 * k + 2, 2 * k:2 * k + 2] = np.array([[c, -s_ * sign], [s_, c * sign]])
    return matrix @ _duoprism_factor_swap() if swap else matrix


def _torus_group(m: int, n: int, rule, swaps: bool = False) -> list[np.ndarray]:
    """A few generators of the group of torus maps (e, d, swap, i pi/m, j pi/n) that `rule(e, d, swap, i, j)` keeps.

    The duoprism family's groups (Bowers's ortho-toroidal kingdom) are such groups: which reflections and which steps
    of the 2m x 2n grid of angles they hold, and whether they swap the two planes (m = n)."""
    elements = [
        _torus_element(e, d, bool(s), i * np.pi / m, j * np.pi / n)
        for e in (1, -1) for d in (1, -1) for s in ((0, 1) if swaps else (0,))
        for i in range(2 * m) for j in range(2 * n) if rule(e, d, s, i, j)
    ]
    # (a small generating set: an element not yet reached is added, the closure redone)
    def key(g: np.ndarray) -> tuple:
        return tuple(np.round(g, 8).ravel())
    gens: list[np.ndarray] = []
    reached = {key(np.eye(4))}
    for g in elements:
        if key(g) in reached:
            continue
        gens.append(g)
        frontier = [np.eye(4)]
        reached = {key(np.eye(4))}
        while frontier:
            nxt = []
            for h in frontier:
                for x in gens:
                    y = x @ h
                    k = key(y)
                    if k not in reached:
                        reached.add(k)
                        nxt.append(y)
            frontier = nxt
    if len(reached) != len(elements):
        raise ValueError(f"torus rule does not give a group ({len(reached)} reached, {len(elements)} listed)")
    return [_identity(), *gens]


# Bowers's names for the duoprism and duoantiprism groups (ortho-toroidal kingdom), as rules on the torus grid. The
# duoprism groups use the grid of steps pi/p, pi/q with even steps only; the duoantiprism (m, n) groups the
# 2m x 2n grid's checkerboard (i + j even), the m,n-duoantiprism being the alternated 2m,2n-duoprism.
_DUO_RULES = {
    # duoprism p, q
    "ki": (lambda e, d, s, i, j: i % 2 == 0 and j % 2 == 0 and e == d, False),          # kidippic [p,2,q]+
    "ki_extended": (lambda e, d, s, i, j: i % 2 == 0 and j % 2 == 0 and e == d, True),  # [[p,2,p]]+
    # duoantiprism m, n
    "dappic": (lambda e, d, s, i, j: (i + j) % 2 == 0, False),                          # [2m,2+,2n], +c2mm
    "pro1": (lambda e, d, s, i, j: (i + j) % 2 == 0 and e == 1, False),                  # prodappic, |cm
    "pro2": (lambda e, d, s, i, j: (i + j) % 2 == 0 and d == 1, False),
    "duki": (lambda e, d, s, i, j: (i + j) % 2 == 0 and e == 1 and d == 1, False),       # dukappic, rotations
    "io": (lambda e, d, s, i, j: (i + j) % 2 == 0 and (i % 2 == 0) == (e == d), False),  # iodappic, +p2gg
    "extended": (lambda e, d, s, i, j: (i + j) % 2 == 0, True),                          # exdappic, X+p4mmS
    "glide_extended": (lambda e, d, s, i, j: (i + j + (e != d) + s) % 2 == 0, True),     # exadapic, X+p4gmS
    "io_extended": (lambda e, d, s, i, j: (i + j) % 2 == 0 and (i % 2 == 0) == (e == d), True),  # exiodappic
}


def _coxeter_roots(edges: tuple[tuple[int, int, int], ...]) -> np.ndarray:
    gram = np.eye(4)
    for left, right, label in edges:
        value = -np.cos(np.pi / label)
        gram[left, right] = value
        gram[right, left] = value
    return np.linalg.cholesky(gram)


def _coxeter_reflections(edges: tuple[tuple[int, int, int], ...]) -> list[np.ndarray]:
    roots = _coxeter_roots(edges)
    identity = np.eye(4)
    return [identity - 2.0 * np.outer(root, root) for root in roots]


def _coxeter_rotation_generators(
    edges: tuple[tuple[int, int, int], ...],
) -> list[np.ndarray]:
    reflections = _coxeter_reflections(edges)
    return [reflections[0] @ reflection for reflection in reflections[1:]]


def _a4_rotoreflection_generators() -> list[np.ndarray]:
    """The iodecaic group [[3,3,3]+]: order 120, {even sigma} U {-sigma for odd sigma}.

    A4's rotations (the even permutations) with one odd permutation times the central inversion, -r0: a rotoreflection,
    not a reflection. (A4's rotations with a reflection would generate all of A4, the pennic group.) The group has no
    reflections and does not contain -1.
    """
    edges = ((0, 1, 3), (1, 2, 3), (2, 3, 3))
    return [*_coxeter_rotation_generators(edges), -_coxeter_reflections(edges)[0]]


def _f4_rotoreflection_generators() -> list[np.ndarray]:
    """The iocontic group [[3,4,3]+]: order 1152, F4's rotations and F4's reflections times the 24-cell/dual swap.

    F4's rotations with r0 composed with the diagram automorphism (the swap of the 24-cell and its dual). (F4's rotations
    with a reflection alone would generate all of F4, the icoic group.) The group has no reflections.
    """
    edges = ((0, 1, 3), (1, 2, 4), (2, 3, 3))
    return [*_coxeter_rotation_generators(edges), _coxeter_reflections(edges)[0] @ _coxeter_diagram_automorphism(edges)]


def _f4_icopyritic_generators() -> list[np.ndarray]:
    """The icopyritic group [3,4,3+]: order 576, keeping one class of F4's reflections (12 mirrors) and the rotations
    r2 r3 of the other end of the diagram."""
    r = _coxeter_reflections(((0, 1, 3), (1, 2, 4), (2, 3, 3)))
    return [r[0], r[1], r[2] @ r[3]]


def _d4_triality_generators(*, chiral: bool) -> list[np.ndarray]:
    """D4 = [3^1,1,1] extended by its diagram's triality (the permutations of its three legs), in D4's own Coxeter
    basis: the group [3,4,3] (order 1152), here keeping D4's mirrors and chamber; chiral: its rotations [3,4,3]+ (576).

    The leg swap (legs 0 and 2) is a determinant -1 isometry, the leg 3-cycle a rotation; the chiral group takes D4's
    rotations, the 3-cycle, and the swap composed with a reflection.
    """
    edges = ((0, 1, 3), (1, 2, 3), (1, 3, 3))
    roots = _coxeter_roots(edges)

    def automorphism(perm: list[int]) -> np.ndarray:
        return roots[perm].T @ np.linalg.inv(roots.T)

    swap = automorphism([2, 1, 0, 3])
    cycle = automorphism([2, 1, 3, 0])
    reflections = _coxeter_reflections(edges)
    if chiral:
        return [*_coxeter_rotation_generators(edges), cycle, swap @ reflections[0]]
    return [*reflections, swap, cycle]


def _reflection_chamber_roots(name: str) -> np.ndarray:
    """The simple roots (unit, as rows) of a finite reflection group given by its elements, ordered along its Coxeter
    diagram (a path, from the end whose bond is largest): a chamber in the group's own coordinates."""
    from .generation import group_elements

    normals = []
    for g in group_elements(named_symmetry(name), 20000):
        if np.linalg.det(g) < 0:
            w, v = np.linalg.eig(g)
            if np.sum(np.abs(w - 1) < 1e-6) == 3:
                n = np.real(v[:, np.argmin(np.abs(w + 1))])
                normals.append(n / np.linalg.norm(n))
    generic = np.array([1.0, np.sqrt(2.0), np.sqrt(3.0), np.pi])
    positive = []
    for n in normals:
        n = n if n @ generic > 0 else -n
        if not any(np.allclose(n, m, atol=1e-8) for m in positive):
            positive.append(n)
    positive = np.array(positive)
    # (simple roots: the positive roots that are not positive combinations of the others)
    from scipy.optimize import nnls

    simple = []
    for i, n in enumerate(positive):
        others = np.delete(positive, i, axis=0)
        _, residual = nnls(others.T, n)
        if residual > 1e-7:
            simple.append(n)
    simple = np.array(simple)
    if len(simple) != 4:
        raise ValueError(f"{name}: found {len(simple)} simple roots")
    gram = simple @ simple.T
    bonded = [[j for j in range(4) if j != i and gram[i, j] < -1e-8] for i in range(4)]
    ends = [i for i in range(4) if len(bonded[i]) == 1]
    start = min(ends, key=lambda i: gram[i, bonded[i][0]])          # (the end with the largest bond, e.g. the 5)
    order, prev = [start], None
    while len(order) < 4:
        nxt = [j for j in bonded[order[-1]] if j != prev and j not in order]
        if not nxt:
            raise ValueError(f"{name}: Coxeter diagram is not a path")
        prev = order[-1]
        order.append(nxt[0])
    return simple[order]


def _coxeter_diagram_automorphism(
    edges: tuple[tuple[int, int, int], ...],
) -> np.ndarray:
    roots = _coxeter_roots(edges)
    permutation = np.arange(4)[::-1]
    return roots[permutation].T @ np.linalg.inv(roots.T)


def _b4_ionic_generators() -> list[np.ndarray]:
    swaps = [_swap(0, 1), _swap(1, 2), _swap(2, 3)]
    sign_flips = [_sign_flip(index) for index in range(4)]
    three_cycles = [swaps[0] @ swaps[1], swaps[1] @ swaps[2]]
    return [_identity(), *sign_flips, *three_cycles]


def _h4_ionic_generators() -> list[np.ndarray]:
    """[(5,3)+,2]: chiral icosahedral rotations times the prism reflection (order 120)."""
    reflections = _coxeter_reflections(((0, 1, 5), (1, 2, 3), (2, 3, 2)))
    return [
        reflections[0] @ reflections[1],
        reflections[1] @ reflections[2],
        reflections[3],
    ]


# The polyhedral prism groups by the community's names, each {(g, 1): g in K1} u {(g, z): g in K2} with K1 a 3D
# polyhedral group on the first three coordinates, z the prism mirror on the fourth, and K2 = K1 (prisms) or a coset
# of K1 in a larger polyhedral group (alterprisms and antiprisms). Built on signed permutations of (x1, x2, x3) and
# carried to the Coxeter basis of their base's reflection group, [4,3,2] (b4_prismatic_octahedral) or [3,3,2]
# (b4_prismatic_tetrahedral), so they share its chamber (each is normalised by it, so the chamber is a shape domain).
POLYHEDRAL_PRISM_GROUPS: dict[str, tuple[str, str, int, int]] = {
    "procupic": ("O", "O", 48, 4),          # [[4,3]+,2]: snub cube prism
    "pyripic": ("Th", "Th", 48, 4),         # [4,3+,2]: pyritosnub cube prism
    "pyrapic": ("Th", "Oh-Th", 48, 4),      # [4,(3,2)+]: pyritosnub alterprism
    "protepic": ("T", "T", 24, 3),          # [[3,3]+,2]: snub tetrahedral prism
    "tetappic": ("Td", "Oh-Td", 48, 3),     # [3,3⩫2]: tetrahedral antiprism's
    "protetapic": ("T", "O-T", 24, 3),      # [[3,3]⩫2]: snub tetrahedral gyroprism
    "kitetapic": ("T", "Th-T", 24, 3),      # [3,3⩫2]+: snub tetrahedral alterprism
}


# The pyramidal axial groups G3 x {+x4} (Rastanawi-Rote Table 15): a 3D point group on the first three
# coordinates that fixes the fourth axis, so every orbit lies in one hyperplane x4 = const (a flat polyhedron).
# Generated in the Coxeter basis of the [p,3,2] prism group by words in its first three reflections, so they
# share that chamber. Each entry: (p, kind, order); kind "full" = r0, r1, r2; "chiral" = r0 r1, r1 r2;
# "pyrito" = r0, r1 r2 ([4,3+], which holds the central inversion of the 3D part).
PYRAMIDAL_GROUPS: dict[str, tuple[int, str, int]] = {
    "pyramidal_icosahedral": (5, "full", 120),         # +-I x {+x4}: [3,5] pyramid
    "pyramidal_icosahedral_chiral": (5, "chiral", 60),  # +I x {+x4}: [3,5]+ pyramid
    "pyramidal_octahedral": (4, "full", 48),           # +-O x {+x4}: [3,4] pyramid
    "pyramidal_octahedral_chiral": (4, "chiral", 24),   # +O x {+x4}: [3,4]+ pyramid
    "pyramidal_pyritohedral": (4, "pyrito", 24),        # +-T x {+x4}: [+3,4] pyramid
    "pyramidal_tetrahedral": (3, "full", 24),           # TO x {+x4}: [3,3] pyramid
    "pyramidal_tetrahedral_chiral": (3, "chiral", 12),  # +T x {+x4}: [3,3]+ pyramid
}


def _pyramidal_generators(name: str) -> list[np.ndarray]:
    p, kind, _ = PYRAMIDAL_GROUPS[name]
    r0, r1, r2, _ = _coxeter_reflections(((0, 1, p), (1, 2, 3), (2, 3, 2)))
    return {"full": [r0, r1, r2], "chiral": [r0 @ r1, r1 @ r2], "pyrito": [r0, r1 @ r2]}[kind]


def _signed_permutations_3d() -> list[np.ndarray]:
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for row in range(3):
                m[row, perm[row]] = signs[row]
            out.append(m)
    return out


def _polyhedral_3d(name: str) -> list[np.ndarray]:
    """Elements of a 3D group of the octahedral family by name (Oh, O, Td, T, Th, or a difference such as Oh-Td)."""
    if "-" in name:
        first, second = name.split("-")
        remove = {tuple(np.round(m, 6).ravel()) for m in _polyhedral_3d(second)}
        return [m for m in _polyhedral_3d(first) if tuple(np.round(m, 6).ravel()) not in remove]

    def even_perm(m):
        perm = [int(np.flatnonzero(m[row])[0]) for row in range(3)]
        return sum(perm[i] > perm[j] for i in range(3) for j in range(i + 1, 3)) % 2 == 0

    def even_signs(m):
        return int((m < 0).sum()) % 2 == 0

    tests = {
        "Oh": lambda m: True,
        "O": lambda m: np.linalg.det(m) > 0,
        "Td": even_signs,
        "T": lambda m: even_signs(m) and even_perm(m),
        "Th": even_perm,
    }
    return [m for m in _signed_permutations_3d() if tests[name](m)]


def _polyhedral_prism_generators(name: str) -> list[np.ndarray]:
    k1, k2, order, base = POLYHEDRAL_PRISM_GROUPS[name]
    elements = []
    for part, sign in ((k1, 1.0), (k2, -1.0)):
        for g in _polyhedral_3d(part):
            m = np.zeros((4, 4))
            m[:3, :3] = g
            m[3, 3] = sign
            elements.append(m)
    # The base chamber's mirrors in these coordinates (a-p-b-3-c, d the prism mirror): for [4,3,2] x3 = 0, x2 = x3,
    # x1 = x2; for [3,3,2] x2 = x3, x1 = x2, x2 = -x3. Carried onto the Coxeter basis's simple roots by the orthogonal
    # map Q with Q n_k = r_k.
    s = 1.0 / np.sqrt(2.0)
    normals = (np.array([[0.0, 0.0, 1.0, 0.0], [0.0, s, -s, 0.0], [s, -s, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
               if base == 4 else
               np.array([[0.0, s, -s, 0.0], [s, -s, 0.0, 0.0], [0.0, s, s, 0.0], [0.0, 0.0, 0.0, 1.0]]))
    roots = _coxeter_roots(((0, 1, base), (1, 2, 3), (2, 3, 2)))
    roots = roots / np.linalg.norm(roots, axis=1)[:, None]
    q = roots.T @ np.linalg.inv(normals.T)
    if not np.allclose(q @ q.T, np.eye(4), atol=1e-9):
        raise RuntimeError(f"the [{base},3,2] chamber does not match the Coxeter basis")
    elements = [q @ m @ q.T for m in elements]
    # A small generating set: elements added while they enlarge the group generated so far.
    gens: list[np.ndarray] = []
    size = 1
    for m in elements:
        trial = _closure_size([*gens, m])
        if trial > size:
            gens.append(m)
            size = trial
        if size == order:
            break
    if size != order:
        raise RuntimeError(f"{name}: generated {size} elements, expected {order}")
    return gens


def _closure_size(gens: list[np.ndarray]) -> int:
    seen = {tuple(np.round(np.eye(4), 6).ravel())}
    todo = [np.eye(4)]
    while todo:
        g = todo.pop()
        for s in gens:
            h = s @ g
            key = tuple(np.round(h, 6).ravel())
            if key not in seen:
                seen.add(key)
                todo.append(h)
    return len(seen)


def _dihedral_chamber_roots(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Simple roots of the dihedral group generated by a 2pi/order rotation and a y-flip.

    The mirrors of that group lie at angles k*pi/order, so its chamber is the
    wedge between angle 0 and pi/order.
    """
    angle = np.pi / order
    return np.array([0.0, 1.0]), np.array([np.sin(angle), -np.cos(angle)])


def _duoprism_chamber_roots(p: int, q: int) -> np.ndarray:
    """Simple roots matching the mirrors produced by `_duoprism_generators`."""
    p0, p1 = _dihedral_chamber_roots(p)
    q0, q1 = _dihedral_chamber_roots(q)
    roots = np.zeros((4, 4))
    roots[0, :2], roots[1, :2] = p0, p1
    roots[2, 2:], roots[3, 2:] = q0, q1
    return roots


def _hyperoctahedral_chamber_roots() -> np.ndarray:
    """Simple roots of the signed-permutation B4 in standard coordinates ([3,3,4] order)."""
    s = 1.0 / np.sqrt(2.0)
    return np.array(
        [
            [s, -s, 0.0, 0.0],
            [0.0, s, -s, 0.0],
            [0.0, 0.0, s, -s],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def fundamental_chamber_roots(name: str) -> np.ndarray | None:
    """Return simple roots (as rows) for a built-in spherical Coxeter chamber.

    The roots are expressed in the same coordinate basis as the generators of
    `named_symmetry(name)`, so `np.linalg.solve(roots, coords)` gives a seed
    whose distances to the group's mirrors are proportional to `coords`.
    """
    edges_by_name = {
        "a4": ((0, 1, 3), (1, 2, 3), (2, 3, 3)),
        "b4": ((0, 1, 3), (1, 2, 3), (2, 3, 4)),
        "d4": ((0, 1, 3), (1, 2, 3), (1, 3, 3)),
        "f4": ((0, 1, 3), (1, 2, 4), (2, 3, 3)),
        "h4": ((0, 1, 5), (1, 2, 3), (2, 3, 3)),
        "b4_prismatic_octahedral": ((0, 1, 4), (1, 2, 3), (2, 3, 2)),
        "b4_prismatic_tetrahedral": ((0, 1, 3), (1, 2, 3), (2, 3, 2)),
        "h4_prismatic": ((0, 1, 5), (1, 2, 3), (2, 3, 2)),
        **{prism: ((0, 1, spec[3]), (1, 2, 3), (2, 3, 2)) for prism, spec in POLYHEDRAL_PRISM_GROUPS.items()},
        **{pyr: ((0, 1, spec[0]), (1, 2, 3), (2, 3, 2)) for pyr, spec in PYRAMIDAL_GROUPS.items()},
    }
    normalized_name = name.strip().lower()
    if normalized_name == "hyperoctahedral":
        return _hyperoctahedral_chamber_roots()
    if normalized_name == "h4_icosian":
        return _reflection_chamber_roots("h4_icosian")
    if normalized_name.startswith("duoprism_"):
        parts = normalized_name.removeprefix("duoprism_").split("_")
        if len(parts) == 2 and all(part.isdigit() for part in parts):
            p, q = (int(part) for part in parts)
            if 2 <= p <= 12 and 2 <= q <= 12:
                return _duoprism_chamber_roots(p, q)
        return None
    edges = edges_by_name.get(normalized_name)
    return None if edges is None else _coxeter_roots(edges)


# Alternative names that resolve to another built-in symmetry. They remain
# accepted everywhere a name is taken, but are hidden from pickers and
# symmetry detection so the same group is not listed several times.
SYMMETRY_ALIASES: dict[str, str] = {
    "a4_basic": "a4",
    "a4_chiral": "a4+",
    # [[3,3,3]+] and [[3,3,3]]+ are the same order-120 chiral group.
    "a4_extended_chiral": "a4_chiral_extended",
    "b4_basic": "b4",
    "b4_chiral": "b4+",
    "b4_extended": "hyperoctahedral",
    "b4_chiral_extended": "b4+",
    "d4_basic": "d4",
    "d4_chiral": "d4+",
    "f4_basic": "f4",
    "f4_chiral": "f4+",
    "h4_basic": "h4",
    "h4_chiral": "h4+",
    # H4 has no index-2 reflection subgroup; these historical names were
    # always identical to the prismatic groups.
    "h4_half": "h4_prismatic",
    "h4_half_chiral": "h4_prismatic_chiral",
    "pennic": "a4",
    "kipennic": "a4+",
    "decaic": "a4_extended",
    "kidecaic": "a4_chiral_extended",
    "iodecaic": "a4_rotoreflection",
    "tessic": "b4",
    "kitessic": "b4+",
    "demitessic": "d4",
    "kidemitessic": "d4+",
    "tessipyritic": "b4_ionic",
    "icoic": "f4",
    "kiicoic": "f4+",
    "contic": "f4_extended",
    "kicontic": "f4_chiral_extended",
    "iocontic": "f4_rotoreflection",
    "toxitic": "f4_double_diminished",
    "oxitic": "f4_extended_double_diminished",
    "hyic": "h4",
    "kihyic": "h4+",
    "dopic": "h4_prismatic",
    "kidopic": "h4_prismatic_chiral",
    "prodopic": "h4_ionic",
    "cupic": "b4_prismatic_octahedral",
    "kicupic": "b4_prismatic_octahedral_chiral",
    "tepic": "b4_prismatic_tetrahedral",
    "kitepic": "b4_prismatic_tetrahedral_chiral",
}

# The mirror images of the enantiomorphic polyhedral groups, by the group they mirror.
MIRROR_POLYHEDRAL_GROUPS: dict[str, str] = {
    "ixitic_mirror": "ixitic",
    "ixoic_mirror": "ixoic",
    "oxitic_mirror": "f4_extended_double_diminished",
}

PAGE_SYMMETRY_NAMES = (
    "pennic",
    "kipennic",
    "decaic",
    "kidecaic",
    "iodecaic",
    "tessic",
    "kitessic",
    "demitessic",
    "kidemitessic",
    "tessipyritic",
    "icoic",
    "kiicoic",
    "contic",
    "kicontic",
    "iocontic",
    "icopyritic",
    "toxitic",
    "oxitic",
    "hyic",
    "kihyic",
    "ixitic",
    "ixoic",
)


def canonical_symmetry_name(name: str) -> str:
    """Resolve an alias to the symmetry name it stands for."""
    normalized = name.strip().lower()
    return SYMMETRY_ALIASES.get(normalized, normalized)


def is_symmetry_alias(name: str) -> bool:
    """Return True if `name` is an alternative spelling of another built-in symmetry."""
    normalized = name.strip().lower()
    if normalized in SYMMETRY_ALIASES:
        return True
    # duoprism_p_q_chiral is the same group as duoprism_p_q+.
    return normalized.startswith("duoprism_") and normalized.endswith("_chiral")


def named_symmetry(name: str) -> SymmetryAction:
    """Return built-in symmetry action by name."""
    name = canonical_symmetry_name(name)

    if name == "identity":
        gens = [_identity()]
    elif name == "coordinate_permutations":
        # Adjacent swaps generate S4 on coordinates.
        gens = [_identity(), _swap(0, 1), _swap(1, 2), _swap(2, 3)]
    elif name == "hyperoctahedral":
        # Signed permutations B4 generated by adjacent swaps + one sign flip.
        # (With swaps, one sign flip can be conjugated to all coordinates.)
        gens = [_identity(), _swap(0, 1), _swap(1, 2), _swap(2, 3), _sign_flip(0)]
    elif name == "cyclic_coordinate_rotations":
        # The 4-cycle (0 1 2 3) generates C4.
        gens = [_identity(), _cycle()]
    elif name == "dihedral_coordinate_symmetries":
        # A 4-cycle and a coordinate reversal generate D4.
        gens = [_identity(), _cycle(), _reverse_coordinates()]
    elif name == "global_inversion":
        # Central inversion maps every coordinate to its negative.
        gens = [_identity(), -_identity()]
    elif name == "a4_extended":
        gens = _with_inversion(_coxeter_reflections(((0, 1, 3), (1, 2, 3), (2, 3, 3))))
    elif name == "a4_chiral_extended":
        gens = _with_inversion(
            _coxeter_rotation_generators(((0, 1, 3), (1, 2, 3), (2, 3, 3)))
        )
    elif name == "a4_rotoreflection":
        gens = _a4_rotoreflection_generators()
    elif name == "d4_extended":
        gens = _d4_triality_generators(chiral=False)
    elif name == "d4_extended_chiral":
        gens = _d4_triality_generators(chiral=True)
    elif name == "b4_ionic":
        gens = _b4_ionic_generators()
    elif name == "b4_prismatic_octahedral":
        gens = _coxeter_reflections(((0, 1, 4), (1, 2, 3), (2, 3, 2)))
    elif name == "b4_prismatic_octahedral_chiral":
        gens = _coxeter_rotation_generators(((0, 1, 4), (1, 2, 3), (2, 3, 2)))
    elif name == "b4_prismatic_tetrahedral":
        gens = _coxeter_reflections(((0, 1, 3), (1, 2, 3), (2, 3, 2)))
    elif name == "b4_prismatic_tetrahedral_chiral":
        gens = _coxeter_rotation_generators(((0, 1, 3), (1, 2, 3), (2, 3, 2)))
    elif name == "b4_half":
        gens = _coxeter_reflections(((0, 1, 3), (1, 2, 3), (1, 3, 3)))
    elif name == "b4_half_chiral":
        gens = _coxeter_rotation_generators(((0, 1, 3), (1, 2, 3), (1, 3, 3)))
    elif name == "f4_extended":
        edges = ((0, 1, 3), (1, 2, 4), (2, 3, 3))
        gens = [*_coxeter_reflections(edges), _coxeter_diagram_automorphism(edges)]
    elif name == "f4_chiral_extended":
        edges = ((0, 1, 3), (1, 2, 4), (2, 3, 3))
        gens = [*_coxeter_rotation_generators(edges), _coxeter_diagram_automorphism(edges)]
    elif name == "f4_rotoreflection":
        gens = _f4_rotoreflection_generators()
    elif name == "f4_double_diminished":
        reflections = _coxeter_reflections(((0, 1, 3), (1, 2, 4), (2, 3, 3)))
        gens = [reflections[0] @ reflections[1], reflections[2] @ reflections[3]]
    elif name == "f4_extended_double_diminished":
        edges = ((0, 1, 3), (1, 2, 4), (2, 3, 3))
        reflections = _coxeter_reflections(edges)
        gens = [reflections[0] @ reflections[1], reflections[2] @ reflections[3],
                _coxeter_diagram_automorphism(edges)]
    elif name == "h4_prismatic":
        gens = _coxeter_reflections(((0, 1, 5), (1, 2, 3), (2, 3, 2)))
    elif name == "h4_prismatic_chiral":
        gens = _coxeter_rotation_generators(((0, 1, 5), (1, 2, 3), (2, 3, 2)))
    elif name == "h4_ionic":
        gens = _h4_ionic_generators()
    elif name in POLYHEDRAL_PRISM_GROUPS:
        gens = _polyhedral_prism_generators(name)
    elif name in PYRAMIDAL_GROUPS:
        gens = _pyramidal_generators(name)
    elif name == "icopyritic":
        gens = _f4_icopyritic_generators()
    elif name in ("ixitic", "ixoic"):
        i = (0.0, 1.0, 0.0, 0.0)
        omega = (-0.5, 0.5, 0.5, 0.5)
        inverse_sqrt_two = 1.0 / np.sqrt(2.0)
        octahedral = (omega, (inverse_sqrt_two, inverse_sqrt_two, 0.0, 0.0))
        tetrahedral = (i, omega)
        icosahedral = (
            (-0.809016994374947, -0.309016994374947, 0.0, 0.5),
            (0.809016994374947, -0.309016994374947, 0.0, -0.5),
        )
        factors = {
            "ixitic": (icosahedral, tetrahedral),
            "ixoic": (icosahedral, octahedral),
        }
        gens = _h4_polyhedral_product_generators(*factors[name])
    elif name.startswith("toroidal_"):
        from .toroidal import toroidal_generators
        return SymmetryAction.from_iterable(toroidal_generators(name))
    elif name.startswith("duoantiprism_"):
        parts = name.removeprefix("duoantiprism_").split("_", 2)
        if len(parts) < 2 or not all(part.isdigit() for part in parts[:2]):
            raise ValueError(f"Invalid duoantiprism symmetry '{name}'")
        m, n = int(parts[0]), int(parts[1])
        kind = parts[2] if len(parts) == 3 else "dappic"
        if kind not in _DUO_RULES or kind in ("ki", "ki_extended"):
            raise ValueError(f"Invalid duoantiprism symmetry '{name}'")
        if not (2 <= m <= 6 and 2 <= n <= 6):
            raise ValueError(f"Unsupported duoantiprism orders ({m}, {n})")
        rule, swaps = _DUO_RULES[kind]
        if swaps and m != n:
            raise ValueError("Duoantiprism factor-swap extensions require m == n")
        return SymmetryAction.from_iterable(_torus_group(m, n, rule, swaps))
    elif name.startswith("duoprism_"):
        suffix = ""
        for candidate in ("_ki_extended", "_chiral_extended", "_extended", "_chiral", "_pro1", "_pro2", "_ki"):
            if name.endswith(candidate):
                suffix = candidate
                name = name[: -len(candidate)]
                break
        is_chiral = name.endswith("+") or suffix in ("_chiral", "_chiral_extended")
        name = name.removesuffix("+")
        parts = name.removeprefix("duoprism_").split("_")
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            raise ValueError(f"Invalid duoprism symmetry '{name}'")
        p, q = (int(part) for part in parts)
        # (orders 3-6 are listed; up to 12 are built, for the duoantiprisms' chambers [2m,2,2n])
        if not (2 <= p <= 12 and 2 <= q <= 12):
            raise ValueError(f"Unsupported duoprism orders ({p}, {q})")
        if suffix in ("_ki", "_ki_extended"):
            if suffix == "_ki_extended" and p != q:
                raise ValueError("Duoprism factor-swap extensions require p == q")
            rule, swaps = _DUO_RULES[suffix[1:]]
            return SymmetryAction.from_iterable(_torus_group(p, q, rule, swaps))
        if suffix in ("_pro1", "_pro2"):
            # Prodippic (Bowers): rotations only in one plane, the full dihedral group in the other.
            # _pro1 is [p+,2,q] (the p-gon plane turns only), _pro2 is [p,2,q+]; order 2pq each.
            gens = _duoprism_generators(p, q, False)
            gens.append(_planar_reflection(2) if suffix == "_pro1" else _planar_reflection(0))
        else:
            gens = _duoprism_generators(p, q, not is_chiral)
        if suffix in ("_extended", "_chiral_extended"):
            if p != q:
                raise ValueError("Duoprism factor-swap extensions require p == q")
            gens.append(_duoprism_factor_swap())
    elif name == "a4":
        gens = _coxeter_reflections(((0, 1, 3), (1, 2, 3), (2, 3, 3)))
    elif name == "b4":
        # Full [4,3,3] reflection group in the same Coxeter root basis as b4+,
        # so full B4 symmetry can be detected regardless of coordinate embedding.
        gens = _coxeter_reflections(((0, 1, 3), (1, 2, 3), (2, 3, 4)))
    elif name == "d4":
        gens = _coxeter_reflections(((0, 1, 3), (1, 2, 3), (1, 3, 3)))
    elif name == "f4":
        gens = _coxeter_reflections(((0, 1, 3), (1, 2, 4), (2, 3, 3)))
    elif name == "h4":
        gens = _coxeter_reflections(((0, 1, 5), (1, 2, 3), (2, 3, 3)))
    elif name == "h4_icosian":
        gens = _h4_icosian_generators()
    elif name == "h4_icosian+":
        gens = _h4_icosian_chiral_generators()
    elif name == "h4_pentagonal_swirl":
        gens = _pentagonal_swirl_generators()
    elif name == "h4_pentagonal_swirl_ring":
        gens = _pentagonal_swirl_ring_generators()
    elif name == "h4_swirlprism":
        gens = _h4_swirlprism_generators()
    elif name == "h4_swirlprism+":
        gens = _h4_swirlprism_chiral_generators()
    elif name in MIRROR_POLYHEDRAL_GROUPS:
        # (the mirror image of an enantiomorphic polyhedral group (Rastanawi and Rote, Table 10): its generators
        #  conjugated by a reflection of its own reflection group, so it keeps the same chamber. For ixitic and ixoic
        #  that is quaternion conjugation, which swaps the left and right factors: +-[I x T] -> +-[T x I] and
        #  +-[I x O] -> +-[O x I]; for oxitic the first F4 Coxeter reflection: [[+3,4,3+]]_L -> [[+3,4,3+]]_R)
        base = MIRROR_POLYHEDRAL_GROUPS[name]
        mirror = (np.diag([1.0, -1.0, -1.0, -1.0]) if base != "f4_extended_double_diminished"
                  else _coxeter_reflections(((0, 1, 3), (1, 2, 4), (2, 3, 3)))[0])
        gens = [mirror @ np.asarray(g, dtype=float) @ mirror for g in named_symmetry(base).generators]
    elif name.startswith("h4_tubical_right_"):
        # (a right tubical group (Rastanawi and Rote, Section 6): the mirror image of the left one, its generators
        #  conjugated by quaternion conjugation x -> conj(x), which turns left multiplications into right ones and so
        #  keeps a right Hopf bundle where the left group keeps a left one)
        mirror = np.diag([1.0, -1.0, -1.0, -1.0])
        left = named_symmetry("h4_tubical_" + name.removeprefix("h4_tubical_right_"))
        gens = [mirror @ np.asarray(g, dtype=float) @ mirror for g in left.generators]
    elif name.startswith("h4_tubical_icosahedral_"):
        parts = name.removeprefix("h4_tubical_icosahedral_").rsplit("_", 1)
        if len(parts) != 2 or parts[0] not in ("cyclic", "dihedral") or not parts[1].isdigit():
            raise ValueError(f"Invalid icosahedral tubical symmetry '{name}'")
        family, order = parts[0], int(parts[1])
        gens = _h4_icosahedral_tubical_generators(order, dihedral=family == "dihedral")
    elif name.startswith("h4_tubical_tetrahedral_") or name.startswith(
        "h4_tubical_octahedral_"
    ):
        parts = name.removeprefix("h4_tubical_").rsplit("_", 1)
        if len(parts) != 2 or not parts[1].isdigit():
            raise ValueError(f"Invalid tetrahedral/octahedral tubical symmetry '{name}'")
        family, order = parts[0], int(parts[1])
        gens = _h4_polyhedral_tubical_generators(family, order)
    elif name == "a4+":
        gens = _coxeter_rotation_generators(((0, 1, 3), (1, 2, 3), (2, 3, 3)))
    elif name == "b4+":
        gens = _coxeter_rotation_generators(((0, 1, 3), (1, 2, 3), (2, 3, 4)))
    elif name == "d4+":
        gens = _coxeter_rotation_generators(((0, 1, 3), (1, 2, 3), (1, 3, 3)))
    elif name == "f4+":
        gens = _coxeter_rotation_generators(((0, 1, 3), (1, 2, 4), (2, 3, 3)))
    elif name == "h4+":
        gens = _coxeter_rotation_generators(((0, 1, 5), (1, 2, 3), (2, 3, 3)))
    else:
        raise ValueError(
            f"Unknown symmetry '{name}'. "
            f"Choose one of: {', '.join(available_symmetries())}"
        )

    return SymmetryAction.from_iterable(gens)


def available_symmetries(*, include_aliases: bool = True) -> list[str]:
    """Return every built-in symmetry name accepted by `named_symmetry`."""
    symmetries = [
        "identity",
        "coordinate_permutations",
        "cyclic_coordinate_rotations",
        "dihedral_coordinate_symmetries",
        "global_inversion",
        "a4",
        "hyperoctahedral",
        "d4",
        "f4",
        "h4",
        "a4+",
        "b4+",
        "d4+",
        "f4+",
        "h4+",
        "h4_icosian",
        "h4_icosian+",
        "h4_pentagonal_swirl",
        "h4_pentagonal_swirl_ring",
        "h4_swirlprism",
        "h4_swirlprism+",
        "a4_basic",
        "a4_chiral",
        "a4_extended",
        "a4_chiral_extended",
        "a4_rotoreflection",
        "a4_extended_chiral",
        "b4",
        "b4_basic",
        "b4_chiral",
        "b4_extended",
        "b4_chiral_extended",
        "d4_basic",
        "d4_chiral",
        "d4_extended",
        "d4_extended_chiral",
        "f4_basic",
        "f4_chiral",
        "f4_extended",
        "f4_chiral_extended",
        "f4_rotoreflection",
        "f4_double_diminished",
        "f4_extended_double_diminished",
        "h4_basic",
        "h4_chiral",
        "h4_prismatic",
        "h4_prismatic_chiral",
        "h4_ionic",
        "h4_half",
        "h4_half_chiral",
        "b4_ionic",
        "b4_half",
        "b4_half_chiral",
        "b4_prismatic_octahedral",
        "b4_prismatic_octahedral_chiral",
        "b4_prismatic_tetrahedral",
        "b4_prismatic_tetrahedral_chiral",
        *POLYHEDRAL_PRISM_GROUPS,
        *PYRAMIDAL_GROUPS,
        "icopyritic",
        "ixitic",
        "ixoic",
        *MIRROR_POLYHEDRAL_GROUPS,
    ]
    symmetries.extend(PAGE_SYMMETRY_NAMES)
    symmetries = list(dict.fromkeys(symmetries))
    for p, q in _duoprism_orders():
        symmetries.extend((f"duoprism_{p}_{q}", f"duoprism_{p}_{q}+", f"duoprism_{p}_{q}_ki", f"duoprism_{p}_{q}_pro1"))
        if p != q:
            symmetries.append(f"duoprism_{p}_{q}_pro2")
        else:
            symmetries.append(f"duoprism_{p}_{q}_ki_extended")
        if p == q:
            symmetries.extend(
                (
                    f"duoprism_{p}_{q}_chiral",
                    f"duoprism_{p}_{q}_extended",
                    f"duoprism_{p}_{q}_chiral_extended",
                )
            )
    for m, n in _duoantiprism_orders():
        symmetries.extend(f"duoantiprism_{m}_{n}{suffix}" for suffix in _duoantiprism_suffixes(m, n))
    if not include_aliases:
        symmetries = [name for name in symmetries if not is_symmetry_alias(name)]
    return symmetries


def _duoantiprism_suffixes(m: int, n: int) -> tuple[str, ...]:
    """The duoantiprism (m, n) groups listed: dappic, prodappic (both ways when m != n), dukappic, iodappic, and for
    m = n the extended exdappic, exadapic and exiodappic (n > 2)."""
    out = ["", "_pro1"] + (["_pro2"] if m != n else []) + ["_duki", "_io"]
    if m == n:
        out += ["_extended", "_glide_extended"] + (["_io_extended"] if n > 2 else [])
    return tuple(out)
