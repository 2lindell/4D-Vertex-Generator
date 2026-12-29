"""Exact check that a toroidal group's map has no curved walls (only walls at fixed angles).

A seed (r1 e^{i phi1}, r2 e^{i phi2}) has its orbit on the torus of radii r1, r2; scaling the two planes apart is a
linear map, so the hull's combinatorics depend on the angles alone. A wall is where five orbit points that span two
neighbouring cells become cohyperplanar. Scaled to the unit torus their determinant is

    det [ e^{i th_k}, e^{-i th_k}, e^{i ps_k}, e^{-i ps_k}, 1 ]    (th_k = e1_k phi1 + 2 pi a_k, ps_k = e2_k phi2 + 2 pi b_k)

which is multilinear in the rows, so a Laurent polynomial  sum c_ab U^a V^b  (U = e^{2 i phi1}, V = e^{2 i phi2},
a, b in -1..1) with coefficients in Q(zeta_M). It vanishes only on lines phi1 = const or phi2 = const exactly when the
3 x 3 matrix (c_ab) has rank at most 1 (then it is f(U) g(V)); every 2 x 2 minor is computed in Z[z]/Phi_M, exactly.
The lines' places are then f's and g's roots, checked against the domain's edges: a root of unity there is checked
exactly too.
"""
from __future__ import annotations

import itertools
from fractions import Fraction as Fr
from math import lcm

import mpmath as mp
import sympy as sp

z = sp.Symbol("z")


def point_angles(A, t):
    """The torus map (A, t) applied to (phi1, phi2): -> ((e1, a, which1), (e2, b, which2)): angle k is
    e * phi_which + 2 pi t_k."""
    if A[0][0] == 0:                    # (a swap: th = A01 phi2 + t1, ps = A10 phi1 + t2)
        return (A[0][1], t[0], 1), (A[1][0], t[1], 0)
    return (A[0][0], t[0], 0), (A[1][1], t[1], 1)


def det_coeffs(rows, M, fix=(None, None)):
    """The coefficients c[(a, b)] (polynomials in z = zeta_M, reduced) of the row determinant; rows: torus maps.
    fix: an angle (turns, M times it an integer) put in for phi1 or phi2, as on a face of the domain: its power of u
    (or v) is then a power of z."""
    Phi = sp.Poly(sp.cyclotomic_poly(M, z), z)
    # each row: entries as (power of u, power of v, power of z)
    R = []
    for A, t in rows:
        (e1, a, w1), (e2, b, w2) = point_angles(A, t)
        ka, kb = int(a * M) % M, int(b * M) % M

        def mono(e, w, k):
            if fix[w] is not None:
                return (0, 0, (k + e * int(fix[w] * M)) % M)
            return (e if w == 0 else 0, e if w == 1 else 0, k)
        R.append([mono(e1, w1, ka), mono(-e1, w1, -ka % M), mono(e2, w2, kb), mono(-e2, w2, -kb % M), (0, 0, 0)])
    acc = {}
    for perm in itertools.permutations(range(5)):
        sgn = sp.combinatorics.Permutation(list(perm)).signature()
        pu = pv = pz = 0
        for i, j in enumerate(perm):
            m = R[i][j]
            pu, pv, pz = pu + m[0], pv + m[1], pz + m[2]
        acc.setdefault((pu, pv), {}).setdefault(pz % M, 0)
        acc[(pu, pv)][pz % M] += sgn
    out = {}
    for (pu, pv), d in acc.items():
        P = sp.Poly(sum(c * z ** k for k, c in d.items()), z).rem(Phi)
        if not P.is_zero:
            out[(pu, pv)] = P
    return out, Phi


def rank1(c, Phi):
    """Every 2 x 2 minor of the coefficient matrix zero mod Phi (u, v powers lie in {-2, 0, 2} when the two angles
    are phi's own; for swap groups other powers appear and the test still holds: a product f(u) g(v))."""
    us = sorted({k[0] for k in c})
    vs = sorted({k[1] for k in c})
    zero = sp.Poly(0, z)
    get = lambda a, b: c.get((a, b), zero)                 # noqa: E731
    for a1, a2 in itertools.combinations(us, 2):
        for b1, b2 in itertools.combinations(vs, 2):
            m = (get(a1, b1) * get(a2, b2) - get(a1, b2) * get(a2, b1)).rem(Phi)
            if not m.is_zero:
                return False
    return True


def line_roots(c, M, which):
    """The places (angles phi in turns, in [0, 1)) where f (which=0) or g (which=1) vanishes on the unit circle,
    with f(u) = the row of c at a nonzero column: numerical (50 digits), then each one checked exactly when it is a
    rational angle with denominator dividing 4 M."""
    mp.mp.dps = 50
    zeta = mp.exp(2j * mp.pi / M)
    keys = list(c)
    other = keys[0][1 - which]
    f = {k[which]: c[k] for k in keys if k[1 - which] == other}
    lo = min(f)
    coeffs = [complex(0)] * (max(f) - lo + 1)
    for pw, P in f.items():
        coeffs[pw - lo] = sum(int(cc) * zeta ** mon[0] for mon, cc in zip(P.monoms(), P.coeffs()))
    if len(coeffs) == 1:
        return []
    roots = mp.polyroots(list(reversed(coeffs)), maxsteps=200, extraprec=200)
    out = []
    for r in roots:
        if abs(abs(r) - 1) > mp.mpf(10) ** -30:
            continue
        ang = mp.arg(r) / (2 * mp.pi)        # u^1 = e^{i phi}: power 1 means u, so phi = ang
        out.append(Fr(int(mp.nint(ang * 4 * M)), 4 * M) % 1 if abs(ang * 4 * M - mp.nint(ang * 4 * M)) < 1e-30
                   else float(ang % 1))
    return out


def one_sign(c, M, box, n=41, seed=0):
    """A determinant that is not a product of lines is still no wall when it keeps one sign across the open box (the
    rule symmap.polytope's surfaces() keeps: a factor that never changes sign in the domain is dropped). The box's
    inside at an n x n lattice and 400 random places; values within 1e-9 of the largest count as zero (a touch at the
    box's rim). -> True when one sign."""
    import numpy as np
    zeta = np.exp(2j * np.pi / M)
    cn = {k: sum(int(cc) * zeta ** m[0] for m, cc in zip(P.monoms(), P.coeffs())) for k, P in c.items()}
    (a0, a1), (b0, b1) = [(float(x), float(y)) for x, y in box]
    t = (np.arange(1, n) / n)
    A, B = np.meshgrid(a0 + (a1 - a0) * t, b0 + (b1 - b0) * t)
    rng = np.random.default_rng(seed)
    A = np.concatenate([A.ravel(), a0 + (a1 - a0) * rng.random(400)])
    B = np.concatenate([B.ravel(), b0 + (b1 - b0) * rng.random(400)])
    V = sum(v * np.exp(2j * np.pi * (k[0] * A + k[1] * B)) for k, v in cn.items())
    i = np.argmax(abs(V))
    W = (V * np.exp(-1j * np.angle(V[i]))).real
    tol = 1e-9 * abs(V).max()
    return not ((W > tol).any() and (W < -tol).any())


def sign_change(c, M, which, y, eps=1e-8):
    """The determinant (one free angle, c's other power fixed) on either side of its zero y (turns): True when it
    changes sign there (50 digits), False when it only touches zero."""
    mp.mp.dps = 50
    zeta = mp.exp(2j * mp.pi / M)
    vals = []
    for s in (-1, 1):
        a = mp.mpf(float(y)) + s * eps
        tot = 0
        for k, P in c.items():
            coef = sum(int(cc) * zeta ** mon[0] for mon, cc in zip(P.monoms(), P.coeffs()))
            tot += coef * mp.exp(2j * mp.pi * k[which] * a)
        vals.append(tot)
    ph = mp.arg(vals[0]) if abs(vals[0]) > 0 else 0
    r = [mp.re(v * mp.exp(-1j * ph)) for v in vals]
    return r[0] * r[1] < 0
