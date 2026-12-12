"""The real points of a 0-dimensional ideal over a number field Q(s), without solving over Q with s a variable.

a4_curves solves each curve's points (its crossings, critical and singular points) with Singular's solve(), over Q
with the field's root s a ring variable and its minimal polynomial in the ideal. Over Q(sqrt2, sqrt5) (s of degree
4, ixoic) that is four times the solutions and, worse, the Groebner bases over Q with s a variable took minutes to
hours a job (one basis 644 s where over the field itself it took 6 s). So for a curve kept whole (A4_WHOLE_PAIR)
the basis is taken over the field: Singular's ring (0,s) with the minpoly, b4 = 1 - b1 - b2 - b3 (ring rx), and
from it, here:

  1. the multiplication matrices of b1, b2, b3 on the basis's standard monomials (kbase), s set to its value (the
     one root of the minpoly the map uses), to 100 digits;
  2. every solution, as an eigenvector of a generic combination of them (its standard monomials' values; numpy, in
     double precision: only to start from);
  3. each one near a real point of the chamber refined by Newton's method (least squares where the equations are
     more than the unknowns) on the job's own equations (in double precision, then to 100 digits), and kept when they hold there to 1e-30
     of their terms' size.

Every solution is an eigenvalue, so none is missed for want of a start; a multiple one (a tangency) comes as a
cluster, each refined to the same point and kept once. The points are written as solve() wrote them ("P tag b1 b2
b3 b4 s", 30 digits), and read by a4_curves as before.
"""
from __future__ import annotations

import re
from fractions import Fraction
import sys

import mpmath as mp
import numpy as np

DPS = 100
mp.mp.dps = DPS
_NUM = re.compile(r"(?<![\w.])(\d+)")


_TERMS = re.compile(r"[+-]?(?:\([^()]*\)|[^()+-])+")
_FACTORS = re.compile(r"(?:\([^()]*\)|[^()*])+")


def _split(expr, seps):
    """expr split at the characters seps at parenthesis depth 0 (a leading sign kept with its term). (By a regular
    expression where no parenthesis nests and no sign follows '*', '/' or '^', as Singular prints a polynomial over
    Q(s); the character loop below otherwise)"""
    if seps in ("+-", "*"):
        parts = (_TERMS if seps == "+-" else _FACTORS).findall(expr)
        if sum(map(len, parts)) + (len(parts) - 1 if seps == "*" else 0) == len(expr):
            return parts
    return _split_loop(expr, seps)


def _split_loop(expr, seps):
    out, depth, cur = [], 0, ""
    for i, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth == 0 and ch in seps and cur and (ch not in "+-" or expr[i - 1] not in "*/^"):
            out.append(cur)
            cur = ch if ch in "+-" else ""
            continue
        cur += ch
    if cur:
        out.append(cur)
    return out


_TERM = re.compile(r"([+-]?)(?:(\d+)(?:/(\d+))?)?(\*?)(s(?:\^(\d+))?)?")
_SPOW = {}


def _coef_eval(c, s0):
    e = _NUM.sub(r"mpf(\1)", c.replace("^", "**"))
    return eval(e, {"__builtins__": {}}, {"mpf": mp.mpf, "s": s0})


def _coef(c, s0):
    """A coefficient (a polynomial in s with rational coefficients, as Singular prints it: (p/q*s^3+...+p/q), p/q or
    (s)) at s = s0: each power's rational coefficient read exactly, then one product per power. (Python's eval of
    the printed form compiled every coefficient, the most of the time on ixoic sheet 2's large meets; a form not of
    that shape is still evaluated so)"""
    t = c[1:-1] if c.startswith("(") and c.endswith(")") and c.count("(") == 1 else c
    acc, pos = {}, 0
    for m in _TERM.finditer(t):
        if m.end() == m.start():
            continue
        if m.start() != pos:
            return _coef_eval(c, s0)
        pos = m.end()
        sg, nm, dn, star, sv, ex = m.groups()
        if nm is None and sv is None or star and not (nm and sv):
            return _coef_eval(c, s0)
        k = (int(ex) if ex else 1) if sv else 0
        q = Fraction(int(nm) if nm else 1, int(dn) if dn else 1)
        acc[k] = acc.get(k, 0) + (-q if sg == "-" else q)
    if pos != len(t) or not acc:
        return _coef_eval(c, s0)
    key = (id(s0), mp.mp.dps)
    sp_ = _SPOW.get(key)
    if sp_ is None or sp_[0] is not s0:
        sp_ = _SPOW[key] = (s0, {})
    out = mp.mpf(0)
    for k, q in acc.items():
        if k not in sp_[1]:
            sp_[1][k] = s0 ** k
        out += mp.mpf(q.numerator) / q.denominator * sp_[1][k]
    return out


def parse(poly, s0, nv=3):
    """A polynomial of rx (in b1..b3, coefficients in Q(s)) as {exponents: value at s0}."""
    poly = poly.replace(" ", "")
    out = {}
    if poly in ("", "0"):
        return out
    for term in _split(poly, "+-"):
        sign = -1 if term[0] == "-" else 1
        term = term.lstrip("+-")
        ex = [0] * nv
        cf = mp.mpf(sign)
        for f in _split(term, "*"):
            m = re.fullmatch(r"b(\d)(?:\^(\d+))?", f)
            if m:
                ex[int(m.group(1)) - 1] += int(m.group(2) or 1)
            else:
                cf *= _coef(f, s0)
        k = tuple(ex)
        out[k] = out.get(k, 0) + cf
    return out


class Poly:
    """A polynomial in b1..b3 at s0: its exponents and coefficients, in mpmath and in double precision."""
    def __init__(self, P):
        self.E = list(P.keys())
        # (scaled to its largest coefficient 1: a split curve's basis has coefficients up to 1e132 beside others near
        #  1, and the least-squares steps then followed the large ones only; ixoic sheet 0's curve 210 lost its
        #  crossings with the faces so)
        m = max(abs(v) for v in P.values()) or mp.mpf(1)
        self.C = [v / m for v in P.values()]
        self.e = np.array(self.E, dtype=int).reshape(-1, 3)
        self.c = np.array([float(v) for v in self.C])
        self.deg = int(self.e.max()) if len(self.E) else 0

    def f_np(self, x):
        return float(self.c @ np.prod(x[None, :] ** self.e, axis=1))

    def r_np(self, x):
        """Its value relative to its terms' size."""
        t = self.c * np.prod(x[None, :] ** self.e, axis=1)
        return abs(t.sum()) / (np.abs(t).sum() + 1)

    def g_np(self, x):
        g = np.zeros(3)
        for v in range(3):
            e2 = self.e.copy()
            e2[:, v] = np.maximum(e2[:, v] - 1, 0)
            g[v] = (self.c * self.e[:, v]) @ np.prod(x[None, :] ** e2, axis=1)
        return g

    def mp_all(self, x):
        """Its value, gradient and terms' size at x (mpmath), from power tables."""
        pw = [[mp.mpf(1)] for _ in range(3)]
        for v in range(3):
            for _ in range(self.deg):
                pw[v].append(pw[v][-1] * x[v])
        f, g, sc = [], [[], [], []], []
        for (e0, e1, e2), c in zip(self.E, self.C):
            t = c * pw[0][e0] * pw[1][e1] * pw[2][e2]
            f.append(t)
            sc.append(abs(t))
            if e0:
                g[0].append(c * e0 * pw[0][e0 - 1] * pw[1][e1] * pw[2][e2])
            if e1:
                g[1].append(c * e1 * pw[0][e0] * pw[1][e1 - 1] * pw[2][e2])
            if e2:
                g[2].append(c * e2 * pw[0][e0] * pw[1][e1] * pw[2][e2 - 1])
        return mp.fsum(f), [mp.fsum(gv) for gv in g], mp.fsum(sc) + 1


def _refine(eqs, x0, iters=150, sub=True):
    """Newton (Gauss-Newton where the equations are more than the unknowns) from x0: first in double precision, then
    to DPS digits; None if the equations do not hold there."""
    x = np.array(x0, dtype=float)
    for _ in range(40):                          # (double precision, to start from)
        F = np.array([P.f_np(x) for P in eqs])
        J = np.array([P.g_np(x) for P in eqs])
        try:
            d = np.linalg.lstsq(J, -F, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(d)):
            break
        x = x + d
        if np.max(np.abs(d)) < 1e-15:
            break
    # (a start the equations are far from holding at, in double precision, is no solution: a complex one near the
    #  real space, most often. Taken to 100 digits each cost hundreds of steps: on ixoic sheet 5's split curves a
    #  job ran 20 minutes)
    if not np.all(np.isfinite(x)) or max(P.r_np(x) for P in eqs) > 1e-6:
        return None
    # (the high-precision steps on a few of the equations: the smallest whose gradients there are independent, three
    #  more besides; every one is checked at the end. Where two curves meet the equations are both curves' bases,
    #  and steps on them all held ixoic sheet 0's meets to a curve a minute)
    full = eqs
    if sub:
        order = sorted(range(len(eqs)), key=lambda k: len(eqs[k].E))
        pick, rows = [], np.zeros((0, 3))
        for k in order:
            g = eqs[k].g_np(x)
            r2 = np.vstack([rows, g / (np.linalg.norm(g) or 1.0)])
            if not len(rows) or np.linalg.matrix_rank(r2, tol=1e-8) > np.linalg.matrix_rank(rows, tol=1e-8):
                pick.append(k)
                rows = r2
            if len(pick) == 3:
                break
        pick += [k for k in order if k not in pick][:3]
        eqs = [full[k] for k in pick]
    x = [mp.mpf(float(v)) for v in x]
    best, rb, stall = x, None, 0
    for _ in range(iters):
        vals = [P.mp_all(x) for P in eqs]
        r = max(abs(f) / sc for f, _, sc in vals)
        if rb is None or r < rb:
            best, rb, stall = x, r, 0
        else:
            stall += 1
        if rb < mp.mpf(10) ** -(DPS - 10) or stall >= 4:
            break
        F = mp.matrix([f for f, _, _ in vals])
        J = mp.matrix([g for _, g, _ in vals])
        try:
            d = mp.lu_solve(J.T * J, -(J.T * F))
        except Exception:                       # (a singular Jacobian: the best point so far is judged)
            break
        x = [x[k] + d[k] for k in range(3)]
    # (kept where the equations hold to 1e-30 of their terms' size: a simple solution converges to DPS digits; a
    #  multiple one (where the Jacobian is singular) linearly, still well past that in the iterations given. A
    #  point only near a solution stalls: on ixoic sheet 0 points 1e-5 from a multiple corner, where the
    #  equations held to 1e-14, were taken for crossings at 1e-12)
    if rb is None or rb >= mp.mpf(10) ** -30:
        return None
    if len(eqs) < len(full):
        rb = _res(full, best)
        if rb >= mp.mpf(10) ** -30:
            return None
    return snap(full, best, rb)


def refine(eqs, x0, iters=150):
    """_refine on a few of the equations, then, where that point fails the rest (a multiple solution, where a few
    equations do not pin it: ixitic sheet 3's corner (1, 0, 0, 0)), on all of them."""
    y = _refine(eqs, x0, iters, sub=True)
    return y if y is not None else _refine(eqs, x0, iters, sub=False)


def _res(eqs, x):
    return max(abs(f) / sc for f, _, sc in (P.mp_all(x) for P in eqs))


def snap(eqs, x, r):
    """The coordinates (b4 too) within 1e-10 of 0 set to 0 together, the others then polished by Newton on that face
    (the zero ones held, the coordinates kept summing to 1), kept where the equations hold there to 1e-30 or as
    well as before: a multiple solution on the chamber's boundary is reached only to about the m-th root of the
    precision, and may lie a hair outside it (ixoic sheet 0's corner (1, 0, 0, 0): b3 = -1e-13; ixitic sheet 3's
    (0.5599, 0.4401, 0, 0) from a cluster's mean: b3, b4 = -5e-19, -1e-19, and its b1, b2 off by 1e-18, so that
    setting b3, b4 to 0 alone left the equations at 1e-29)."""
    x = list(x)
    full = x + [1 - x[0] - x[1] - x[2]]
    small = [v for v in range(4) if abs(full[v]) < 1e-10]
    if not small or len(small) == 4:
        return x
    free = [v for v in range(4) if v not in small]
    k = max(free, key=lambda v: abs(full[v]))           # (the one set by the sum)
    par = [v for v in free if v != k]                   # (the coordinates moved by Newton)

    def point(u):
        y4 = [mp.mpf(0)] * 4
        for v, w in zip(par, u):
            y4[v] = w
        y4[k] = 1 - sum(y4[v] for v in range(4) if v != k)
        return y4[:3]
    u = [full[v] for v in par]
    y = point(u)
    ry = _res(eqs, y)
    for _ in range(30):
        if ry < mp.mpf(10) ** -(DPS - 10) or not par:
            break
        vals = [P.mp_all(y) for P in eqs]
        # (d y / d u: each moved coordinate itself, less from the one set by the sum; b4 is not among b1..b3)
        cols = []
        for v in par:
            d = [mp.mpf(0)] * 4
            d[v] += 1
            d[k] -= 1
            cols.append(d[:3])
        F = mp.matrix([f for f, _, _ in vals])
        J = mp.matrix([[mp.fsum(g[i] * c[i] for i in range(3)) for c in cols] for _, g, _ in vals])
        try:
            du = mp.lu_solve(J.T * J, -(J.T * F))
        except Exception:
            break
        u2 = [u[i] + du[i] for i in range(len(par))]
        y2 = point(u2)
        r2 = _res(eqs, y2)
        if r2 >= ry:
            break
        u, y, ry = u2, y2, r2
    return y if ry <= max(r, mp.mpf(10) ** -30) else x


def solve_block(blk, s0, tol=1e-3):
    """The real points in the chamber of one job's ideal: blk holds its equations ("E"), standard monomials ("K"),
    b1..b3's normal forms ("N") and the multiplication table ("M"), as a4_curves' field script prints them."""
    eqs = [Poly(p) for p in (parse(e, s0) for e in blk["E"]) if p]
    kb = [tuple(parse(m, mp.mpf(1)).keys())[0] for m in blk["K"]]
    n = len(kb)
    at = {m: i for i, m in enumerate(kb)}
    Mx = [{} for _ in range(3)]
    for (j, i), nf in blk["M"].items():
        for e, c in parse(nf, s0).items():
            Mx[j][(at[e], i)] = c
    NFx = [{at[e]: c for e, c in parse(blk["N"][j], s0).items()} for j in range(3)]
    M = [np.zeros((n, n)) for _ in range(3)]
    for j in range(3):
        for (a, i), c in Mx[j].items():
            M[j][a, i] = float(c)
    NF = []
    for j in range(3):
        v = np.zeros(n)
        for a, c in NFx[j].items():
            v[a] = float(c)
        NF.append(v)
    w1, w2 = 0.6180339887, 0.4142135623
    A = M[0] + w1 * M[1] + w2 * M[2]
    lam, W = np.linalg.eig(A.T)               # (columns: each solution's standard monomials' values, to scale)
    one = at[(0, 0, 0)]
    allx = []                                  # (every solution, complex: a multiple one's cluster is averaged)
    for k in range(n):
        w = W[:, k]
        if abs(w[one]) < 1e-300:
            continue
        w = w / w[one]
        allx.append(np.array([NF[j] @ w for j in range(3)]))
    # (every eigenvector is a solution, complex ones too: where one fails the equations (to 1e-6 of their terms'
    #  size) the double-precision eigenvectors are not to be trusted, and they are taken again at 40 digits.
    #  A badly scaled job of ixoic sheet 5 (curve 70, the surface 18) so lost a threefold solution, which no
    #  start came near; at 40 digits every one is found)
    def holds(x):
        with np.errstate(all="ignore"):
            r = max(P.r_np(x) for P in eqs)
        return np.isfinite(r) and r < 1e-6
    hp = []                                    # (every solution at about 48 digits, once taken: mpmath complex)

    def hp_eig():
        """The eigenvectors again at about 48 digits (python-flint's arb: 128 x 128 in 6 s; mpmath at 40 digits
        without it, far slower): every solution, as mpmath complex numbers."""
        if hp:
            return hp
        try:
            import flint
            flint.ctx.prec = 160
            Af = [[flint.acb(0)] * n for _ in range(n)]
            for j, wj in ((0, "1"), (1, repr(w1)), (2, repr(w2))):
                for (a, i), c in Mx[j].items():
                    Af[i][a] += flint.arb(wj) * flint.arb(mp.nstr(c, 60))     # (transposed)
            _, ER = flint.acb_mat(Af).eig(right=True, algorithm="approx")
            NFf = [{a: flint.arb(mp.nstr(c, 60)) for a, c in NFx[j].items()} for j in range(3)]
            for k in range(n):
                if abs(complex(ER[one, k])) == 0:
                    continue
                v = [sum((c * ER[a, k] for a, c in NFf[j].items()), flint.acb(0)) / ER[one, k] for j in range(3)]
                hp.append([mp.mpc(mp.mpf(z.real.mid().str(50, radius=False)),
                                  mp.mpf(z.imag.mid().str(50, radius=False))) for z in v])
        except ImportError:
            with mp.workdps(40):
                Am = mp.zeros(n, n)
                for j, wj in ((0, 1), (1, mp.mpf(w1)), (2, mp.mpf(w2))):
                    for (a, i), c in Mx[j].items():
                        Am[i, a] += wj * c      # (transposed)
                _, ER = mp.eig(Am)
                for k in range(n):
                    if abs(ER[one, k]) == 0:
                        continue
                    hp.append([mp.fsum(c * ER[a, k] for a, c in NFx[j].items()) / ER[one, k] for j in range(3)])
        return hp
    if len(allx) < n or not all(holds(x) for x in allx):
        sys.stderr.write(f"eigenvectors at 48 digits {blk.get('tag', '?')} (n {n})\n")
        allx = [np.array([complex(z) for z in v]) for v in hp_eig()]
    found, starts, failed = [], [], []

    def add(y):
        if not any(max(abs(y[i] - z[i]) for i in range(3)) < mp.mpf(10) ** -10 for z in found):
            found.append(y)
    for x in allx:
        b4 = 1 - x.sum()
        if np.max(np.abs(x.imag)) > tol * (1 + np.max(np.abs(x))):
            continue
        if min(x.real.min(), b4.real) < -tol or max(x.real.max(), b4.real) > 1 + tol:
            continue
        x0 = list(x.real)
        if any(max(abs(x0[i] - z[i]) for i in range(3)) < 1e-7 for z in starts):
            continue                            # (a multiple solution's cluster: refined once)
        starts.append(x0)
        y = _refine(eqs, x0, iters=40, sub=True)
        if y is None:
            failed.append(x)
        else:
            add(y)
    # (a start Newton did not settle (a few steps on a few equations) is taken from the eigenvectors at 48 digits:
    #  the one there, or the mean of its cluster (a multiple solution's eigenvalues spread by about eps^(1/m), m its
    #  multiplicity; their mean is close to it, complex members too), kept where every equation holds to 1e-30.
    #  Newton at 100 digits on every equation did this before, up to 150 steps a start: on ixoic sheet 5 a job
    #  took 20 minutes so. Ixoic sheet 0's corner (1, 0, 0, 0), a multiple crossing, was lost without the mean)
    if failed:
        H = hp_eig()
        Hf = [np.array([complex(z) for z in v]) for v in H]
        tried = []
        for x in failed:
            for R in (1e-6, 1e-4, 1e-3, 1e-2):
                cl = [k for k, z in enumerate(Hf) if np.max(np.abs(z - x)) < R]
                if not cl:
                    continue
                c = [mp.fsum(H[k][j] for k in cl) / len(cl) for j in range(3)]
                if max(abs(mp.im(v)) for v in c) > mp.mpf(10) ** -20:
                    continue
                y = [mp.re(v) for v in c]
                if any(max(abs(y[i] - z[i]) for i in range(3)) < mp.mpf(10) ** -25 for z in tried):
                    continue
                tried.append(y)
                r = _res(eqs, y)
                if r < mp.mpf(10) ** -30:
                    add(snap(eqs, y, r))
                    break
    # (a real start in the chamber that refined to nothing found is reported (stderr; a4_curves logs it): ixoic
    #  sheet 0's curve 210 lost two crossings so, silently, before the equations were scaled)
    for x in failed:
        if np.max(np.abs(x.imag)) < 1e-6 and min(x.real.min(), 1 - x.real.sum()) > -1e-9 and \
                not any(max(abs(float(z[i]) - x.real[i]) for i in range(3)) < 1e-6 for z in found):
            sys.stderr.write(f"unresolved {blk.get('tag', '?')} {np.round(x.real, 9).tolist()}\n")
    return found


def points_lines(out, s0, nvar=5):
    """Singular's output of a4_curves' field script (blocks of E/K/N/M lines per job) read into "P tag ..." lines,
    as solve() would have printed them (every coordinate to 30 digits, s its value), for every point found."""
    blocks, order = {}, []
    for line in out.splitlines():
        if line[:2] not in ("E ", "K ", "N ", "M ", "X "):
            continue
        parts = line.split(" ", 2)
        tag = parts[1]
        if line[0] == "X":                     # (the start of a job's block)
            blocks[tag] = {"E": [], "K": [], "N": [None] * 3, "M": {}, "tag": tag}
            order.append(tag)
            continue
        b = blocks[tag]
        rest = parts[2] if len(parts) > 2 else ""
        if line[0] == "E":
            b["E"] += [g for g in rest.split(",") if g.strip() not in ("", "0")]
        elif line[0] == "K":
            b["K"] = [m for m in rest.split(",") if m.strip()]
        elif line[0] == "N":
            j, p = rest.split(" ", 1)
            b["N"][int(j) - 1] = p
        else:
            j, i, p = rest.split(" ", 2)
            b["M"][(int(j) - 1, int(i) - 1)] = p
    lines = []
    for tag in order:
        for y in solve_block(blocks[tag], s0):
            b4 = 1 - y[0] - y[1] - y[2]
            vals = [mp.nstr(v, 30, strip_zeros=False) for v in (y[0], y[1], y[2], b4, s0)][:nvar]
            lines.append(f"P {tag} " + " ".join(vals))
    return lines


if __name__ == "__main__":
    # (run apart from a4_curves, Singular's output on stdin: its worker threads then solve in parallel, where in one
    #  process Python's lock held them to one core)
    import sys
    s0 = mp.mpf(sys.argv[1])
    print("\n".join(points_lines(sys.stdin.read(), s0, int(sys.argv[2]))))
