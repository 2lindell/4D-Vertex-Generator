"""What the exact pipeline (a4_curves, a4_arcs, a4_exactmap, a4_walls, a4_exactpieces) needs to know of a group:
its surfaces, the field, the domain it is drawn on, the swap, how a point is classified, and its shapes.

The pipeline always works in coordinates b1..b4 >= 0 (summing to 1) of its domain tetrahedron, whose four faces are
b_k = 0 (the first four surfaces). For the A4 groups the domain is the A4 chamber and b is beta. For the F4 groups the
domain is the union of F4 chambers that holds the whole fundamental domain (as one tetrahedron):

  * kicontic [[3,4,3]]+ and iocontic [[3,4,3]+]: the chamber C (b = beta);
  * oxitic [[3+,4,3+]]: C, r1 C, r4 C and r1 r4 C, the tetrahedron with faces beta2 = 0, beta1 + beta2 = 0, beta3 = 0 and
    beta3 + beta4 = 0 (r1 and r4 commute with the far mirrors, so the four chambers make one tetrahedron); b is those four
    forms. The swap maps it to itself (r1 C <-> r4 C) and oxitic's domain is half of it. In C and r1 r4 C the walls are
    oxitic's (sheet ox: r1 r4 normalises oxitic), in r1 C and r4 C those of its mirror image (sheet oxb), carried there.

F4's forms are over Q(sqrt2): Singular gets sqrt2 as a fifth variable s with s^2 - 2 in every ideal, and only points with
s = +sqrt2 are kept.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from datapath import DP  # noqa: E402  (F4 data in f4_atlas/exact)
ROOT = os.path.dirname(HERE)
CON = os.path.join(ROOT, "contic_atlas")
B = sp.symbols("b1 b2 b3 b4")
F4_GROUPS = {"kicontic": "ki", "iocontic": "io", "oxitic": "ox"}


class Spec:
    group = None
    sub = None
    f4 = False
    vars = "b1,b2,b3,b4"
    extra = ""                      # (more generators for every ideal: s^2 - 2 for F4)
    nvar = 4
    L = "b1+b4"
    LV = np.array([1.0, 0.0, 0.0, 1.0])
    perm = [3, 2, 1, 0]             # (the swap, as a permutation of b; None: no swap)
    syms = None                     # (the domain's symmetries for the curves, as permutations of b; default [perm])
    tags = None                     # (per surface, the chambers of the domain it matters in; None: everywhere)
    M = np.eye(4)                   # (beta = M b: the domain's coordinates to the chamber's betas)
    # (the field's square root, as s in Singular: sqrt2 for F4, sqrt5 for H4; minpoly is s's equation)
    root = sp.sqrt(2)
    rootval = 2 ** 0.5
    minpoly = "s^2-2"

    # surfaces: names and sympy expressions in B (sqrt(2) allowed)
    names = []
    exprs = []

    def swap(self, x):
        return None if self.perm is None else np.asarray(x)[self.perm]

    def keep_point(self, z):
        """z: the solution's coordinates (complex). The real ones of the domain, with s the field's own root (+sqrt2
        for F4; for a quartic root, the real one meant, not another real conjugate)."""
        if self.nvar == 5 and not (abs(z[4].imag) < 1e-20 and abs(z[4].real - self.rootval) < 1e-9 * max(1, self.rootval)):
            return False
        return max(abs(v.imag) for v in z[:4]) <= 1e-20 and min(v.real for v in z[:4]) >= -1e-20

    def poly_str(self, e):
        """The polynomial for Singular: its denominators cleared (Singular reads b^3/2 as b^(3/2)), sqrt(2) as s."""
        S_ = sp.Symbol("s")
        to_s = getattr(self, "to_s", None)              # (a field of more than one root: symmap.field)
        e = to_s(e) if to_s else sp.expand(sp.expand(e).subs(self.root, S_))
        den = sp.ilcm(*[sp.fraction(c)[1] for c in sp.Poly(e, *B, S_).coeffs()] + [1])
        e = sp.expand(e * den)
        return sp.sstr(e).replace("**", "^")

    def sympify(self, text):
        return sp.sympify(text.replace("^", "**"), locals={"s": self.root})


def a4_spec(group):
    import a4_pieces as P
    sp_ = Spec()
    sp_.group = group
    path = DP(f"a4_curves_{group}_stage1.json")
    if os.path.exists(DP(f"a4_closed_{group}.pkl")):
        names = pickle.load(open(DP(f"a4_closed_{group}.pkl"), "rb"))["surfaces"]
    else:
        names = load_curves(group)["surfaces"]
    sp_.names = names
    sp_.exprs = [P.surf_of(n).expr for n in names]
    import a4_snub as SN
    sp_.sub = SN.SUB[group]
    sp_.classify = lambda pts, tol=1e-7: [k for _, k in SN.classify_many(pts, sp_.sub, tol=tol)]
    return sp_


# ------------------------------------------------------------------------------------------------ F4
def f4_frame():
    """Exact unit roots of F4 (contic_atlas/group.py), and each reflection's action on beta: beta(r y) = W beta(y)."""
    sys.path.insert(0, CON)
    r2 = sp.sqrt(2)
    roots = sp.Matrix([[0, 1, -1, 0], [0, 0, 1, -1], [0, 0, 0, 1],
                       [sp.Rational(1, 2), -sp.Rational(1, 2), -sp.Rational(1, 2), -sp.Rational(1, 2)]])
    U = sp.Matrix([[v / sp.sqrt(sum(w ** 2 for w in roots.row(i))) for v in roots.row(i)] for i in range(4)])
    Ui = sp.simplify(U.inv())
    W = []
    for k in range(4):
        u = U.row(k).T
        R = sp.eye(4) - 2 * u * u.T
        W.append(sp.simplify(U * R * Ui))           # (beta(r_k y) = U r_k y = U r_k U^-1 beta(y))
    return U, Ui, W


def same_surface(e, f):
    p, q = sp.Poly(sp.expand(e), *B).as_dict(), sp.Poly(sp.expand(f), *B).as_dict()
    if p.keys() != q.keys():
        return False
    m = next(iter(p))
    # (crosswise, no division: products of square roots of integers expand to one form, also over Q(sqrt2, sqrt5))
    return all(sp.expand(p[k] * q[m] - q[k] * p[m]) == 0 for k in p)


def f4_spec(group):
    sub = F4_GROUPS[group]
    sp_ = Spec()
    sp_.group, sp_.sub, sp_.f4 = group, sub, True
    sp_.vars, sp_.extra, sp_.nvar = "b1,b2,b3,b4,s", "s^2-2", 5
    U, Ui, W = f4_frame()
    I4 = sp.eye(4)
    if group == "oxitic":
        # (b = (beta2, beta1 + beta2, beta3, beta3 + beta4): the faces of C u r1 C u r4 C u r1 r4 C)
        Bm = sp.Matrix([[0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]])
        sheets = [("ox", I4, "C"), ("ox", W[0] * W[3], "Q"), ("oxb", W[0], "R1"), ("oxb", W[3], "R4")]
        sp_.perm = [2, 3, 0, 1]
        sp_.L, sp_.LV = "b1+b3", np.array([1.0, 0.0, 1.0, 0.0])
        # (r1 r4 normalises oxitic too: on T it swaps b1, b2 and b3, b4 (r1 C <-> r4 C... and C <-> r1 r4 C); the
        #  curves use it and its product with the swap)
        sp_.syms = [[2, 3, 0, 1], [1, 0, 3, 2], [3, 2, 1, 0]]
    else:
        Bm = I4
        sheets = [(sub, I4, None)]
    Minv = Bm.inv()                                   # (beta = Minv b)
    sp_.M = np.array(Minv.evalf(), float)
    bvec = sp.Matrix(B)
    names, exprs = [f"b{k + 1}" for k in range(4)], list(B)
    ALL = frozenset(t_ for _, _, t_ in sheets) if group == "oxitic" else None
    tags = [ALL] * 4
    if group == "oxitic":
        # (the mirrors inside T, beta1 = 0 between C and r1 C, beta4 = 0 between C and r4 C: every face is cut there)
        names += ["mirror beta1 (inside)", "mirror beta4 (inside)"]
        exprs += [B[1] - B[0], B[3] - B[2]]
        tags += [ALL, ALL]

    def same(e, f):
        """e and f the same surface: proportional, coefficient by coefficient, exactly over Q(sqrt2)."""
        return same_surface(e, f)

    for sheet, Wg, tag in sheets:
        data = json.load(open(os.path.join(CON, f"snub_map_{sheet}.json")))
        for text in data["surfaces"]:
            e = sp.sympify(text)
            # (the sheet's surface, a form in the chamber's betas, carried to the chamber g C: a point y there is on it
            #  when g^-1 y is, beta(g^-1 y) = W_g beta(y) (W_g its own inverse for a reflection; r1 r4 = r4 r1))
            bt = Wg * (Minv * bvec)
            f = sp.expand(e.subs({sp.Symbol(f"b{k + 1}"): bt[k] for k in range(4)}, simultaneous=True))
            if not (f.free_symbols & set(B)):
                continue
            for fac, _ in sp.factor_list(sp.Poly(f, *B, extension=sp.sqrt(2)))[1]:
                fac = fac.as_expr()
                if not fac.free_symbols & set(B):
                    continue
                old = next((k for k, g in enumerate(exprs) if same(fac, g)), None)
                if old is not None:
                    if tags[old] is not None:
                        tags[old] = tags[old] | {tag}
                    continue
                names.append(f"{sheet}{'' if Wg == I4 else ' moved'}: {sp.sstr(fac)[:60]}")
                exprs.append(sp.expand(fac))
                tags.append(None if tag is None else frozenset({tag}))
    # (each surface's swap image too: the atlas found the walls on the half beta1 >= beta4 only)
    if sp_.perm is not None:
        k0 = len(exprs)
        for i in range(4, k0):
            g = exprs[i].subs({B[j]: B[sp_.perm[j]] for j in range(4)}, simultaneous=True)
            tg = None if tags[i] is None else frozenset({"R1": "R4", "R4": "R1"}.get(x, x) for x in tags[i])
            old = next((k for k, h in enumerate(exprs) if same(g, h)), None)
            if old is not None:
                if tags[old] is not None:
                    tags[old] = tags[old] | tg
                continue
            names.append("swap of " + names[i])
            exprs.append(sp.expand(g))
            tags.append(tg)
    sp_.names, sp_.exprs = names, exprs
    if sp_.syms is None:
        sp_.syms = [] if sp_.perm is None else [sp_.perm]
    # (oxitic: the chambers of T each surface bounds walls in (C, r1 r4 C = Q, r1 C = R1, r4 C = R4); only surfaces
    #  sharing a chamber are met with each other: elsewhere a surface's faces are no wall and are merged away)
    sp_.tags = None if group != "oxitic" else [sorted(x) for x in tags]
    Mnp = sp_.M

    def classify(points, tol=1e-7):
        betas = [Mnp @ np.asarray(p, float) for p in points]
        betas = [list(map(float, b / np.linalg.norm(b))) for b in betas]
        code = ("import json, sys, numpy as np\nimport group as G\nP = json.loads(sys.stdin.read())\n"
                f"print(json.dumps([G.label(np.asarray(p, float), {tol})[1] for p in P]))")
        from concurrent.futures import ThreadPoolExecutor

        def run(chunk):
            r = subprocess.run([sys.executable, "-c", code], input=json.dumps(chunk), capture_output=True, text=True,
                               cwd=CON, env={**os.environ, "CONTIC_SUB": sub}, check=True)
            return json.loads(r.stdout)
        if not betas:
            return []
        k = max(1, -(-len(betas) // 4))
        chunks = [betas[i:i + k] for i in range(0, len(betas), k)]
        with ThreadPoolExecutor(4) as ex:
            parts = list(ex.map(run, chunks))
        return [x for p in parts for x in p]
    sp_.classify = classify
    return sp_


def _v(x):
    return json.loads(x) if isinstance(x, str) else x


# (the kicontic and iocontic names: their kidecaic / iodecaic counterparts' current names (after the pybosid shift of
#  2026-11-16) with -sid -> -sc and -bid -> -bic. The 55 kicontic shapes pair one to one with the 55 kidecaic ones by kind
#  and edges at a vertex; where two share those, by the nearest counterpart on the map. The list of 2026-11-29 has the
#  regions, the iocontic names and the shared shapes so; its -pybosc / -bybosc letters are those from before the shift)
NEW_NAMES = {
    "kicontic": {
        "sabosc": "abosc", "mabosc_or_gabosc_1": "zebosc", "mabosc_or_gabosc_2": "hebosc",
        "region_02_1152v_5280c": "gabosc", "region_03_1152v_5280c": "debosc", "region_07_1152v_5280c": "ebosc",
        "region_08_1152v_5280c": "bebosc", "region_09_1152v_6432c": "dedwebosc", "region_10_1152v_6432c": "bedwebosc",
        "region_11_1152v_6432c": "zedwebosc", "region_12_1152v_6432c": "edwebosc", "region_13_1152v_6432c": "adwebosc",
        "region_14_1152v_6432c": "gadwebosc",
        "wall_02_1152v_3552c": "apybosc", "wall_08_1152v_3552c": "bepybosc",
        "wall_28": "thepybosc", "wall_23": "hepybosc", "wall_29": "zepybosc", "wall_31": "epybosc",
        "wall_03_1152v_3552c": "depybosc", "wall_07_1152v_3552c": "gapybosc",
        "wall_27": "gabybosc", "wall_30": "debybosc", "wall_32": "bebybosc", "wall_24": "abybosc",
        "line_25": "sawbosc", "line_26": "gawbosc",
    },
    "iocontic": {"gosbic": "mosbic", "region_03_1152v_4704c": "gosbic", "wall_06": "bipyosbic"},
}


SEED_HOW = {}     # (group -> shape -> which seed f4_shapes gives it, in words)


# (the seed solve places every wall and line at its central seed, the deepest point of the shape, where the atlas has
#  one: a most even seed can lie where many surfaces cross, a point of the map, where it names no one arc or face)
CENTRAL = False


def f4_shapes(group):
    """The group's shapes from the contic / toxitic atlases: (name, kind, point in the domain's coordinates). A wall,
    line or point at the atlas's own seed (found on it), a region at its deepest point; a shape of the mirror sheet
    oxb carried to r1 C, where it lies under oxitic."""
    U, Ui, W = f4_frame()
    out = []
    if group in ("kicontic", "iocontic"):
        sub = F4_GROUPS[group]
        O = json.load(open(os.path.join(CON, f"optimized_seeds_{sub}.json")))["shapes"]
        C = {r["name"]: r for r in json.load(open(os.path.join(CON, f"central_seeds_{sub}.json")))["shapes"]}
        # (as on the decaic and contic pages: a region at its central seed, a wall or line at its most even seed,
        #  or at its central seed where the most even one is on its edge)
        ren = NEW_NAMES.get(group, {})

        def pick(r, C):
            central = r["kind"] == "region" or (r["kind"] != "point" and (r["status"].startswith("infimum") or CENTRAL))
            how = SEED_HOW.setdefault(group, {})
            nm = ren.get(r["name"], r["name"])
            if central and r["name"] in C:
                how[nm] = ("central seed (the deepest point of the region)" if r["kind"] == "region" else
                           "central seed (its most even seed is on its edge)")
                return C[r["name"]]["centre"]
            how[nm] = "the point" if r["kind"] == "point" else "most even seed (least longest / shortest edge)"
            return r["start"] if r["kind"] in ("region", "point") else r.get("off_seed", r["start"])
        for r in O:
            out.append((r["name"], r["kind"], np.asarray(_v(pick(r, C)), float)))
        # (the shapes found later: by the crossing search and the region closure check, at their seeds)
        for extra in (f"crossings_{sub}.json", f"closure_walls_{sub}.json"):
            path = os.path.join(CON, extra)
            if os.path.exists(path):
                for r in json.load(open(path))["shapes"]:
                    b = _v(r["central"]) if r.get("central") else _v(r["seed"])
                    SEED_HOW.setdefault(group, {})[ren.get(r["name"], r["name"])] = (
                        "central seed (the deepest point of the shape)" if r.get("central") else "the atlas's seed")
                    out.append((r["name"], r["kind"], np.asarray(b, float)))
        # (the contic shapes the group shares, as the names list gives them: on a mirror a seed's rotations give its
        #  reflection too, so contic's walls, lines and points there are this group's own)
        sys.path.insert(0, os.path.join(ROOT, "pages"))
        import contic_names
        Cc = {r["name"]: r for r in json.load(open(os.path.join(CON, "central_seeds.json")))["shapes"]}
        for r in json.load(open(os.path.join(CON, "optimized_seeds.json")))["shapes"]:
            also = contic_names.CONTIC.get(r["name"], ("", ""))[1]
            if r["kind"] != "region" and group.capitalize() in also.split(", "):
                out.append((r["name"], r["kind"], np.asarray(_v(pick(r, Cc)), float)))
        return [(ren.get(n, n), k, b) for n, k, b in out]
    return oxitic_shapes(W)


# (three of the atlas's oxitic "walls" are curves in a mirror, each where two of the mirror's walls meet: their seeds lie
#  on the mirror and on a second surface (totabertetic: beta4 = 0 and the quadric of stitosbetic), and every point
#  beside them in the mirror reads one of the two walls (tetabertetic: gabertetic | sabertetic; totabertetic:
#  mabertetic | sabertetic; tatbitutic: gabtutic | sabtutic). In the map they are lines)
MIRROR_CURVES = {"tetabertetic", "totabertetic", "tatbitutic"}


def oxitic_shapes(W):
    """Oxitic's shapes in its map, the tetrahedron C u r4 C: sheet ox (oxitic orbits) in C, sheet oxb (their mirror
    images) in r4 C, glued across the mirror beta4 = 0 (toxitic_atlas/toxitic_shapes.md). Every shape at its seed (a
    region, and a wall or line where CENTRAL, at its central seed, which can lie across a mirror, in the other sheet),
    each also at its image under the swap of its own chamber (C's swap; in r4 C, r4 swap r4); a seed in r1 C or r1 r4 C
    carried by r4 r1 (which maps oxitic orbits to congruent ones) into r4 C or C. The 4 points and the lines on the
    chamber's edges and fold line from the shape list; a shape the list puts on both sheets also in the other sheet: at
    its seed reflected where it lies on a mirror, else at the oxb map's example of its type."""
    Bm = np.array([[0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]], float)
    W1 = np.array(W[0].evalf(), float)
    W4 = np.array(W[3].evalf(), float)
    T = os.path.join(ROOT, "toxitic_atlas")
    L = json.load(open(os.path.join(T, "toxitic_shapes.json")))["oxitic"]
    L = L if isinstance(L, list) else L["shapes"]
    by_key = {s_["key"]: s_ for s_ in L}
    oxb_map = json.load(open(os.path.join(ROOT, "contic_atlas", "snub_map_oxb.json")))
    oxb_ex = {t["signature"]: np.asarray(t["example"], float) for t in oxb_map["types"]}

    Ws = [np.array(w.evalf(), float) for w in W]

    def images(beta, odd=False):
        """beta into C u r4 C: reflected back across the mirrors it lies beyond until in C, counting the reflections
        (and one more for a seed of sheet oxb, given in its own half-chamber); an even count is an oxitic orbit, in C,
        an odd one a mirror image, at its point of C reflected into r4 C. With its swap image there."""
        c = np.asarray(beta, float).copy()
        for _ in range(64):
            j = int(np.argmin(c))
            if c[j] >= -1e-12:
                break
            c = Ws[j] @ c
            odd = not odd
        c = np.clip(c, 0, None)
        pts = [c, c[::-1].copy()]
        return [W4 @ p_ for p_ in pts] if odd else pts
    out, seen = [], set()

    sys.path.insert(0, CON)
    from given_names import OXITIC as GIVEN          # (the community's names, by key: pages/oxitic_match.py)
    key_of = {r_["name"]: r_["key"] for f_ in ("ox", "oxb")
              for r_ in json.load(open(os.path.join(T, f"opt_central_{f_}.json")))["shapes"]}
    key_of.update({s_.get("name"): s_["key"] for s_ in L if s_.get("name")})

    def add(name, kind, beta, odd=False):
        kind = "line" if name in MIRROR_CURVES else kind
        name = GIVEN.get(key_of.get(name), name)
        for b_ in images(beta, odd):
            k = (name, tuple(np.round(b_, 9)))
            if k not in seen:
                seen.add(k)
                out.append((name, kind, Bm @ b_))
    named = set()
    for sheet in ("ox", "oxb"):
        o = json.load(open(os.path.join(T, f"opt_central_{sheet}.json")))
        o = o["shapes"] if isinstance(o, dict) and "shapes" in o else o
        for r in o:
            b = np.asarray(_v(r["central"] if (r["kind"] == "region" or (CENTRAL and r["kind"] != "point"))
                              and r.get("central") else r["seed"]), float)
            add(r["name"], r["kind"], b, odd=(sheet == "oxb"))
            named.add(r["key"])
            sh = by_key.get(r["key"], {})
            if sheet == "ox" and "oxb" in sh.get("sheets", []):
                seed = np.asarray(_v(r["seed"]), float)
                if abs(seed[1]) < 1e-12 or abs(seed[2]) < 1e-12 or abs(seed[3]) < 1e-12 or abs(seed[0]) < 1e-12:
                    add(r["name"], r["kind"], seed, odd=True)   # (on a mirror: the same polychoron, mirrored)
                elif sh.get("signature") in oxb_ex:
                    add(r["name"], r["kind"], oxb_ex[sh["signature"]], odd=True)
    # (the shape list's points, and lines of the chamber's edges and fold line, not in the seed files)
    for sh in L:
        if sh["key"] in named:
            continue
        nm = sh.get("name") or f"oxitic_{sh['kind']}_{sh['key'][:6]}"
        seed = np.asarray(sh["seed"], float)
        add(nm, sh["kind"], seed, odd=(sh.get("sheet") == "oxb"))
        if "oxb" in sh.get("sheets", []) and sh.get("sheet") != "oxb":
            add(nm, sh["kind"], seed, odd=True)
    return out


# ------------------------------------------------------------------------------------------------ H4
HY = os.path.join(ROOT, "hyic_atlas")
H4_GROUPS = {f"ixitic{i}": f"ix{i}" for i in range(10)}


def factor_q5(e, B):
    """The factors of a polynomial over Q(sqrt5), by Singular (factorize, the ring's minpoly s^2 - 5): sympy's factoring
    over the extension can take hours on a quartic. -> the factors as sympy text (sqrt(5) for s)."""
    import subprocess
    import tempfile
    s_ = sp.Symbol("s")
    P = sp.Poly(sp.expand(e.subs(sp.sqrt(5), s_)), *B, s_, domain="QQ")
    P = P.clear_denoms()[1]                 # (integer coefficients: Singular's parser trips on b^2*s/2 in this ring)
    txt = sp.sstr(P.as_expr()).replace("**", "^")
    code = (f"ring r = (0,s),({','.join(str(b) for b in B)}),dp; minpoly = s^2-5;\n"
            f"poly f = {txt};\nlist L = factorize(f, 1);\nint i; for (i = 1; i <= size(L[1]); i++) {{ print(L[1][i]); "
            "print(\"@@\"); }\nquit;\n")
    with tempfile.NamedTemporaryFile("w", suffix=".sing", delete=False) as fh:
        fh.write(code)
    out = subprocess.run(["Singular", "-q", fh.name], capture_output=True, text=True, check=True).stdout
    os.remove(fh.name)
    if "? " in out or "error" in out:
        raise ValueError(f"Singular could not factor {txt[:80]}: {out[:300]}")
    loc = {str(b): b for b in B} | {"s": sp.sqrt(5)}
    facs = []
    for chunk in out.split("@@"):
        t = chunk.strip().replace("^", "**")
        if not t:
            continue
        f = sp.expand(sp.sympify(t, locals=loc))
        if f.free_symbols & set(B):
            facs.append(sp.sstr(f))
    # (the check: the factors' product is the polynomial, up to a constant)
    Pe = sp.Poly(sp.expand(e), *B, extension=sp.sqrt(5))
    Pp = sp.Poly(sp.expand(sp.Mul(*[sp.sympify(f, locals=loc) for f in facs])), *B, extension=sp.sqrt(5))
    m = Pe.monoms()[0]
    c = sp.radsimp(Pe.coeff_monomial(m) / Pp.coeff_monomial(m)) if Pp.coeff_monomial(m) != 0 else None
    if c is None or not (Pe - Pp * c).is_zero:
        raise ValueError(f"Singular's factors of {txt[:80]} do not multiply back to it")
    return facs


def h4_spec(group):
    """An ixitic sheet (hyic_atlas/group.py, HYIC_SUB = ix<i>): the H4 chamber C itself (b = beta), read under the
    sheet's conjugate g_i^-1 E g_i, so the chamber stands for the chamber g_i C of ixitic's ten (the sphere modulo
    ixitic). Its surfaces: the four mirrors and the sheet's walls (snub_map_ix<i>.json, completed by
    ixitic_surfaces.py), each factored over Q(sqrt5). No swap (H4 has no diagram symmetry)."""
    sub = H4_GROUPS[group]
    sp_ = Spec()
    sp_.group, sp_.sub = group, sub
    sp_.vars, sp_.extra, sp_.nvar = "b1,b2,b3,b4,s", "s^2-5", 5
    sp_.root, sp_.rootval, sp_.minpoly = sp.sqrt(5), 5 ** 0.5, "s^2-5"
    sp_.perm, sp_.syms, sp_.tags = None, [], None
    sp_.L, sp_.LV = "b1+b4", np.array([1.0, 0.0, 0.0, 1.0])
    sp_.M = np.eye(4)
    names, exprs = [f"b{k + 1}" for k in range(4)], list(B)
    data = json.load(open(os.path.join(HY, f"snub_map_{sub}.json")))
    # (each surface's factors over Q(sqrt5), kept in exact/h4_factors_<sheet>.json: factoring a sheet's surfaces
    #  takes minutes; a surface's text is its key, so a changed surface is factored again)
    cpath = os.path.join(HERE, "exact", f"h4_factors_{sub}.json")
    try:
        cache = json.load(open(cpath))
    except (FileNotFoundError, ValueError):
        cache = {}
    loc = {f"b{k + 1}": B[k] for k in range(4)}
    for text in data["surfaces"]:
        e = sp.expand(sp.sympify(text, locals=loc))
        if not (e.free_symbols & set(B)):
            continue
        if text not in cache:
            cache[text] = factor_q5(e, B)
            os.makedirs(os.path.dirname(cpath), exist_ok=True)
            json.dump(cache, open(cpath, "w"), indent=0)
        for ftext in cache[text]:
            fac = sp.expand(sp.sympify(ftext, locals={**loc, "sqrt": sp.sqrt}))
            if not fac.free_symbols & set(B):
                continue
            if any(same_surface(fac, g) for g in exprs):
                continue
            names.append(f"{sub}: {sp.sstr(fac)[:60]}")
            exprs.append(fac)
    sp_.names, sp_.exprs = names, exprs

    def classify(points, tol=1e-7):
        betas = [list(map(float, np.asarray(p, float) / np.sum(p))) for p in points]
        code = ("import json, sys, numpy as np\nimport group as G\nP = json.loads(sys.stdin.read())\n"
                f"print(json.dumps([G.label(np.asarray(p, float), {tol})[1] for p in P]))")
        from concurrent.futures import ThreadPoolExecutor

        def run(chunk):
            r = subprocess.run([sys.executable, "-c", code], input=json.dumps(chunk), capture_output=True, text=True,
                               cwd=HY, env={**os.environ, "HYIC_SUB": sub}, check=True)
            return json.loads(r.stdout)
        if not betas:
            return []
        k = max(1, -(-len(betas) // 4))
        chunks = [betas[i:i + k] for i in range(0, len(betas), k)]
        with ThreadPoolExecutor(4) as ex:
            parts = list(ex.map(run, chunks))
        return [x for p in parts for x in p]
    sp_.classify = classify
    return sp_


_CACHE = {}


def _symmap_spec(group):
    """A symmetry defined in ../symmap (its sheets' specs built from the definition), else None."""
    try:
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        from symmap.hooks import spec_for_group
    except ImportError:
        return None
    return spec_for_group(group)


def get(group):
    if group not in _CACHE:
        _CACHE[group] = _symmap_spec(group) or (
            f4_spec(group) if group in F4_GROUPS else h4_spec(group) if group in H4_GROUPS
                         else a4_spec(group))
    return _CACHE[group]


if __name__ == "__main__":
    for g in sys.argv[1:]:
        s = get(g)
        print(g, len(s.names), "surfaces;", "M =", np.round(s.M, 3).tolist())
        for n, e in list(zip(s.names, s.exprs))[:8]:
            print("  ", n[:50], "|", s.poly_str(e)[:80])


def load_curves(group):
    """a4_curves_<group>.json, or its gzipped copy (kept in git when the json is over GitHub's file limit)."""
    import gzip
    path = DP(f"a4_curves_{group}.json")
    if os.path.exists(path):
        return json.load(open(path))
    return json.load(gzip.open(path + ".gz", "rt"))
