"""Names for the duo maps' shapes, from where their vertices sit on the torus (the two angles of each vertex).

The orbit's angles take na values on circle 1 and nb on circle 2; the vertices are a pattern in that na x nb grid.
Six patterns cover every shape of the 444 maps, each named after the formal list (pages/4D isogonals.txt), which
names them for one polygon pair, and extended to every pair with the community's two-polygon form ("triangular-
hexagonal duoprism", smaller polygon first, as polytope.net's Category A does):

  every point (product)          m-n duoprism, m = na, n = nb            (list: triangular duoprism, tesseract, ...)
  checkerboard                   m-n duoantiprism, m = na/2, n = nb/2    (list: triangular, digonal-square duoantiprism)
  one way alternate, other way   n-2m prismantiprismoid                 (list: digonal-square prismantiprismoid;
    in pairs of equal rows         n = alternated count/2, 2m = paired count/2, in that order (Klitzing's (n,2m)-pap,
                                   the edge-alternated 2n-4m duoprism; n-2m and m-2n are different shapes))
  both ways in pairs             m-n truncatoprismantiprismoid, /4, /4   (list: triangular truncatoprismantiprismoid)
  period 4, rows shifted 0,2,1,3 snub m-n prismantiprismoid, /4, /4      (list: snub triangular prismantiprismoid)
  period 4, rows shifted 0,1,2,3 m-n tetraswirlprism, /4, /4             (list: triangular tetraswirlprism)

A product or checkerboard whose polygon is not regular (angles not evenly spaced at the chamber's centre, so in no
seed of that place) has a di-n-gon there (two gaps in turn: checked on every such shape), named as Username5243
proposed in place of the list's "subsymmetrical": square-ditrigonal duoprism, ditrigonal-square duoantiprism.
Each name is checked to come with one set of counts
(vertices / cells / faces / edges) for its pair on every map. Shapes the list names directly are marked "listed".
Short names (also the ids): Klitzing's (polytope.net Category A agrees up to decagons) where given, else built the same
way (short_of below); shortids.json keeps one id per shape across all maps.

    python names.py      # names the maps in place and writes names.json: {map file: {type id: {"name", "short"?,
                         #   "listed"?}}}; build_maps.py names a map as it builds it
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import duomap as D      # noqa: E402
import families as F    # noqa: E402

ADJ = {2: "digonal", 3: "triangular", 4: "square", 5: "pentagonal", 6: "hexagonal", 7: "heptagonal",
       8: "octagonal", 9: "enneagonal", 10: "decagonal", 12: "dodecagonal", 14: "tetradecagonal",
       16: "hexadecagonal", 18: "octadecagonal", 20: "icosagonal", 24: "icositetragonal", 28: "icosioctagonal", 30: "triacontagonal",
       32: "triacontadigonal", 36: "triacontahexagonal", 40: "tetracontagonal"}
# polytope.net Category A: the convex duoprisms up to decagons, except the two the confirmed list (Dec 2026) names
# anew, both stems written out: titdip (Klitzing's triddip), sisdip (tes)
SHORT = {(3, 3): "titdip", (4, 4): "sisdip", (5, 5): "pedip", (6, 6): "hiddip", (7, 7): "hedip", (8, 8): "odip",
         (9, 9): "edip", (10, 10): "dedip", (3, 6): "thiddip", (3, 4): "tisdip", (3, 8): "todip",
         (4, 6): "shiddip", (6, 8): "hodip", (4, 8): "sodip", (3, 5): "trapedip", (3, 7): "thedip",
         (3, 9): "tedip", (3, 10): "tradedip", (4, 5): "squipdip", (4, 7): "squahedip", (4, 9): "sendip",
         (4, 10): "squadedip", (5, 6): "phiddip", (5, 7): "phedip", (5, 8): "podip", (5, 9): "peendip",
         (5, 10): "padedip", (6, 7): "hahedip", (6, 9): "hendip", (6, 10): "hadedip", (7, 8): "heodip",
         (7, 9): "heendip", (7, 10): "hedadip", (8, 9): "oedip", (8, 10): "odedip", (9, 10): "edidip"}
# Klitzing (bendwavy.org/klitzing/incmats/n-m-dip.htm): the duoprisms with a 12- or 16-gon
SHORT.update({(3, 12): "titwadip", (4, 12): "sitwadip", (5, 12): "pitwadip", (6, 12): "hitwadip", (7, 12): "hetwadip",
              (8, 12): "otwadip", (9, 12): "etwadip", (10, 12): "datwadip", (12, 12): "twaddip", (3, 16): "theddip",
              (4, 16): "sheddip", (5, 16): "pheddip", (6, 16): "haheddip", (7, 16): "heheddip", (8, 16): "oheddip",
              (9, 16): "eheddip", (10, 16): "daheddip", (12, 16): "twaheddip", (16, 16): "heddip"})
# duoantiprisms (Klitzing, sns2sms.htm, and the Polytope Wiki's Bowers-style acronyms), smaller polygon first
SHORT_DAP = {(3, 3): "triddap", (3, 4): "tisdap", (3, 5): "trapedap", (3, 6): "thiddap", (4, 4): "squiddap",
             (4, 5): "squipdap", (4, 6): "shiddap", (5, 5): "pedap", (5, 6): "phiddap", (6, 6): "hiddap"}
# n-2m prismantiprismoids (Polytope Wiki), in the name's order
SHORT_PAP = {(3, 4): "tispap", (3, 6): "thipap", (4, 6): "shipap"}
# ---- short names (Bowers style) for every shape: Klitzing's where he gives one, else built the same way ----
# stems: F = a polygon written first (the smaller, or a prismantiprismoid's alternated one), S = written second,
# N = both polygons the same. Klitzing's own (3..10, 12, 16) are kept; the rest extend them (tetradecagon "ted",
# octadecagon "oked", icosagon "ic", icositetragon "itet", icosioctagon "iok", triacontadigon "trid",
# triacontahexagon "trih", tetracontagon "tek").
STEM_F = {2: "di", 3: "t", 4: "s", 5: "p", 6: "ha", 7: "he", 8: "o", 9: "e", 10: "da", 12: "twa", 14: "teda",
          16: "heda", 18: "okeda", 20: "ica", 24: "iteta", 28: "ioka", 32: "trida", 36: "triha", 40: "teka"}
STEM_S = {2: "di", 3: "tri", 4: "is", 5: "pe", 6: "hi", 7: "he", 8: "o", 9: "en", 10: "de", 12: "twa", 14: "ted",
          16: "hed", 18: "oked", 20: "ic", 24: "itet", 28: "iok", 32: "trid", 36: "trih", 40: "tek"}
STEM_N = {2: "di", 3: "tri", 4: "squi", 5: "pe", 6: "hi", 7: "he", 8: "o", 9: "e", 10: "de", 12: "twa", 14: "ted",
          16: "hed", 18: "oked", 20: "ic", 24: "itet", 28: "iok", 32: "trid", 36: "trih", 40: "tek"}
# the endings: prismantiprismoids "pap" (Klitzing's tispap, thipap, shipap) and, new, "tapap" (truncato-),
# "snap" (snub) and "tetswip" (tetraswirlprism); a di-n-gon's stem is STEM_DI (short_di)
END = {"duoprism": "dip", "duoantiprism": "dap", "prismantiprismoid": "pap", "truncatoprismantiprismoid": "tapap",
       "snub prismantiprismoid": "snap", "tetraswirlprism": "tetswip"}


def stem(m, n, ordered=False):
    """the two polygons' stem: N for one polygon, else F (first) + S (second); smaller first unless ordered."""
    if m == n:
        return STEM_N[m]
    if not ordered:
        m, n = sorted((m, n))
    f, s = STEM_F[m], STEM_S[n]
    if m == 3 and s[0] == "t":
        f = "ti"                                  # (as Klitzing's titwadip)
    return f + s


def short_of(kind, mn):
    """the shape's short name (regular polygons); Klitzing's own where he gives one."""
    m, n = mn
    key = tuple(sorted(mn))
    if kind == "duoprism" and key in SHORT:
        return SHORT[key]
    if kind == "duoantiprism" and key in SHORT_DAP:
        return SHORT_DAP[key]
    if kind == "duoantiprism" and key in SHORT and key[0] != key[1]:
        return SHORT[key][:-3] + "dap"            # (Klitzing's duoprism name, dip -> dap: his triddap, trapedap, ...)
    if kind == "prismantiprismoid" and tuple(mn) in SHORT_PAP:
        return SHORT_PAP[tuple(mn)]
    st = stem(m, n, ordered=(kind == "prismantiprismoid"))
    end = END[kind]
    if end in ("dip", "dap") and st[-1] in "ia" and (m == n or st[-1] == "i"):
        end = "d" + end                           # (doubled after i, a: triddip, hiddip, twaddip, thiddip)
    return st + end


# names the list gives directly (for these polygon pairs)
LISTED = {("duoprism", 3, 3), ("duoprism", 4, 4), ("duoprism", 6, 6), ("duoprism", 8, 8), ("duoprism", 12, 12),
          ("duoantiprism", 2, 4), ("duoantiprism", 3, 3), ("duoantiprism", 4, 4), ("duoantiprism", 6, 6),
          ("prismantiprismoid", 6, 12), ("truncatoprismantiprismoid", 3, 3),
          ("snub prismantiprismoid", 3, 3), ("tetraswirlprism", 3, 3)}


def pair(m, n):
    a, b = sorted((m, n))
    return ADJ[a] if a == b else f"{ADJ[a]}-{ADJ[b]}"


def even(vals):
    d = np.diff(sorted(vals) + [sorted(vals)[0] + 1])
    return bool(np.allclose(d, d[0], atol=1e-6))


def alternate(vals):
    """two gaps in turn (a di-n-gon)."""
    d = np.diff(sorted(vals) + [sorted(vals)[0] + 1])
    return len(d) % 2 == 0 and bool(np.allclose(d[0::2], d[0], atol=1e-6)) and bool(np.allclose(d[1::2], d[1], atol=1e-6))


def orbit(G, seed):
    x = [float(v) for v in seed.split(",")]
    a0, b0 = np.arctan2(x[1], x[0]) / (2 * np.pi), np.arctan2(x[3], x[2]) / (2 * np.pi)
    pts = set()
    for A, t in G:
        a = (A[0][0] * a0 + A[0][1] * b0 + float(t[0])) % 1
        b = (A[1][0] * a0 + A[1][1] * b0 + float(t[1])) % 1
        pts.add((round(a, 7) % 1, round(b, 7) % 1))
    return pts


def rows_of(idx, na, nb):
    """For each b index, the set of a indices."""
    rows = defaultdict(set)
    for i, j in idx:
        rows[j].add(i)
    return [frozenset(rows[j]) for j in range(nb)]


def periodic(row, n, k):
    """row is one residue class mod k (n divisible by k) -> its residue, else None."""
    if n % k or len(row) != n // k:
        return None
    r = {i % k for i in row}
    return r.pop() if len(r) == 1 else None


def classify(pts):
    As, Bs = sorted({p[0] for p in pts}), sorted({p[1] for p in pts})
    ia, ib = {v: i for i, v in enumerate(As)}, {v: i for i, v in enumerate(Bs)}
    idx = {(ia[a], ib[b]) for a, b in pts}
    na, nb, n = len(As), len(Bs), len(idx)
    reg = even(As) and even(Bs)
    if n == na * nb:
        return "duoprism", (na, nb), reg, None
    def grid(T):
        I = {(j, i) for i, j in idx} if T else idx
        a, b = (nb, na) if T else (na, nb)
        return rows_of(I, a, b), a, b

    for T in (False, True):                       # rows along b (T: transposed)
        rows, a, b = grid(T)
        r2 = [periodic(r, a, 2) for r in rows]
        if None in r2:
            continue
        if all(r2[j] != r2[(j + 1) % b] for j in range(b)):
            return "duoantiprism", ((na // 2, nb // 2)), reg, None
        for o in (0, 1):
            if b % 4 == 0 and all(r2[(j + o) % b] == r2[(j + o + 1) % b] for j in range(0, b, 2)) and \
                    all(r2[(j + o) % b] != r2[(j + o + 2) % b] for j in range(0, b, 2)):
                return "prismantiprismoid", (a // 2, 2 * (b // 4)), reg, (b // 4, T)
    for T in (False, True):
        rows, a, b = grid(T)
        r4 = [periodic(r, a, 4) for r in rows]
        if None not in r4 and b % 4 == 0:
            s = [(r4[(j + 1) % b] - r4[j]) % 4 for j in range(b)]
            if len(set(s)) == 1 and s[0] in (1, 3):
                return "tetraswirlprism", (na // 4, nb // 4), reg, None
            if s[:4] in ([2, 3, 2, 1], [3, 2, 1, 2], [2, 1, 2, 3], [1, 2, 3, 2]) and s == s[:4] * (b // 4):
                return "snub prismantiprismoid", (na // 4, nb // 4), reg, None

    def paired(T):
        """each row is two adjacent residues mod 4 (a/4 of each), two kinds of row, the rows in pairs."""
        rows, a, b = grid(T)
        if a % 4 or b % 4:
            return False
        pr = []
        for r in rows:
            res = sorted({i % 4 for i in r})
            ok = len(r) == a // 2 and len(res) == 2 and (res[1] - res[0]) in (1, 3) and \
                all(sum(1 for i in r if i % 4 == x) == a // 4 for x in res)
            if not ok:
                return False
            pr.append(tuple(res))
        return len(set(pr)) == 2 and any(all(pr[(j + o) % b] == pr[(j + o + 1) % b] for j in range(0, b, 2))
                                         for o in (0, 1))
    if paired(False) and paired(True):
        return "truncatoprismantiprismoid", (na // 4, nb // 4), reg, None
    return None, (na, nb), reg, None


# a di-n-gon (2n vertices, two edge lengths in turn: the polygon of a shape that is not regular in its place, as
# Username5243 names them) takes the -gonal adjective: ditrigonal, ditetragonal, dipentagonal, ...
GONAL = {**ADJ, 3: "trigonal", 4: "tetragonal"}
# its stem in the short names (the confirmed list, Dec 2026: taditdip, tadetdip, tadpedip, saditdip, peditdip,
# ditditdip, ditdetdip, ditdepdip, detdepdip): d + the n-gon's letters, dit, det, dep; after a vowel dep turns to dpe
# (tadpedip). Past the pentagon, extended the same way: dig (digon), dex (hexagon), deh/dhe (heptagon), dok, den, ded,
# and for the larger ones d + their first stem.
STEM_DI = {2: "dig", 3: "dit", 4: "det", 5: "dep", 6: "dex", 7: "deh", 8: "dok", 9: "den", 10: "ded"}
STEM_DI.update({k: "d" + v for k, v in STEM_F.items() if k not in STEM_DI})
STEM_DI_V = {**STEM_DI, 5: "dpe", 7: "dhe"}          # (after a vowel)
# a regular polygon written before a di-n-gon: its first stem, with an a after a consonant (ta, sa: taditdip, sadetdip;
# pe for the pentagon: peditdip)
STEM_RD = {**STEM_F, 5: "pe"}


def sides_of(kind, mn, di):
    """The two polygons as (n, di) in the name's order: a duoprism's by vertex count (a di-n-gon has 2n), a
    duoantiprism's by n; the regular one first of two alike."""
    if kind == "duoprism":
        sd = [(m // 2, True) if d else (m, False) for m, d in zip(mn, di)]
        return sorted(sd, key=lambda s: (2 * s[0] if s[1] else s[0], s[1]))
    return sorted(zip(mn, di), key=lambda s: (s[0], s[1]))


def adj_of(side):
    n, d = side
    return "di" + GONAL[n] if d else ADJ[n]


def name_of(kind, mn, reg, extra, di=(False, False)):
    m, n = mn
    if kind in ("duoprism", "duoantiprism") and any(di):
        a, b = sides_of(kind, mn, di)
        return f"{adj_of(a)} {kind}" if a == b else f"{adj_of(a)}-{adj_of(b)} {kind}"
    if kind == "duoprism":
        base = "tesseract" if (m, n) == (4, 4) else f"{pair(m, n)} duoprism"
    elif kind == "prismantiprismoid":         # (ordered: the alternated polygon first)
        base = f"{ADJ[m]} prismantiprismoid" if m == n else f"{ADJ[m]}-{ADJ[n]} prismantiprismoid"
    elif kind == "snub prismantiprismoid":
        base = f"snub {pair(m, n)} prismantiprismoid"
    else:
        base = f"{pair(m, n)} {kind}"
    return base


def short_di(kind, mn, di):
    """The short name of a duoprism or duoantiprism with a di-n-gon (the confirmed list's rule): the two stems in the
    name's order, then dip or dap. A regular polygon first: its stem (STEM_RD), an a after a consonant, the di-n-gon's
    (STEM_DI_V after a vowel): taditdip, peditdip, tadpedip. A di-n-gon first: its stem, then the other's, both written
    out for two alike: ditdetdip, ditditdip; a regular one second takes its second stem (STEM_S): dithedip."""
    a, b = sides_of(kind, mn, di)
    end = END[kind]
    if not a[1]:                                              # (regular first, di-n-gon second)
        f = STEM_RD[a[0]]
        if f[-1] not in "aeiou":
            f += "a"
        return f + STEM_DI_V[b[0]] + end
    f = STEM_DI[a[0]]
    return f + (STEM_DI[b[0]] if b[1] else STEM_S[b[0]]) + end


# The flat polygons (a seed on a circle edge or at a corner): Bowers's names (his polygon page: trig, square, peg, hig,
# heg, oc, en, dec, heng, dog, tad, ted, ped, hed); the larger ones, past his list, extended (oked, icog, itig, iog,
# tridig, trihig, tekog). A polygon with two edge lengths in turn is a di-n-gon: ditrigon, ditetragon, ... (short di +
# the n-gon's: ditrig, disquare, dipeg, ...).
GON_SHORT = {3: "trig", 4: "square", 5: "peg", 6: "hig", 7: "heg", 8: "oc", 9: "en", 10: "dec", 11: "heng", 12: "dog",
             13: "tad", 14: "ted", 15: "ped", 16: "hed", 18: "oked", 20: "icog", 24: "itig", 28: "iog", 32: "tridig",
             36: "trihig", 40: "tekog"}
GON_NAME = {3: "triangle", 4: "square", 5: "pentagon", 6: "hexagon", 7: "heptagon", 8: "octagon", 9: "enneagon",
            10: "decagon", 11: "hendecagon", 12: "dodecagon", 13: "tridecagon", 14: "tetradecagon", 15: "pentadecagon",
            16: "hexadecagon", 18: "octadecagon", 20: "icosagon", 24: "icositetragon", 28: "icosioctagon",
            32: "triacontadigon", 36: "triacontahexagon", 40: "tetracontagon"}


def name_flat(G, t):
    """-> (name, short) of a flat type (a polygon), or None (not a polygon on one circle)."""
    x = [float(v) for v in t["seed"].split(",")]
    r1, r2 = np.hypot(x[0], x[1]), np.hypot(x[2], x[3])
    if min(r1, r2) > 1e-9 or t.get("vertices", 0) < 3:
        return None
    pts = orbit(G, t["seed"])
    vals = {a for a, b in pts} if r2 < 1e-9 else {b for a, b in pts}
    n = len(vals)
    if even(vals):
        return GON_NAME[n], GON_SHORT[n]
    assert alternate(vals), (t["id"], n)
    return "di" + GONAL[n // 2][:-2], "di" + GON_SHORT[n // 2]


def title(nm):
    return " ".join("-".join(w[:1].upper() + w[1:] for w in word.split("-")) if not word.startswith("(") else word
                    for word in nm.split(" "))


def name_types(m, G, counts=None, unnamed=None):
    """Name the map's shapes in place (type "name", "listed", "short"); -> {type id: entry}."""
    names = {}
    for t in m["types"]:
        if t.get("dim") == "flat" and "seed" in t:
            fl = name_flat(G, t)
            if fl:
                t["name"], t["short"] = title(fl[0]), fl[1]
                names[t["id"]] = {"name": fl[0], "short": fl[1]}
            continue
        if "seed" not in t:
            continue
        pts = orbit(G, t["seed"])
        kind, mn, reg, extra = classify(pts)
        if kind is None:
            if unnamed is not None:
                unnamed.append((m["group"], t["id"], mn))
            continue
        di = (False, False)
        if kind in ("duoprism", "duoantiprism") and not reg:
            di = tuple(not even(v) for v in ({p[0] for p in pts}, {p[1] for p in pts}))
            for v, d in zip(({p[0] for p in pts}, {p[1] for p in pts}), di):
                assert not d or alternate(v), (m["group"], t["id"])     # (every such polygon is a di-n-gon)
        nm = name_of(kind, mn, reg, extra, di)
        e = {"name": nm, "short": short_di(kind, mn, di) if any(di) else short_of(kind, mn)}
        if not any(di) and (kind,) + tuple(sorted(mn)) in LISTED:
            e["listed"] = True
        names[t["id"]] = e
        t["name"] = title(nm)                       # (the short name is the id, shown beside it)
        t["short"] = e["short"]
        t["listed"] = bool(e.get("listed"))
        if counts is not None:
            counts[(kind, tuple(sorted(mn)), extra and extra[0])].add(
                "|".join([str(t["vertices"])] + [str(sum(int(x) for x in re.findall(r"(\d+)x", s)))
                                                 for s in t["sig"].split(": ", 1)[1].split(" | ")]))
    return names


IDS = os.path.join(HERE, "shortids.json")   # {arrangement key + "|" + name: id}: one id for one shape on every map


def assign_ids(m, reg=None, extra=None):
    """Replace the shapes' ids by their short names (a second shape of the same name, its edges in other classes,
    gets -2, -3, ...); -> {old id: new id}. reg: the registry (read from shortids.json); new shapes are added."""
    if reg is None:
        reg = json.load(open(IDS)) if os.path.exists(IDS) else {}
    used = {}
    for v in reg.values():
        b = v.rsplit("-", 1)[0] if re.search(r"-\d+$", v) else v
        used[b] = used.get(b, 0) + 1
    ren = {}
    for t in m["types"]:
        if t.get("dim") == "flat" and "short" in t:
            ren[t["id"]] = t["short"]
            continue
        if t.get("dim") == "flat" or "short" not in t:
            continue
        rk = t["key"] + "|" + t["name"]
        if rk not in reg:
            b = t["short"]
            used[b] = used.get(b, 0) + 1
            reg[rk] = b if used[b] == 1 else f"{b}-{used[b]}"
        ren[t["id"]] = reg[rk]
    for t in m["types"]:
        t["id"] = ren.get(t["id"], t["id"])
    for w in m["walls"] + m["lines"] + m["points"] + m["examples"]:
        w["id"] = ren.get(w["id"], w["id"])
    ids = [t["id"] for t in m["types"]]
    assert len(ids) == len(set(ids)), (m["group"], ids)
    return ren


def main():
    fam = json.load(open(os.path.join(HERE, "families.json")))
    G_of = {(f["kind"], f["p"], f["q"], g["key"], tuple(g["params"])): g for f in fam for g in f["groups"]}
    out, counts, unnamed = {}, defaultdict(set), []
    reg = json.load(open(IDS)) if os.path.exists(IDS) else {}
    order = {(f["kind"], f["p"], f["q"], g["key"], tuple(g["params"])): i
             for i, (f, g) in enumerate((f, g) for f in fam for g in f["groups"])}

    def rank(path):
        du = json.load(open(path))["duo"]
        return order.get((du["kind"], du["p"], du["q"], du["key"], tuple(du["params"])), 10 ** 6), path
    for path in sorted(glob.glob(os.path.join(HERE, "maps", "*_map.json")), key=rank):
        m = json.load(open(path))
        du = m["duo"]
        G = F.closure(D.parse(G_of[(du["kind"], du["p"], du["q"], du["key"], tuple(du["params"]))]["gens"]))
        nm = name_types(m, G, counts, unnamed)
        ren = assign_ids(m, reg)
        out[os.path.basename(path)] = {ren.get(k, k): v for k, v in nm.items()}
        json.dump(m, open(path, "w"), ensure_ascii=False, indent=0)
        up = path.replace("_map.json", "_uniform.json")
        if os.path.exists(up) and ren:
            u = json.load(open(up))
            for s in u.get("seeds", []) + u.get("moves", []):
                s["id"] = ren.get(s["id"], s["id"])
            for k in ("none", "skipped"):
                if isinstance(u.get(k), list):
                    u[k] = [ren.get(x, x) if isinstance(x, str) else x for x in u[k]]
            json.dump(u, open(up, "w"), ensure_ascii=False, indent=0)
    bad = {k: v for k, v in counts.items() if len(v) > 1}
    for k, v in bad.items():
        print("counts differ:", k, sorted(v))
    json.dump(out, open(os.path.join(HERE, "names.json"), "w"), indent=1, sort_keys=True)
    json.dump(reg, open(IDS, "w"), indent=0, sort_keys=True)
    shorts = defaultdict(set)
    for f in out.values():
        for v in f.values():
            shorts[v["short"]].add(v["name"])
    clash = {k: v for k, v in shorts.items() if len(v) > 1}
    print(len(shorts), "short names,", len(set(reg.values())), "ids; short names shared by two names:", clash)
    n = sum(len(v) for v in out.values())
    print(f"{n} shapes named, {len(unnamed)} not", unnamed[:10])
    print(len(counts), "names")


if __name__ == "__main__":
    main()
