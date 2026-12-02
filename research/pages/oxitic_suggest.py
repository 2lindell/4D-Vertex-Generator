"""Suggested names for the oxitic shapes the accepted list does not name (oxitic_suggested.json, and a report
oxitic_suggested.md), built the way the list builds its own names, as ixoic_suggest.py does for the ixoics.

The list names an oxitic shape from its cells: the 48-cell orbit gives the stem (snits: Omnisnub Bitetrahedral, as
Sosbitic; ratets: Birhombitetratetrahedral, as Sabertetic; tuts: Bitruncatotetrahedral, as Sabtutic), the other cells
give the modifiers, and Small / Medial / Great / Grand tell apart shapes whose cells read the same. Each rule below is
read off the list entries named in it. Every shape is first put in the page's words (describe.py, CONTIC_SUB = ox or
oxb, cached in oxitic_described.json). Within one stem and set of modifiers the shapes are taken in the atlas's order
(regions, walls, lines, points, as toxitic_atlas/toxitic_shapes.json lists them). As in the kidecaic names
(decaic_atlas/kidecaic_names.md), a series of shapes with one stem and modifiers is lettered Alpha, Beta, Gamma, ...
(short names A-, Be-, Ga-, De-, E-, Ze-, He-, The-, I-, ...), and two or three shapes are Small (Medial) and Great, the
listed ones keeping their names (Greek letters only for more than three, the listed names then lettered with the
rest). A letter whose short name the list already has (Gamma Disphenoidal would be Grand's Gadwosbitac) is skipped.
Square pyramids give Pyramidic and triangular bipyramids Bipyramidic (py and by), in the F4 list's own words (the
kicontic Apybosc, Alpha Pyramidic Biomnisnub 48, and Abybosc), and as there they stand in place of Disphenoidal. A
series takes its words from a listed shape in it where there is one (Awosbitac is Antiwedged though it has square
pyramids; Gosbitic is in the plain series), so new shapes join the list's series; Grand, the list's fourth size word
(Gadwosbitac), follows Great. A listed name lettered anew in a Greek series, or a name suggested earlier, is kept in
the record (listed as ..., suggested earlier as ...) and shown on the page beside the new one. Lower-symmetry copies
of contic shapes are named as the list names its own (sabric, Small Birhombato48 -> sabertetic, Small
Birhombitetratetrahedral 48). The three walls with tricapped triangular prisms (14-faced cells of nine vertices) are Tricapped Transitional, a
word the project approved (2026-12-02), as the list's Cubic, Prismatic and Triangular Transitional.

    python oxitic_suggest.py          (python oxitic_suggest.py describe: first describe every oxitic shape)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOX = os.path.join(ROOT, "toxitic_atlas")
sys.path.insert(0, os.path.join(ROOT, "contic_atlas"))
from given_names import OXITIC as LISTED_KEYS  # noqa: E402
sys.path.insert(0, HERE)
import contic_names as N  # noqa: E402

PATH = os.path.join(HERE, "oxitic_described.json")

# (the page's cell words -> the list's)
RAW = {"6-faced cells (6 vertices: 4 3-gons + 2 4-gons)": "antiwedges",
       "11-faced cells (9 vertices: 8 3-gons + 3 4-gons)": "tricapped trips",
       "14-faced cells (9 vertices: 14 3-gons)": "tricapped prisms"}

# (48 cell -> stem, its abbreviations without and with a modifier: Sosbitic / Sidwosbitac, Sabertetic, Sabtutic)
STEM = {"snits": ("Omnisnub Bitetrahedral", "osbitic", "osbitac"),
        "ratets": ("Birhombitetratetrahedral", "bertetic", "bertetic"),
        "tuts": ("Bitruncatotetrahedral", "tutic", "bitutic")}

# (modifier -> abbreviation, the list entries it is read from)
MOD = {"Antiwedged": ("aw", "Awosbitac (288 antiwedges)"),
       "Gyrowedged": ("gyw", "Gywosbitic (288 gyrowedges)"),
       "Triangular Transitional": ("tat", "Stitosbetic, Mitatosbitac (192 tricapped trips: 9 vertices, 8 triangles, 3 "
                                          "squares)"),
       "Tricapped Transitional": ("trict", "a word not on the list, approved by the project (2026-12-02): as the "
                                          "list's Cubic and Prismatic Transitional (the kicontic Catbosc, Petbosc) "
                                          "and Triangular Transitional name a series by its special cell, here 192 "
                                          "tricapped triangular prisms (9 vertices, 14 triangles)"),
       "Octahedral Transitional": ("ot", "Otosbitac (an orbit of 288 gyro-traps beside the 192)"),
       "Disphenoidal": ("dw", "Sidwosbitac, Medwosbitac, Gidwosbitac, Gadwosbitac (one orbit of 192 gyro-traps, the "
                              "other become tets)")}
EXTRA = {"square pyramids": ("Pyramidic", "py"), "triangular bipyramids": ("Bipyramidic", "by")}
UNNAMED_CELLS = ()

GREEK = [("Alpha", "a"), ("Beta", "be"), ("Gamma", "ga"), ("Delta", "de"), ("Epsilon", "e"), ("Zeta", "ze"),
         ("Eta", "he"), ("Theta", "the"), ("Iota", "i"), ("Kappa", "ka"), ("Lambda", "la"), ("Mu", "mu"), ("Nu", "nu"),
         ("Xi", "xi"), ("Omicron", "o"), ("Pi", "pi"), ("Rho", "rho"), ("Sigma", "sig"), ("Tau", "ta"),
         ("Upsilon", "u"), ("Phi", "phi"), ("Chi", "chi"), ("Psi", "psi"), ("Omega", "ome")]
SIZES = ("Small", "Medial", "Great", "Grand")
SIZE_P = {"Small": "s", "Medial": "me", "Great": "g", "Grand": "ga"}


def describe():
    """Every oxitic shape of the atlas files, described in the page's words (oxitic_described.json)."""
    rows = []
    for f in ("ox", "oxb"):
        for r in json.load(open(os.path.join(TOX, f"opt_central_{f}.json")))["shapes"]:
            rows.append((r["name"], r["kind"], r["seed"], f, r["key"]))
    by = {}
    for i, (n, k, s, f, key) in enumerate(rows):
        by.setdefault(f, []).append([str(i), s, 1e-7 if k == "wall" else 1e-9])
    D = {}
    for f, it in by.items():
        r = subprocess.run([sys.executable, os.path.join(HERE, "describe.py"), json.dumps(it)], capture_output=True,
                           text=True, env={**os.environ, "CONTIC_SUB": f}, check=True)
        D.update(json.loads(r.stdout))
    out = {}
    for i, (n, k, s, f, key) in enumerate(rows):
        out.setdefault(key, {**D[str(i)], "kind": k, "sheet": f, "seed": s, "atlas_name": n})
    json.dump(out, open(PATH, "w"), indent=1)


def words(d):
    """describe.py's cells -> Counter of (list word) -> number of orbits, and the 48 cell."""
    W, base = Counter(), None
    for kind, sizes in d["cells"].items():
        for n in sizes:
            w = RAW.get(kind, kind)
            if kind == "gyro-traps" and n == 288:
                w = "gyro-traps of 288"
            if n == 48:
                base = w
            W[w] += 1
    return W, base


def modifiers(W):
    if W["antiwedges"]:
        return "Antiwedged"
    if W["gyrowedges"]:
        return "Gyrowedged"
    if W["tricapped prisms"]:
        return "Tricapped Transitional"
    if W["tricapped trips"]:
        return "Triangular Transitional"
    if W["gyro-traps of 288"]:
        return "Octahedral Transitional"
    if W["gyro-traps"] == 1 and not any(W[x] for x in EXTRA):     # (Pyramidic, Bipyramidic in its place)
        return "Disphenoidal"
    return ""


def abbr(word, prefix, mod, base, extra=""):
    """Short name, in the list's spellings: the series prefix, py / by, the modifier, the stem (Sosbitic, Sidwosbitac,
    Medwosbitac, Gidwosbitac, Gadwosbitac, Awosbitac, Gywosbitic, Mitatosbitac, Otosbitac; the kicontic Sawbosc,
    Gawbosc, Sigawbosc, Apybosc)."""
    m = MOD[mod][0] if mod else ""
    if prefix and mod == "Antiwedged":
        m = "w"                                 # (Sawbosc, Gawbosc)
    m = (EXTRA[extra][1] if extra else "") + m
    stem = STEM[base][2] if m else STEM[base][1]
    if word in SIZES[:3] and mod in ("Tricapped Transitional", "Triangular Transitional"):
        prefix = {"Small": "si", "Medial": "mi", "Great": "gi"}[word]   # (Mitatosbitac, Gitatosbitac)
    elif word in ("Small", "Great") and m and m[0] in "dg":
        prefix += "i"                           # (Sidwosbitac, Gidwosbitac; Sigawbosc)
    elif word in ("Small", "Great") and m and (m[0] not in "aeiou"):
        prefix += "a"                           # (Sawbosc, Gawbosc; Sabtutic)
    return (prefix + m + stem).capitalize()


def listed():
    """The list's names and full names (the oxitic entries of contic_names.py)."""
    return [(n, f) for n, (f, _) in N.OXITIC.items()]


def norm(full):
    """A list full name without its size word and vertex count, lower case: the series it belongs to."""
    f = full.strip().lower().replace(" 48", "")
    for s in ("small ", "medial ", "great ", "grand "):
        if f.startswith(s):
            return f[len(s):]
    return f


# (names suggested earlier, before this script: key -> (short, full))
EARLIER = {"ad5cf8734ce2": ("Depyosbitac", "Delta Pyramidic Omnisnub Bitetrahedral 48")}

# (lower-symmetry copies of contic shapes, named as the list names its own: Birhombato48 -> Birhombitetratetrahedral
#  48 (sabric -> sabertetic, mabric -> mabertetic, gabric -> gabertetic), so Tetracontoctachoron -> Tetratetrahedral 48)
HAND = {"b771df7d9ae6": ("Tagywosbitac", "Transitional Gyrowedged Omnisnub Bitetrahedral Tetracontoctachoron",
                         "Its full name is the community's (Transitional Gyrowedged Omnisnub Bitetrahedral "
                         "Tetracontoctachoron); the short name is suggested as the list shortens its own: ta- for "
                         "Transitional as in Tabiparc and Tabcatic, gyw as in Gywosbitic, -osbitac as in Awosbitac."),
        "c41b4cd39c7a": ("Snotetic", "Snub Tetratetrahedral 48",
                         "Suggested for the oxitic copy of snoc (Snub Tetracontoctachoron), as the list names its other "
                         "oxitic copies of contic shapes: sabric (Small Birhombato48) is sabertetic (Small "
                         "Birhombitetratetrahedral 48), mabric mabertetic and gabric gabertetic; so snoc's copy is "
                         "Snub Tetratetrahedral 48, short Snotetic (sno- as in snoc, -tetic as in sabertetic). It "
                         "was snoc_oxitic (Snub Tetracontoctachoron, oxitic version).")}


def main():
    D = json.load(open(PATH))
    L = listed()
    full_of = dict(L)
    taken_short = {n.lower() for n, _ in L} | {v[0].lower() for v in EARLIER.values()}
    Sh = json.load(open(os.path.join(TOX, "toxitic_shapes.json")))["oxitic"]
    RANK = {"region": 0, "wall": 1, "line": 2, "point": 3}
    ORD = {s_["key"]: (RANK[s_["kind"]], i) for i, s_ in enumerate(Sh)}
    # (listed shapes, by key: their name and full name; the _or_ ones (one list name fits three shapes) by both names)
    lst = {}
    for k, nm in LISTED_KEYS.items():
        if nm in full_of:
            lst[k] = (nm, full_of[nm])
        elif "_or_" in nm:
            a, b = nm.rsplit("_", 1)[0].split("_or_")
            lst[k] = (f"{a} or {b} ({nm[-1]})", f"{full_of.get(a, a)} or {full_of.get(b, b)}")
    groups, skipped = {}, []
    for k, d in D.items():
        if k in HAND:
            continue
        if k in LISTED_KEYS and k not in lst:
            continue                            # (points and lines of the base F4 family)
        W, base = words(d)
        if base not in STEM or any(W[c] for c in UNNAMED_CELLS):
            if k not in lst:
                skipped.append((k, d))
            continue
        if d["vertices"] != 576:
            continue                            # (the base F4 family's shapes on oxitic's lines: bitac, sebtic)
        ex = next((x for x in EXTRA if W[x]), "")
        if ex == "square pyramids" and W["trips"]:
            ex = "square pyramids and trips"    # (gosbitic's: its own series, the list's plain words)
        groups.setdefault((modifiers(W), base, ex), []).append((k, d, W))
    # (a series' words: its listed shape's full name without the size word, else built from its cells; groups with
    #  the same words are one series)
    series = {}
    for (mod, base, ex), G in groups.items():
        own = [lst[k][1] for k, _, _ in G if k in lst and " or " not in lst[k][1]]
        name = norm(own[0]).title() if own else \
            " ".join(x for x in (EXTRA.get(ex, ("",))[0], mod, STEM[base][0]) if x)
        if own:
            mod2 = next((m for m in MOD if m.lower() in name.lower()), "")
            ex2 = next((x for x in EXTRA if EXTRA[x][0].lower() in name.lower().split()), "")
        else:
            mod2, ex2 = mod, ("square pyramids" if ex.startswith("square pyramids") else ex)
        series.setdefault(name, {"mod": mod2, "base": base, "ex": ex2, "G": []})["G"].extend(G)
    out, rep = {}, []

    def record(k, d, short, full, why, W, listed_as=None, earlier=None):
        out[k] = {"short": short, "full": full, "why": why, "vertices": d["vertices"], "kind": d["kind"],
                  "atlas_name": d["atlas_name"]}
        if listed_as:
            out[k]["listed"], out[k]["listed_full"] = listed_as
        if earlier:
            out[k]["earlier"], out[k]["earlier_full"] = earlier
        cells = ", ".join(f"{w} x{n}" if n > 1 else w for w, n in sorted(W.items()) if n)
        note = f" ({listed_as[0]})" if listed_as else f" (earlier {earlier[0]})" if earlier else ""
        rep.append(f"| {short}{note} | {full} | {d['atlas_name']} | {k} | {d['kind']} | {d['vertices']} | {cells} |")
    for k, (short, full, why) in HAND.items():
        if k in D:
            record(k, D[k], short, full, why, words(D[k])[0],
                   listed_as=("snoc_oxitic", full_of["snoc_oxitic"]) if k == "c41b4cd39c7a" else None)
            taken_short.add(short.lower())
    for name, S in sorted(series.items()):
        mod, base, ex, G = S["mod"], S["base"], S["ex"], S["G"]
        G.sort(key=lambda x: ORD.get(x[0], (9, 0)))
        nl = sum(x[0] in lst for x in G)
        greek = len(G) > 3                      # (Greek letters only for more than three, as the decaic and hyic names)
        also = [f.split()[0] for _, f in L if norm(f) == name.lower() and f.split()[0] in SIZES]
        pos = [""] if len(G) == 1 else [SIZES[0], SIZES[2]] if len(G) == 2 else list(SIZES)[:len(G)]
        used = set(also) | {lst[x[0]][1].split()[0] for x in G if x[0] in lst}
        cand = iter([(g, p) for g, p in GREEK])
        for i, (k, d, W) in enumerate(G):
            if not greek and k in lst and " or " not in lst[k][1]:
                continue                        # (a listed shape in a short series keeps its name)
            if greek and k in EARLIER:          # (a name suggested earlier keeps its letter)
                short, word = EARLIER[k][0], EARLIER[k][1].split()[0]
            elif greek:
                for word, prefix in cand:
                    short = abbr(word, prefix, mod, base, ex)
                    if short.lower() not in taken_short:
                        break
            else:
                word = pos[i] if i < len(pos) else ""
                if word in used or (not word and nl):
                    word = next((v for v in SIZES if v not in used), "")
                used.add(word)
                short = abbr(word, SIZE_P.get(word, ""), mod, base, ex)
                if short.lower() in taken_short:
                    short += "'"
            full = " ".join(x for x in (word, name) if x) + " 48"
            taken_short.add(short.lower())
            series_txt = (f"{len(G)} shapes read this way" + (f" ({nl} of them on the list)" if nl else "") +
                          (", lettered Alpha, Beta, ... in the atlas's order (regions, walls, lines, points), the "
                           "list's own names included, as the kidecaic Sabosid and Mebosid became Abosid and Bebosid "
                           "(and the kicontic Sabosc Abosc) when their series grew" if greek else
                           ", Small, Medial, Great and Grand in the atlas's order, the list's own names kept"))
            cells = ", ".join(f"{w} x{n}" if n > 1 else w for w, n in sorted(W.items()) if n)
            if k in lst:
                why = f"Listed as {lst[k][0]} ({lst[k][1]}); {series_txt}."
            else:
                why = (f"Suggested from the list's own names: {STEM[base][0].lower()} for its 48 {base}"
                       + (f", {mod.lower()} as in {MOD[mod][1]}" if mod else "")
                       + (f", {EXTRA[ex][0].lower()} for its {ex} (py, by: as the kicontic Apybosc and Abybosc)"
                          if ex else "")
                       + (f"; {series_txt}" if len(G) > 1 else "") + f". Cells: {cells}.")
            ear = EARLIER.get(k)
            if ear and ear[0] == short:
                ear = None
            if ear:
                why += f" Suggested earlier as {ear[0]} ({ear[1]})."
            record(k, d, short, full, why, W, listed_as=lst.get(k), earlier=ear)
    json.dump({"_about": __doc__.strip().split("\n\n")[0], "suggested": out,
               "not_named": [{"key": k, "atlas_name": d["atlas_name"], "kind": d["kind"]} for k, d in skipped]},
              open(os.path.join(HERE, "oxitic_suggested.json"), "w"), indent=1)
    md = ["# Suggested names for unnamed oxitic shapes", "", __doc__.strip().split("\n\n")[1], "",
          "| suggested | full name | atlas name | atlas key | kind | vertices | cells (list words, orbits) |",
          "|---|---|---|---|---|---|---|"] + rep
    if skipped:
        md += ["", "Left unnamed (a cell no list entry has): " +
               "; ".join(f"{d['atlas_name']} ({d['kind']}, {k})" for k, d in skipped) + "."]
    open(os.path.join(HERE, "oxitic_suggested.md"), "w").write("\n".join(md) + "\n")
    print(f"{len(out)} suggested, {len(skipped)} left unnamed")
    print("\n".join(rep))


if __name__ == "__main__":
    if sys.argv[1:] == ["describe"]:
        describe()
    main()
