"""Match the formal names list (pages/4D isogonals.txt) to the domain viewers' shapes.

Each list entry gives a shape's vertex count, its counts of cells / faces / edges, and its edge classes (how many cells
meet at each class of edge, largest first: "8-6-4-4"), with (p)/(l)/(w)/(r) for point, line, wall and region where the
list gives them. A viewer shape is matched to the entry of its symmetry with the same vertices, counts and edge
classes. The list gives a "subsymmetrical" shape's edge classes under its own (larger) symmetry, which can join the
viewer's classes; such an entry is matched by the vertices, counts and the set of edge sizes when that settles it.

    python formal_names.py [symmetry ...]     # writes formal_names.json and formal_names.md

formal_names.json: {symmetry: {shape id: formal name}}; build_page.py shows it in place of the shape's own full name.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LIST = os.path.join(HERE, "4D isogonals.txt")
OUT_JSON = os.path.join(HERE, "formal_names.json")
OUT_MD = os.path.join(HERE, "formal_names.md")
DRIVE = os.path.join(HERE, "formal_names_drive.json")  # (each shape's list code checked against its Drive .off file)
ASSETS = os.path.join(os.path.dirname(ROOT), "assets")
# (the viewer pages and the list's symmetries they hold, in letter order)
VIEWERS = {"f4_domain.html": ["contic", "iocontic", "kicontic", "oxitic", "toxitic"],
           "a4_domain.html": ["decaic", "iodecaic", "kidecaic"],
           "h4_domain.html": ["ixitic", "ixoic"]}
DIMS = {"p": "point", "l": "line", "w": "wall", "r": "region"}
COUNTS = re.compile(r"\((\d+)/(\d+)/(\d+), ([\d-]+)\)")


def parse_list(path=LIST):
    """{symmetry: [entry]}: each entry {verts, dim, name, cells, faces, edges, classes, rest, line}."""
    text = open(path, encoding="utf-8").read()
    out, keys = {}, None
    for line in text.splitlines():
        if not line.strip():
            keys = None
            continue
        m = re.match(r"^(\S.*):$", line)
        if m and not re.match(r"^\d", line):
            keys = [k.strip() for k in m.group(1).split(" = ")]
            for k in keys:
                out.setdefault(k, [])
            continue
        m = re.match(r"^(\d+)(?: \(([plrw])\))?: (.*)$", line)
        if not m or keys is None:
            continue
        verts, dim, body = int(m.group(1)), DIMS.get(m.group(2)), m.group(3)
        c = COUNTS.search(body)
        e = {"verts": verts, "dim": dim, "line": line, "sub": body.startswith("subsymmetrical ")}
        if c:
            e["name"] = body[:c.start()].strip()
            e["cells"], e["faces"], e["edges"] = map(int, c.groups()[:3])
            e["classes"] = sorted(map(int, c.group(4).split("-")), reverse=True)
            e["rest"] = body[c.end():].strip()
        else:  # (no counts given: the name is up to the ratio)
            e["name"] = re.split(r" \(| = ", body)[0].strip()
            e["rest"] = body[len(e["name"]):].strip()
        for k in keys:
            out[k].append(e)
    return out


def viewer_maps():
    """{symmetry: [type]} from the built viewer pages."""
    tag = '<script id="atlas-data" type="application/json">'
    maps = {}
    for page, keys in VIEWERS.items():
        t = open(os.path.join(ASSETS, page), encoding="utf-8").read()
        i = t.find(tag) + len(tag)
        d = json.loads(t[i:t.find("</script>", i)])
        for k in keys:
            if k in d["maps"]:
                maps[k] = d["maps"][k]["types"]
    return maps


def stats(t):
    """(vertices, cells, faces, edges, edge classes largest first) of a viewer type."""
    def total(s):
        return sum(int(x) for x in re.findall(r"(\d+)×", s or ""))
    cls = []
    for n, k in re.findall(r"(\d+)×(\d+)", t.get("edges", "")):
        cls.append(int(k))
    return int(t["vertices"]), total(t.get("cells")), total(t.get("faces")), total(t.get("edges")), \
        sorted(cls, reverse=True)


def match(sym, types, entries):
    """[(type, entry or None, how)] for one symmetry."""
    res = []
    for t in types:
        V, C, F, E, cls = stats(t)
        same = [e for e in entries if e.get("cells") is not None and (e["verts"], e["cells"], e["faces"], e["edges"])
                == (V, C, F, E) and (e["dim"] in (None, t["dim"]))]
        exact = [e for e in same if e["classes"] == cls]
        if len(exact) == 1:
            res.append((t, exact[0], "counts and edge classes"))
            continue
        if len(exact) > 1:
            res.append((t, exact, "several entries"))
            continue
        loose = [e for e in same if set(e["classes"]) == set(cls) and len(e["classes"]) <= len(cls)]
        if len(loose) == 1:
            res.append((t, loose[0], "counts and edge sizes (subsymmetrical)"))
        elif same:
            res.append((t, same, "counts only"))
        else:
            res.append((t, None, "no entry"))
    return res


ABBREV = [("48", " tetracontoctachoron"), ("spic", "small prismatotetracontoctachoron"),
          ("cont", "tetracontoctachoron"), ("10", " decachoron"), ("spid", "small prismatodecachoron"),
          ("deca", "decachoron"), ("dis120", " diacositetracontachoron"), ("240", " diacositetracontachoron"),
          ("bipyramidic", "bipyramidal"), ("pyramidic", "pyramidal")]


def expand(name):
    """A viewer's full name in the list's words ("Truncated Spic" -> "truncated small prismatotetracontoctachoron")."""
    words = []
    for w in name.lower().split():
        for a, b in ABBREV:
            if w == a or (w.endswith(a) and a[0].isdigit()):
                w = w[: len(w) - len(a)] + b if w != a else b
                break
        words.append(w.strip())
    return " ".join(" ".join(words).split())


def closeness(t, e):
    """How alike a viewer shape's own full name is to an entry's name or its aliases (= ...)."""
    import difflib
    mine = expand(t.get("name") or "")
    names = [e["name"]] + [a.strip() for a in re.findall(r"= ([^=(]+)", e.get("rest", ""))]
    return max(difflib.SequenceMatcher(None, mine, n.lower()).ratio() for n in names)


def settle_ties(res):
    """Where several entries fit a shape, the one whose name (or alias) is closest to the shape's own full name, if it
    is clearly the closest and no other shape takes it."""
    out = []
    for t, e, how in res:
        if isinstance(e, list) and not (variant_stem(e) and len({tuple(x.get("classes") or ()) for x in e}) == 1):
            sc = sorted(((closeness(t, x), i) for i, x in enumerate(e)), reverse=True)
            if sc[0][0] > 0.75 and (len(sc) == 1 or sc[0][0] - sc[1][0] > 0.08):
                out.append((t, e[sc[0][1]], how + ", nearest to its own name"))
                continue
        out.append((t, e, how))
    return out


def variant_stem(entries):
    """"medial biomnisnub tetracontoctachoron variant 1 or 2" when the entries differ only in their variant number."""
    stems = {re.sub(r" variant \d+$", "", e["name"]) for e in entries}
    nums = [m.group(1) for e in entries for m in [re.search(r" variant (\d+)$", e["name"])] if m]
    if len(stems) == 1 and len(nums) == len(entries):
        return f"{stems.pop()} variant {' or '.join(sorted(nums, key=int))}"
    return None


def main(argv):
    lst = parse_list()
    maps = viewer_maps()
    syms = argv or [k for ks in VIEWERS.values() for k in ks]
    syms = sorted(s for s in syms if s in maps)
    try:
        names = json.load(open(OUT_JSON))
    except FileNotFoundError:
        names = {}
    md = ["# Formal names matched to the viewers", "",
          "From pages/4D isogonals.txt, by pages/formal_names.py: each viewer shape and the list entry with the same "
          "vertices, cells / faces / edges and edge classes.", ""]
    drive = json.load(open(DRIVE)) if os.path.exists(DRIVE) else {}
    for s in syms:
        dv = drive.get(s, {})
        res = settle_ties(match(s, maps[s], lst.get(s, [])))
        got = {}
        md += [f"## {s}", "", "| shape | dim | vertices | formal name | how |", "|---|---|---|---|---|"]
        used = defaultdict(list)
        for t, e, how in res:
            if isinstance(e, dict):
                got[t["id"]] = e["name"]
                used[e["line"]].append(t["id"])
                md.append(f"| {t['id']} | {t['dim']} | {t['vertices']} | {e['name']} | {how} |")
            elif isinstance(e, list) and dv.get(t["id"], {}).get("entry") in [x["name"] for x in e]:
                x = [x for x in e if x["name"] == dv[t["id"]]["entry"]][0]
                got[t["id"]] = x["name"]
                used[x["line"]].append(t["id"])
                md.append(f"| {t['id']} | {t['dim']} | {t['vertices']} | {x['name']} | {how}; the variant settled by "
                          f"the Drive file {dv[t['id']]['code']}.off (same {'face lattice' if dv[t['id']]['by'] == 'lattice' else 'vertex set'}) |")
            elif isinstance(e, list) and variant_stem(e) and len({tuple(x.get("classes") or ()) for x in e}) == 1:
                got[t["id"]] = variant_stem(e)
                md.append(f"| {t['id']} | {t['dim']} | {t['vertices']} | {got[t['id']]} | {how}: the variants are "
                          f"alike in every count, so which is which is not settled |")
                for x in e:
                    used[x["line"]].append(t["id"] + "*")
            elif isinstance(e, list):
                md.append(f"| {t['id']} | {t['dim']} | {t['vertices']} | ? {' / '.join(x['name'] for x in e)} | "
                          f"{how} |")
            else:
                V, C, F, E, cls = stats(t)
                md.append(f"| {t['id']} | {t['dim']} | {t['vertices']} | — ({C}/{F}/{E}, {'-'.join(map(str, cls))}) "
                          f"| {how} |")
        dup = {k: v for k, v in used.items() if len([i for i in v if not i.endswith("*")]) > 1}
        unused = [e["line"] for e in lst.get(s, []) if e["line"] not in used]
        if dup:
            md += ["", "Entries matched by more than one shape (left unnamed):", ""] + \
                  [f"- {', '.join(v)}: `{k}`" for k, v in dup.items()]
            for v in dup.values():
                for i in v:
                    got.pop(i.rstrip("*"), None)
        if unused:
            md += ["", "List entries no viewer shape matched:", ""] + [f"- `{x}`" for x in unused]
        md.append("")
        names[s] = got
        print(s, len(maps[s]), "shapes,", len(got), "named,", len(unused), "entries unmatched")
    json.dump(names, open(OUT_JSON, "w"), indent=1, ensure_ascii=False, sort_keys=True)
    open(OUT_MD, "w").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
