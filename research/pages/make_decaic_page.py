"""The 'Pennic and Decaic Isogonals' page with every shape the atlas found (decaic.html).

The named shapes keep the original page's text (decaic_source.txt, the image captions left out). The new kidecaic and
iodecaic shapes (new_shapes/new_shapes.json) are written in the same words from their polychora (describe.py: cells
by orbit and kind, vertices and dualcell, edges by valence, faces by shape), with the regions or walls next to them
on the map (snub_map / wall shapes / closure) and their seed and .off file.

    python make_decaic_page.py
"""
from __future__ import annotations

import html
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from symmetry_list import name_badge, same_as, entries as sl_entries  # noqa: E402  (a shape's name under its full symmetry, by its heading)
import json
import os
import re
import subprocess
import numpy as np
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from decaic_given_names import GIVEN, RENAMED  # noqa: E402
ROOT = os.path.dirname(HERE)
DEC = os.path.join(ROOT, "decaic_atlas")
WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
        11: "eleven", 12: "twelve"}
ORDER_CELLS = ["gircoes", "sircoes", "snics", "tics", "gratets / toes", "snits", "gratets", "ratets", "tuts", "gyrotuts", "cubes", "ditrips / hips", "tricus", "squaps / squigyps", "octs", "traps", "gyro-traps", "gyrowedges", "trips", "wedges",
               "square pyramids", "triangular bipyramids", "regular tets", "tetragonal disphenoids", "disphenoids", "irregular tets"]


def describe(sub, items, env="DECAIC_SUB"):
    r = subprocess.run([sys.executable, os.path.join(HERE, "describe.py"), json.dumps(items)], capture_output=True,
                       text=True, env={**os.environ, env: sub}, check=True)
    return json.loads(r.stdout)


def plus(c):
    return "+".join(str(x) for x in sorted(c))


def listing(parts):
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + (", and " if len(parts) > 2 else " and ") + parts[-1]


def cells_text(d):
    keys = sorted(d, key=lambda k: (ORDER_CELLS.index(k) if k in ORDER_CELLS else 5.5, k))
    return listing([f"{plus(d[k])} {k}" for k in keys])


def edges_text(d):
    return listing([f"{plus(v)} {k}" for k, v in d.items()]) + " edges"


def faces_text(d):
    out = []
    for k in sorted(d, key=lambda k: (k != "equits", k)):
        v = d[k]
        if len(v) >= 3 and len(set(v)) == 1:
            out.append(f"{WORD.get(len(v), len(v))} types of {v[0]} {k}")
        else:
            out.append(f"{plus(v)} {k}")
    return listing(out)


def own_named(md, section):
    """name -> seed for the named own shapes in decaic_snub_shapes.md's section."""
    text = open(md).read()
    part = text[text.index(section):]
    part = part[:part.index("\n## ", 5)] if "\n## " in part[5:] else part
    out = {}
    for line in part.splitlines():
        m = re.match(r"\| ([a-z]+) \| (region|wall) \|.*\| \[([^\]]+)\] \|$", line)
        if m:
            out[m.group(1)] = [float(x) for x in m.group(3).split(",")]
    return out


# (each symmetry: its section, the decaic atlas's subgroup for describe.py, its order)
SECTIONS = [("pennic", "Pennics", "pen", 120), ("kipennic", "Kipennics", "kipen", 60), ("decaic", "Decaics", "full", 240),
            ("kidecaic", "Kidecaics", "ki", 120), ("iodecaic", "Iodecaics", "io", 120)]
DIMS = {0: "point", 1: "line", 2: "wall", 3: "region"}
# (a shape the A4 domain maps carry under another name: the list's name -> the map's id)
MAP_ID = {"bamid": "apid"}


def map_seed(group, name):
    """(beta, the map's kind) of the list's shape on the A4 domain map of its symmetry, or None. The map's seed s gives
    beta = R s (R the A4 simple roots), every map seed read to its shape when the map was built."""
    sys.path.insert(0, os.path.join(ROOT, "a4_atlas"))
    import a4_map as A
    R = np.linalg.inv(A.RI)
    m = json.load(open(os.path.join(ROOT, "a4_atlas", f"a4_map_{group}.json")))
    T = {t["id"]: t for t in m["types"]}
    sa = same_as(name)
    for i in (name, MAP_ID.get(name), sa and sa["id"], sa and MAP_ID.get(sa["id"])):
        if i and i in T and T[i].get("seed"):
            s = np.array([float(x) for x in T[i]["seed"].split(",")])
            b = R @ s
            b = np.where(np.abs(b) < 1e-11, 0.0, b)
            return list(b / b.sum()), T[i]["dim"]
    return None


def symmetry_page(sections, seed_of, env, title, intro_all, note, footer, html_name, asset_name, family, tol_of,
                  reflections=()):
    """A list page in the contic page's format: one section per symmetry (sections: (group, title, sub, order)), the
    list's entries for it (symmetry_list.txt), each written from its polychoron at seed_of(group, name) -> (beta, kind)
    (describe.py, env = the atlas's subgroup variable), its vertex count checked against the list."""
    E = sl_entries()
    head = {}
    for line in open(os.path.join(HERE, "symmetry_list.txt"), encoding="utf-8"):
        c = [x.strip() for x in line.split("\t")]
        if len(c) > 2 and c[0] and not c[1]:
            head[c[0].lower()] = c[2]
    nav, parts, total = [], [], 0
    for group, title_, sub, order in sections:
        names = [k for k, e in E.items() if e["symmetry"].lower() == group]
        rows, items = [], []
        for k in names:
            ms = seed_of(group, k)
            if ms is None:
                raise SystemExit(f"{group}: no seed for {k} on its domain map")
            dof = int(next(c for c in [line_of(k)[7]] if c) or 0)
            kind = DIMS[dof]
            rows.append((k, ms[0], kind, dof))
            items.append([k, ms[0], tol_of(sub, kind)])
        D = describe(sub, items, env)
        sid = title_.lower()
        nav.append(f'<a href="#{sid}">{html.escape(title_)} <span class="n">{len(rows)}</span></a>')
        intro = (f"{group.capitalize()} symmetry {head.get(group, '')} (order {order}): the polychora isogonal under it, "
                 "by the list's names for this symmetry.")
        P = [f'<section id="{sid}"><h2>{html.escape(title_)}</h2><p class="lede">{html.escape(intro)}</p>']
        for k, beta, kind, dof in sorted(rows, key=lambda r: (r[3], D[r[0]]["vertices"])):
            d, e = D[k], E[k]
            # (the check: the polychoron at the seed has the list's vertex count)
            if e["vertices"] and int(e["vertices"]) != d["vertices"]:
                raise SystemExit(f"{group}: {e['name']} has {d['vertices']} vertices at its seed, the list says {e['vertices']}")
            t = (f"It has {cells_text(d['cells'])}. It has {d['vertices']} vertices with "
                 f"{'an' if str(d['dualcell_faces']).startswith('8') or d['dualcell_faces'] in (11, 18) else 'a'} "
                 f"{d['dualcell_faces']} faced dualcell. It has {edges_text(d['edges'])}. Its faces are "
                 f"{faces_text(d['faces'])}. It is isogonal under {group} symmetry with "
                 + ("no variations" if dof == 0 else f"{WORD[dof]} degree{'s' if dof > 1 else ''} of variation")
                 + (" and is a transitional case" if kind == "wall" and dof == 2 and sub not in reflections
                    else "") + ".")
            b = ", ".join(f"{v:.6f}" for v in beta)
            P.append(f'<article class="shape"><h3>{html.escape(e["name"])}{name_badge(e["name"])}</h3>'
                     f'<p>({html.escape(e["full"])}). {html.escape(t)}</p>'
                     f'<p class="data">β = ({b}) · {d["n_cells"]} cells · {kind}</p></article>')
            total += 1
        P.append("</section>")
        parts.append("\n".join(P))
    tpl = open(os.path.join(HERE, "page_template.html")).read()
    intro = intro_all.format(total=total)
    page = (tpl.replace("{{TITLE}}", title).replace("{{INTRO}}", html.escape(intro))
            .replace("{{NOTE}}", html.escape(note)).replace("{{NAV}}", "\n".join(nav)).replace("{{SECTIONS}}", "\n".join(parts))
            .replace("{{FOOTER}}", footer))
    open(os.path.join(HERE, html_name), "w").write(page)
    i = page.index('<div class="wrap">')
    standalone = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                  '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
                  + page[:i].replace('<meta name="claude:viewport-fit-sides" content="cover">\n', "")
                  + "<style>body { margin: 0; }</style>\n</head>\n<body>\n" + page[i:] + "</body>\n</html>\n")
    open(os.path.join(os.path.dirname(ROOT), "assets", asset_name), "w").write(standalone)
    print(f"{html_name}: {total} shapes")


def main():
    symmetry_page(
        SECTIONS, map_seed, "DECAIC_SUB", "Pennic and Decaic Isogonals",
        "There are {total} isogonal polychora with one or more of the pennic family symmetries (A4 = [3,3,3] and the "
        "groups around it) listed below, by the symmetry under which each is isogonal, with the list's name for it under "
        "that symmetry (and its name under its full symmetry beside it).",
        "Every entry is written from the polychoron itself at the seed given (β = distances to the four A4 mirrors, a "
        "seed of the A4 domain map): cells by orbit, vertices with the dualcell's face count, edges by how many faces "
        "meet there, faces by shape. Each polychoron's vertex count is checked against the list. Names and full names "
        "are from the accepted list.",
        "Made by research/pages/make_decaic_page.py from the accepted list (research/pages/symmetry_list.txt) and the "
        "A4 domain maps' seeds (research/a4_atlas).",
        "decaic.html", "decaic_isogonals.html", "pennic",
        lambda sub, kind: 1e-7 if (sub in ("ki", "io", "kipen") and kind == "wall") else 1e-9, reflections=("pen",))


def line_of(name):
    """The list's row for a shape (tab separated cells)."""
    for line in open(os.path.join(HERE, "symmetry_list.txt"), encoding="utf-8"):
        c = [x.strip() for x in line.split("\t")]
        if c and c[0].lower() == name:
            return c + [""] * 20
    return [""] * 20


if __name__ == "__main__":
    main()
