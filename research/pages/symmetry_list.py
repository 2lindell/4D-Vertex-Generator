"""The community's list of named shapes of every symmetry (symmetry_list.txt, tab separated, one block per symmetry
headed by the symmetry's name and bracket).

Columns: name, full name, symmetry, vertices, vertex figure, edge figure, ..., then at index 15 either the
subsymmetries a fully symmetric shape also has (symmetry names: "Kipennic, 1,2-swapturn, ...") or, for a shape of a
subsymmetry, the name of the same shape under its full symmetry ("Sabric" for sabertetic under oxitic).

    entries()          -> {name (lower case): {"name", "full", "symmetry", "vertices", "same": name or None}}
    same_as(name)      -> {"id", "name", "symmetry"} of the full-symmetry version, or None
"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "symmetry_list.txt")


def _rows():
    for line in open(PATH, encoding="utf-8"):
        yield [c.strip() for c in line.rstrip("\n").split("\t")]


def entries():
    rows = list(_rows())
    syms = {r[0].lower() for r in rows if len(r) > 2 and r[0] and not r[1]}
    out, sym = {}, None
    for r in rows:
        if not r or not r[0]:
            continue
        if len(r) < 2 or not r[1]:
            sym = r[0]
            continue
        out[r[0].lower()] = {"name": r[0], "full": r[1], "symmetry": r[2] if len(r) > 2 else sym,
                             "vertices": r[3] if len(r) > 3 else "", "col15": r[15] if len(r) > 15 else ""}
    for e in out.values():
        parts = [p.strip().lower() for p in e.pop("col15").split(",") if p.strip()]
        # (a shape's other name: every entry a shape's name, none a symmetry's)
        #  (a name not in the list is a shape's when it is not a symmetry's: those end in -ic, "4-spyritic")
        e["same"] = (parts[0] if len(parts) == 1 and parts[0] not in syms and
                     (parts[0] in out or not parts[0].endswith("ic")) else None)
    return out


_E = None


def same_as(name):
    global _E
    if _E is None:
        _E = entries()
    e = _E.get(str(name).lower())
    if not e or not e["same"]:
        return None
    f = _E.get(e["same"])
    if f is None:                       # (a shape of a symmetry not in the list yet: ixoic's)
        return {"id": e["same"], "name": "", "symmetry": ""}
    return {"id": f["name"].lower(), "name": f["full"], "symmetry": f["symmetry"]}


if __name__ == "__main__":
    E = entries()
    for k, e in E.items():
        if e["same"]:
            s = same_as(k)
            print(f"{e['symmetry']:12} {e['name']:14} = {s['id']} ({s['symmetry']}, {s['name']})")


def same_badge(name):
    """HTML for a list page's heading, next to the name: "= Sabric  Small Birhombato48 · Contic" (or "")."""
    import html
    s = same_as(name)
    if not s:
        return ""
    E = _E
    disp = E[s["id"]]["name"] if s["id"] in E else s["id"].capitalize()
    rest = " · ".join(x for x in (s["name"], s["symmetry"].capitalize() if s["symmetry"] else "") if x)
    return (f' <span class="same" title="the same polychoron, under its full symmetry">= {html.escape(disp)}'
            + (f' <span class="same-full">{html.escape(rest)}</span>' if rest else "") + "</span>")


def aliases(name):
    """The shape's names under its subsymmetries, from the list: [(name, symmetry)] (deca -> [("Pup", "Pennic")])."""
    global _E
    if _E is None:
        _E = entries()
    n = str(name).lower()
    return [(e["name"], e["symmetry"]) for e in _E.values() if e["same"] == n]


def name_badge(name):
    """A list page's heading mark: "= Sabric" for a subsymmetric shape, or its subsymmetric names for a full one."""
    import html
    b = same_badge(name)
    if b:
        return b
    al = aliases(name)
    if not al:
        return ""
    return (' <span class="same-alt" title="the same polychoron under a subsymmetry has its own name">'
            + ", ".join(f"{html.escape(a)} <span class=\"same-full\">under {html.escape(s.capitalize())}</span>"
                        for a, s in al) + "</span>")
