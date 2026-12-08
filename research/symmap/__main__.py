"""The pipeline from the command line, for any symmetry defined in symmap/symmetries (run from research/):

    python -m symmap list                         the symmetries defined
    python -m symmap <name> check                 the definition's own consistency (the glue table)
    python -m symmap <name> surfaces              the walls' candidate surfaces from the group itself, and the check
                                                  that they cut the domain into one-shape cells (symmap.polytope)
    python -m symmap <name> status                each sheet's exact steps: done or not, curve pairs done
    python -m symmap <name> exact [sheets]        curves, arcs, faces per sheet (resumable; GUIDE 1.2-1.5)
    python -m symmap <name> sphere [sheets]       pieces, readings, walls, regions, gluing, checks (GUIDE 1.6-1.7)
    python -m symmap <name> lines [sheets]        arcs read: the line shapes
    python -m symmap <name> points [sheets]       map points read: the point shapes
    python -m symmap <name> kinds                 each shape's kind on the map, against the atlas's
    python -m symmap <name> view                  the viewer map (GUIDE 2-3)
    python -m symmap <name> page                  the family's domain page, then tools/build_pages.py (GUIDE 5)
    python -m symmap <name> all [sheets]          exact, sphere, lines, points, kinds in turn
"""
from __future__ import annotations

import sys

from . import sphere, steps, view
from .definition import load, names


def kinds_report(S):
    K = sphere.kinds(S)
    atlas = {s["key"]: s for s in (S.shapes() if S.shapes else [])}
    diff = [(a["name"], a["kind"], K[k]) for k, a in atlas.items() if k in K and K[k] != a["kind"]]
    missing = [a["name"] for k, a in atlas.items() if k not in K]
    new = [k for k in K if k not in atlas]
    print(f"{len(K)} shapes on the map; atlas shapes not on it: {missing or 'none'}; on the map, not in the atlas: "
          f"{new or 'none'}")
    for n, a, k in diff:
        print(f"  {n}: the atlas's {a}, the map's {k}")


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    if argv[0] == "list":
        print("\n".join(names()))
        return
    S = load(argv[0])
    cmd = argv[1] if len(argv) > 1 else "status"
    sheets = [int(a) for a in argv[2:]] or None
    if cmd == "check":
        print(S.check() or "the definition is consistent")
    elif cmd == "surfaces":
        from .polytope import find_surfaces
        find_surfaces(S, sheets=sheets)
    elif cmd == "status":
        for i, st in steps.status(S).items():
            print(f"sheet {i} ({S.sheets[i]}): " + ", ".join(f"{k} {'done' if v is True else 'not done' if v is False else v}"
                                                         for k, v in st.items()))
    elif cmd == "exact":
        steps.run(S, sheets)
    elif cmd == "sphere":
        sphere.main(S, sheets)
    elif cmd == "lines":
        sphere.arc_reads(S, sheets)
    elif cmd == "points":
        sphere.point_reads(S, sheets)
    elif cmd == "kinds":
        kinds_report(S)
    elif cmd == "view":
        view.build(S)
    elif cmd == "page":
        view.page(S)
    elif cmd == "all":
        steps.run(S, sheets)
        sphere.main(S, sheets)
        sphere.arc_reads(S, sheets)
        sphere.point_reads(S, sheets)
        kinds_report(S)
    else:
        raise SystemExit(f"unknown command {cmd!r}\n{__doc__}")


if __name__ == "__main__":
    main(sys.argv[1:])
