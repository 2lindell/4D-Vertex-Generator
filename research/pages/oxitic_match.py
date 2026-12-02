"""Match the community's oxitic list (oxitic_list.txt) to the atlas's oxitic shapes (oxitic_names.json, and a report
oxitic_match.md), as ixoic_match.py does: on vertices and the edge profile (for one vertex, how many cells meet at each
of its edges: "5568,4^6,3^4"), the listed cell orbits (sizes) deciding where several fit; what still ties is reported.

    python oxitic_match.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
TOX = os.path.join(os.path.dirname(HERE), "toxitic_atlas")
sys.path.insert(0, HERE)
from ixoic_match import parse_profile as _parse  # noqa: E402


def parse_profile(text):
    """As ixoic_match's, a comma group also mixing "a^b" with plain digits ("6^6 12" is six 6s and a 12)."""
    out = Counter()
    for g in text.split(","):
        for tok in g.split():
            m = re.fullmatch(r"(\d+)\^(\d+)", tok)
            if m:
                out[int(m.group(1))] += int(m.group(2))
                continue
            c = _parse(tok)
            if c is None:
                return None
            out += c
    return out


# (a list entry whose profile is cut short, paired by the list's own note: Tetosbitac's "4^3,3^" is snoc's oxitic copy,
#  the one atlas shape with snoc's cells)
BY_NOTE = {"Tetosbitac": "c41b4cd39c7a"}


def entries():
    rows = []
    for line in open(os.path.join(HERE, "oxitic_list.txt")):
        c = line.rstrip("\n").split("\t")
        if len(c) < 6 or c[2].strip().lower() != "oxitic":
            continue
        cells = ", ".join(x.strip() for x in c[8:15] if x.strip())
        orbits = Counter()
        for n, mult in re.findall(r"(\d+)(?:x(\d))?\s+[a-z]", cells + " "):
            orbits[int(n)] += int(mult or 1)
        rows.append({"name": c[0].strip(), "full": c[1].strip(), "vertices": int(c[3]), "profile_text": c[4].strip(),
                     "profile": parse_profile(c[4].replace(" ,", ",").replace(", ", ",")), "figure": c[5].strip(),
                     "degrees": c[7].strip(), "cells": cells, "orbits": orbits,
                     "related": c[15].strip() if len(c) > 15 else ""})
    return rows


def atlas():
    out = []
    for s in json.load(open(os.path.join(TOX, "toxitic_shapes.json")))["oxitic"]:
        V = s["vertices"]
        prof = Counter({int(k): round(n * 2 / V) for k, n in s["edges"].items()})
        orbits = Counter(int(n) for n in re.findall(r"(\d+)x\[", s["signature"].split("|")[0]))
        out.append({"key": s["key"], "atlas": s.get("name"), "kind": s["kind"], "vertices": V, "profile": prof,
                    "orbits": orbits, "cells": sum(int(n) for n in re.findall(r"(\d+)x\[", s["signature"].split("|")[0]))})
    return out


def main():
    L, A = entries(), atlas()
    match, rep = {}, []
    for e in L:
        fit = [a for a in A if a["vertices"] == e["vertices"] and a["profile"] == e["profile"]]
        if len(fit) > 1:
            fit2 = [a for a in fit if a["orbits"] == e["orbits"]]
            fit = fit2 or fit
        e["fit"] = [a["key"] for a in fit]
    # (a list name fitting several shapes, and shapes fitting several names: each set of names and shapes that fit
    #  each other alike is told apart in the atlas's order, as the list's letters are)
    for e in L:
        if e["name"] in BY_NOTE:
            e["fit"] = [BY_NOTE[e["name"]]]
    for e in L:
        if len(e["fit"]) == 1:
            match.setdefault(e["fit"][0], []).append(e["name"])
    groups = {}
    for e in L:
        if len(e["fit"]) > 1:
            groups.setdefault(tuple(e["fit"]), []).append(e["name"])
    order = {a["key"]: i for i, a in enumerate(A)}
    for keys, names in groups.items():
        ks = sorted(keys, key=lambda k: order[k])
        if len(ks) == len(names):
            for k, n in zip(ks, names):
                match.setdefault(k, []).append(n)
        rep.append(f"- {', '.join(names)} fit the same {len(ks)} atlas shapes ({', '.join(ks)}): "
                   + ("paired in the atlas's order." if len(ks) == len(names) else "not paired."))
    by_name = {e["name"]: e for e in L}
    lines = ["# The community's oxitic list matched to the atlas", "", __doc__.strip().split("\n\n")[0], "",
             "| list name | full name | atlas key | atlas name | kind | profile |", "|---|---|---|---|---|---|"]
    A_by = {a["key"]: a for a in A}
    for e in L:
        ks = [k for k, ns in match.items() if e["name"] in ns]
        for k in ks or [""]:
            a = A_by.get(k, {})
            lines.append(f"| {e['name']} | {e['full']} | {k or '(none)'} | {a.get('atlas') or ''} | {a.get('kind', '')} | "
                         f"{e['profile_text']} |")
    un = [a for a in A if a["key"] not in match]
    lines += ["", "Notes:", ""] + rep
    lines += ["", "Atlas shapes no list name fits: " + ("; ".join(f"{a['key']} ({a['atlas'] or 'unnamed'}, {a['kind']}, "
              f"{a['vertices']} vertices, {a['cells']} cells, profile {dict(sorted(a['profile'].items()))})" for a in un)
              or "none") + "."]
    unl = [e["name"] for e in L if not any(e["name"] in ns for ns in match.values())]
    lines += ["", "List names no atlas shape fits: " + (", ".join(unl) or "none") + "."]
    open(os.path.join(HERE, "oxitic_match.md"), "w").write("\n".join(lines) + "\n")
    json.dump({k: v for k, v in match.items()}, open(os.path.join(HERE, "oxitic_names.json"), "w"), indent=1)
    print("\n".join(lines[-6:]))
    print(f"{len(match)} atlas shapes named; {len(un)} not; {len(unl)} list names unmatched")


if __name__ == "__main__":
    main()
