"""The kidecaic and kicontic shapes relettered to the community's list of 2026-12-03 (kidecaic_list.txt; the
kicontic rows are the same with -sid -> -sc and Decachoron -> 48). Each shape is matched by the list's two columns,
the edges at a vertex (by how many cells meet at each) and the vertex figure, computed from its polychoron at its
central seed; where several shapes share both columns (the rule leaves their order open) they keep the order their
letters had. -> rename_<group>.json: current name -> (new name, full name). (python relabel_bosid.py <cols json>...)"""
import json
import re
import sys

GREEK = ["a", "be", "ga", "de", "e", "ze", "he", "the", "i", "ka", "la", "mu", "nu"]


def ms(s):
    """A profile, written either way ('5568 10,4^3,3^6' or '5 5 6 8 10,4^3,3^6'), as a sorted multiset."""
    out = []
    for part in s.replace(", ", ",").split(","):
        for tok in part.split():
            m = re.fullmatch(r"(\d+)\^(\d+)", tok)
            if m:
                out += [int(m.group(1))] * int(m.group(2))
            elif len(tok) > 1 and tok not in ("10", "12"):
                out += [int(ch) for ch in tok]
            else:
                out.append(int(tok))
    return tuple(sorted(out))


def rank(name):
    """A name's place by its Greek letter (A-, Be-, Ga-, ...): the order kept among shapes the columns do not part."""
    for i, g in sorted(enumerate(GREEK), key=lambda x: -len(x[1])):
        if name.startswith(g) and not name.startswith(("apb", "pet", "tet", "sig", "gig", "saw", "gaw", "sn", "cat")):
            return GREEK.index(g)
    return 99


def relabel(cols, current, suffix):
    rows = [l.split("\t") for l in open("kidecaic_list.txt").read().strip().split("\n")]
    groups = {}
    for r in rows:
        name, full = r[0][0].upper() + r[0][1:], r[1].replace("\u222b", "B")
        if suffix != "sid":
            name = "Snoc" if name == "Snad" else (name[:-3] + "sc" if name.endswith("sid") else name[:-1] + "c")
            full = "Snub Tetracontoctachoron" if full == "Snub Decachoron" else full.replace("Decachoron", "48")
        groups.setdefault((ms(r[4]), ms(r[5])), []).append((name, full))
    byprof = {}
    for k, v in cols.items():
        byprof.setdefault((ms(v["edges"]), ms(v["vfig"])), []).append(current[k])
    out, notes, surplus = {}, {}, []
    # (a list profile no shape has exactly: the shapes with its vertex figure and edges one count apart, not matched)
    taken = {p for p in groups if p in byprof}
    for prof, names in groups.items():
        shapes = byprof.get(prof, [])
        if not shapes:
            near = [q for q in byprof if q not in taken and q[1] == prof[1] and len(q[0]) == len(prof[0])
                    and sum((__import__("collections").Counter(q[0]) - __import__("collections").Counter(prof[0])).values()) == 1]
            if len(near) == 1:
                taken.add(near[0])
                shapes = byprof[near[0]]
                for s_ in shapes:
                    notes[s_] = f"edges at a vertex one count apart from the list's ({near[0][0]} for {prof[0]})"
        # (first a shape whose name is already one of these keeps it, then the rest by their letters' order)
        rest_names = list(names)
        for s_ in shapes:
            hit = [x for x in rest_names if x[0].lower() == s_]
            if hit:
                out[s_] = hit[0]
                rest_names.remove(hit[0])
        for s_ in sorted((x for x in shapes if x not in out), key=rank):
            if rest_names:
                out[s_] = rest_names.pop(0)
        surplus += [n for n, _ in rest_names] if shapes else ([] if all(
            n.lower() in current.values() for n, _ in names) else [n for n, _ in names])
    for n in list(current.values()):           # (shapes without computed columns keep a listed name they have)
        for names in groups.values():
            for nn, f in names:
                if nn.lower() == n and n not in out:
                    out[n] = (nn, f)
    return out, surplus, notes


if __name__ == "__main__":
    for path, group, suffix, cur_path in zip(*[iter(sys.argv[1:])] * 4):
        cols = json.load(open(path))
        current = json.load(open(cur_path))
        out, un, notes = relabel(cols, current, suffix)
        json.dump({"rename": out, "no_shape": un, "notes": notes}, open(f"rename_{group}.json", "w"), indent=1,
                  ensure_ascii=False)
        print(group, len(out), "matched; listed names with no shape:", un, "; notes:", notes)
        for k, (n, f) in sorted(out.items()):
            if k != n.lower():
                print(f"  {k:14s} -> {n}")
