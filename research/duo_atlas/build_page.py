"""The Duoprism and Duoantiprism Symmetry Domain page (assets/duo_domain.html): every map of maps/ (build_maps.py),
in the viewer of ../a4_atlas/build_page.py, with two sliders to choose the polygons p ≤ q and, under them, that pair's
duoprism and duoantiprism groups.

    python3 build_page.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
from fractions import Fraction as Fr

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "a4_atlas"))
import build_page as BP                               # noqa: E402
sys.path.insert(0, HERE)
import families as F                                  # noqa: E402

GON = {2: "digon", 3: "triangle", 4: "square", 5: "pentagon", 6: "hexagon", 7: "heptagon", 8: "octagon",
       9: "enneagon", 10: "decagon", 11: "hendecagon", 12: "dodecagon", 16: "hexadecagon", 20: "icosagon"}
SYMBOL = {"fullrefl_p2mm": "[+] p2mm", "fullrefl_p2mg": "[+] p2mg", "fullrefl_p2gg": "[+] p2gg",
          "fullrefl_c2mm": "[+] c2mm", "refl_pm": "[|] pm", "refl_pg": "[|] pg", "refl_cm": "[|] cm",
          "flip": "[.] p2", "trans": "[ ] p1"}


def symmetries():
    out = []
    maps = sorted(glob.glob(os.path.join(HERE, "maps", "*_map.json")))
    rows = []
    for path in maps:
        m = json.load(open(path))
        du = m["duo"]
        rows.append((du["p"], du["q"], 0 if du["kind"] == "duoprism" else 1, du["index"], du["key"], du["params"], m,
                     path))
    rows.sort(key=lambda r: r[:6])
    for p, q, k, idx, key, prm, m, path in rows:
        du = m["duo"]
        own, num, also = F.pair_name(p, q, du["bowers"], du["free"])
        name = own.capitalize() + f" ({num}" + (f"; Bowers's {also}" if also and also != own else "") + ")"
        n_same = sum(1 for r in rows if r[:3] == (p, q, k) and r[6]["duo"]["bowers"] == du["bowers"]
                     and r[6]["duo"]["free"] == du["free"])
        if n_same > 1:
            name += f" {prm}"
        out.append({"key": m["group"], "name": name, "bracket": f"{SYMBOL.get(key, key)} · {m['order']}",
                    "order": m["order"], "pair": f"{p},{q}",
                    # (its class across the pairs, for the p, q sliders: a move keeps the class, and the chiral
                    #  polygon's role: the first or the second slider's)
                    "cls": "|".join([du["kind"], du["bowers"], "p" if du["free"][0] and not du["free"][1] else
                                     "q" if du["free"][1] and not du["free"][0] else ""]),
                    "section": ("Duoprism" if k == 0 else "Duoantiprism") + f" {p},{q} family",
                    "title": f"{key} {tuple(prm)}: index {idx} in the family's full group",
                    "chamber": f"{p},{q}", "path": path,
                    "chip": "chamber = " + ("1 domain" if True else "")})
    return out


def notes_duo(g, maps, syms):
    m = maps[g]
    du = m["duo"]
    s = next(x for x in syms if x["key"] == g)
    p, q = du["p"], du["q"]
    by = lambda dim: [t for t in m["types"] if t["dim"] == dim]       # noqa: E731
    (m1, w1), (m2, w2) = du["chamber"]
    kind = "duoprism" if du["kind"] == "duoprism" else "duoantiprism"
    free = du["free"]
    dom = [f"{s['name']}, order {m['order']}, is a toroidal group (Rastanawi and Rote's class {du['key']} with "
           f"parameters {tuple(du['params'])}; {s['bracket'].split(' · ')[0]}): it keeps the two circles x₁x₂ and "
           f"x₃x₄ and acts on a point's two angles θ, ψ. It is a subgroup of the {p},{q}-{kind}'s full group of "
           f"index {du['index']}, on the same polygon pair: its rotations of the first circle make a {p}-fold and "
           f"of the second a {q}-fold" + (" (with the half-turns of the antiprism family: 2p- and 2q-fold)"
                                           if kind == "duoantiprism" else "") + ".",
           "The map is drawn on the chamber of the reflections that map the group to itself: the tetrahedron with "
           f"corners c₁, c₁′ on the first circle at θ = {m1} and {m1} + {w1} turn and c₂, c₂′ on the second at "
           f"ψ = {m2} and {m2} + {w2} turn. Seeds that those reflections map to each other make congruent "
           "polychora. It is drawn true to shape: the flat tetrahedron on those four points, its edge c₁c₁′ "
           f"{2 * np.sin(np.pi * float(Fr(w1))):.4f} and c₂c₂′ {2 * np.sin(np.pi * float(Fr(w2))):.4f} long "
           "against √2 for the four edges between the circles (the two polygons' angles, so the more different "
           "the polygons the more lopsided the chamber). Inside it a seed sits at the share of each angle and of "
           "r₂² that it has, so planes of β are not drawn flat."
           + (" No mirror bounds " + " or ".join(n for n, f in zip(("θ", "ψ"), free) if f) + ": the shape does not "
              "depend on that angle, and it is drawn over a " + " and ".join(f"1/{4 * pq} turn" for pq, f in
                                                                             zip((p, q), free) if f) + "."
              if any(free) else ""),
           "A seed's two radii do not change its polychoron: scaling the two planes apart is a linear map, so the "
           "hull's cells stay the same. So the shape depends on the angles alone, and every wall is a face of the "
           "chamber (one angle at a mirror)."]
    region = by("region")
    dom.append("Inside, every seed makes " + ", ".join(f"<b>{t['id']}</b> ({t['vertices']} vertices, cells "
                                                       f"{t['cells']})" for t in region) + ". "
               + ("On the faces: " + "; ".join(f"{t['id']} ({t['vertices']} vertices) {t['locus']}" for t in
                                               by("wall")) + ". " if by("wall") else "No face carries another shape. ")
               + ("On the edges between the circles: " + "; ".join(f"{t['id']} ({t['vertices']} vertices) "
                                                                  f"{t['locus']}" for t in by("line")) + "."
                  if by("line") else ""))
    cert = du["certificate"][-1] if du["certificate"] else ""
    how = ["The groups of the family are found in duo_atlas/families.py: every Rastanawi–Rote class instance whose "
           "order divides the full group's, put inside it by a translation (and a symmetry of the square) where it "
           "fits, kept when its rotations on the two circles are the full group's (smaller polygons are smaller "
           "families) and when it is in Bowers's ortho-toroidal kingdom; one of each conjugacy class. A group of the "
           "P,Q-duoprism family (P, Q even) that also fits in the P/2,Q/2-duoantiprism's group is that family's "
           "(duo_atlas/reassign.py).",
           "No curved wall (duo_atlas/certify.py): for every pair of neighbouring cells at a seed inside the chamber "
           "and on each face, the determinant of five orbit points is a Laurent polynomial in e^{2iθ}, e^{2iψ} with "
           "coefficients in Q(ζ); a 2 × 2 minor test in Z[ζ] shows it is a product of a function of θ and one of ψ "
           "(so its zeros are lines θ = const, ψ = const), and each such line's place is checked off the chamber; "
           "the few that are not products keep one sign across the chamber (the rule the symmap package keeps). "
           + (f"Here: {cert}." if cert else ""),
           "The shapes are read at the chamber's centre, its four faces, its four edges between the circles, and its "
           "two circle edges and corners (flat: polygons), each at the point of equal β, and at a second radius.",
           "β are a seed's distances to the four faces, scaled to sum to 1. The seed is in the standard basis: "
           "paste it into the generator's Coordinates mode with the Toroidal groups family, class "
           f"<code>{du['key']}</code>, parameters {', '.join(map(str, du['params']))} (<code>{m['generator']}</code>)."]
    return [{"title": "The domain", "items": dom},
            {"title": "How the map was made", "items": how},
            {"title": "Names and markers", "items": [
                "Symmetry names: the pair's stem, then Bowers's class ending (as Bowers and Username5243 "
                "agreed on tisdukipic): tisdippic, tiskidippic, tisdukipic, tiskidappic (kidappic: Bowers's rename of dugypic, "
                "to match kidippic). The stem is the pair's duoprism acronym without dip (tis, thid, squip); for one polygon twice "
                "Klitzing's (trid, pe, hid, ...; squid for 4,4: triddippic, squiddippic). A pro- class (mirrors on one circle only) writes the chiral polygon first, as Bowers's "
                "protisdip (ki3 × 4) and prositdip (ki4 × 3): tisprodippic and sitprodippic, the larger polygon's "
                "first stem, an i, then the smaller's (sit, pis, hat). In brackets: the numeric form "
                "(3,4-prodippic, the chiral polygon first) and Bowers's own name where it differs.",
                "Names: each shape is named from where its vertices sit on the torus (names.py). Six patterns "
                "cover every shape: duoprism (every point of a grid), duoantiprism (a checkerboard), "
                "prismantiprismoid (alternate one way, rows in pairs the other), truncatoprismantiprismoid (in "
                "pairs both ways), snub prismantiprismoid and tetraswirlprism (every fourth point, rows shifted "
                "0, 2, 1, 3 or 0, 1, 2, 3). The 4D isogonals list names each for one polygon pair (triangular, "
                "square or hexagonal); the names for the other pairs extend it with the two-polygon form of "
                "polytope.net's Category A (triangular-hexagonal duoprism, smaller polygon first). The short names "
                "in brackets are Bowers-style acronyms, also the shapes' ids (below).",
                "Di-n-gons: a duoprism or duoantiprism whose polygon is not regular in that part of the chamber has "
                "a di-n-gon there (2n vertices, two edge lengths in turn; every such polygon of these maps is one), "
                "and the name says so, as Username5243 proposed in place of \"subsymmetrical\": in tisdippic, the "
                "square-ditrigonal, triangular-ditetragonal and ditrigonal-ditetragonal duoprisms. A duoprism's "
                "polygons are in order of vertex count, a duoantiprism's by n (ditrigonal-square duoantiprism: its "
                "triangular antiprisms come from a ditrigon, the alternated ditrigonal-octagonal duoprism); the "
                "regular one first of two alike. A prismantiprismoid is named n-2m as Klitzing's (n,2m)-pap "
                "(the edge-alternated 2n-4m duoprism): n the alternated polygon, first; n-2m and m-2n are different "
                "shapes, and a pair of two different polygons has both. One shape can sit at two places of a map (the same regular duoprism, its "
                "edges in different classes of the group): it has one name and two ids.",
                "Ids: the short names (one id for one polychoron on every map of the page; a second shape of the "
                "same name, the same polytope with its edges in other classes of the group, gets -2, -3, ...). "
                "Klitzing's are kept where he gives one, but for titdip and sisdip (his triddip and tes: both stems "
                "written out, as in the confirmed list); the rest are built the same way: the polygons' stems, "
                "smaller first (a prismantiprismoid's alternated one first), then dip (duoprism), dap "
                "(duoantiprism), pap (prismantiprismoid), and, new, tapap (truncatoprismantiprismoid), snap "
                "(snub prismantiprismoid), tetswip (tetraswirlprism). A di-n-gon's stem (the confirmed list's rule) is d and the n-gon's letters: dit, det, dep (dpe after "
                "a vowel), and, extended, dig 2, dex 6, deh 7 (dhe after a vowel), dok 8, den 9, ded 10. A regular "
                "polygon before it takes its first stem with an a after a consonant (ta, sa, pe, ha, ...): taditdip "
                "(triangular-ditrigonal duoprism), saditdip, tadpedip, peditdip; a di-n-gon first is followed by "
                "the other's stem, both written out for two alike: ditdetdip, ditdepdip, ditditdip, detdetdip, "
                "and a regular polygon second takes its second stem: dithedip. New stems: "
                "ted 14, oked 18, ic 20, itet 24, iok 28, trid 32, trih 36, tek 40 (first: teda, okeda, ica, ...).",
                "Markers: each shape is marked at the point of equal β of its place (the uniform points of the "
                "reflection group whose chamber is drawn), except where the pair's duoprism group (its Wythoffian "
                "symmetry) has a uniform point there: then every map of the pair marks that place at it (uniform.py; "
                "read again on each map). Each map adds its own shapes' uniform and scaliform points beside the "
                "markers (squares), never in place of them.",
                "Degenerate (flat): on the circle edges and at the corners the images make a polygon, named as on "
                "Bowers's polygon page (trig, square, peg, hig, heg, oc, en, dec, dog, ted, hed; past his list, "
                "extended: oked 18, icog 20, itig 24, iog 28, tridig 32, trihig 36, tekog 40). One with two edge "
                "lengths in turn is a di-n-gon: ditrigon (ditrig), ditetragon (disquare), dipentagon (dipeg), ..."]},
            {"title": "Status", "status": True, "items": [
                "Mapped: the groups without the swap of the two circles. The swap groups (p = q) depend on the "
                "radii too: their maps are to come."]}]


def shared(g, t, others, names):
    """The "also under" note: the pair's other symmetries with the same polychoron, then how many maps of other
    pairs have it (a polygon is on nearly every map: none listed)."""
    if t.get("dim") == "flat":
        return []
    pr = g.split("_")[1:3]
    mine = [h for h in others if h.split("_")[1:3] == pr]
    rest = {tuple(h.split("_")[1:3]) for h in others if h.split("_")[1:3] != pr}
    out = [names[h] + (f" ({h.split('_')[0]} family)" if h.split("_")[0] != g.split("_")[0] else "") for h in mine]
    if rest:
        out.append(f"{len(rest)} other polygon pair{'s' if len(rest) > 1 else ''}")
    return out


_add_uniform = BP.add_uniform


def add_uniform(d, path, prefix, g, base=False):
    """uniform.py's markers: first the main symmetry's (dippic's) uniform points for each place ("moves"), then the
    map's own uniform and scaliform points (added beside the markers, never replacing them)."""
    src = path.replace("_map.json", "_uniform.json")
    if os.path.exists(src):
        for mv in json.load(open(src)).get("moves", []):
            for e in d["examples"]:
                if e["id"] == mv["id"] and max(abs(a - b) for a, b in zip(e["q"], mv["from"])) < 1e-6:
                    e.update(q=mv["q"], beta=mv["beta"], seed=mv["seed"])
            for t in d["types"]:
                if t["id"] == mv["id"]:
                    t.update(seed=mv["seed"], beta=mv["beta"],
                             example="the uniform point of the pair's duoprism group (all edges equal there)")
    _add_uniform(d, path, prefix, g, base=False)


def main():
    BP.add_uniform = add_uniform
    syms = symmetries()
    BP.FAMILIES["duo"] = {"title": "Duoprism and Duoantiprism Symmetry Domain", "out": "duo_domain.html",
                          "dir": os.path.join(HERE, "maps"), "chamber": "duo",
                          "path": lambda key: next(s["path"] for s in syms if s["key"] == key),
                          "symmetries": [{k: v for k, v in s.items() if k != "path"} for s in syms],
                          "notes": notes_duo, "shared": shared}
    BP.main("duo")


if __name__ == "__main__":
    main()
