"""The A4 domain viewer (../../assets/a4_domain.html): every A4 symmetry mapped so far (a4_map_<group>.json, from
a4_map.py), on the A4 chamber, with buttons to choose the symmetry. Laid out like the Symmetry Domain page of the
swirlprism atlas (a4_template.html shares its styles, key and controls).

    python a4_map.py && python build_page.py            # (b4, d4: the B4 and D4 pages, ../b4d4_atlas)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tetraswirl_atlas"))
from place_colors import DARK, LIGHT, _oklch_to_hex  # noqa: E402  (the Symmetry Domain page's colour rule)

import a4_map as M  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "f4_atlas"))
import f4_map as F4M  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "pages"))
from symmetry_list import same_as  # noqa: E402  (each shape's name under its full symmetry)
try:                                     # (the formal names list matched to the maps' shapes: pages/formal_names.py)
    FORMAL = json.load(open(os.path.join(ROOT, "pages", "formal_names.json"), encoding="utf-8"))
except FileNotFoundError:
    FORMAL = {}

# (every A4 symmetry: the ones not mapped yet are listed, greyed)
SYMMETRIES = [
    {"key": "pennic", "name": "Pennic", "bracket": "[3,3,3]", "order": 120},
    {"key": "decaic", "name": "Decaic", "bracket": "[[3,3,3]]", "order": 240},
    {"key": "kipennic", "name": "Kipennic", "bracket": "[3,3,3]+", "order": 60},
    {"key": "kidecaic", "name": "Kidecaic", "bracket": "[[3,3,3]]+", "order": 120},
    {"key": "iodecaic", "name": "Iodecaic", "bracket": "[[3,3,3]+]", "order": 120},
]
DIM_N = {"region": 3, "wall": 2, "line": 1, "point": 0}
B4D4 = os.path.join(ROOT, "b4d4_atlas")
F4 = os.path.join(ROOT, "f4_atlas")
H4 = os.path.join(ROOT, "h4_atlas")
# (each family's page: its symmetries, where their maps are, its title, chamber chips and notes)
FAMILIES = {
    "a4": {"title": "A4 Symmetry Domain", "out": "a4_domain.html", "dir": HERE, "prefix": "a4_map", "chamber": "A4",
           "symmetries": SYMMETRIES},
    "b4": {"title": "B4 Symmetry Domain", "out": "b4_domain.html", "dir": B4D4, "prefix": "b4d4_map", "chamber": "B4",
           "symmetries": [{"key": "tessic", "name": "Tessic", "bracket": "[4,3,3]", "order": 384},
                          {"key": "kitessic", "name": "Kitessic", "bracket": "[4,3,3]+", "order": 192},
                          {"key": "tessipyritic", "name": "Tessipyritic", "bracket": "[4,(3,3)+]", "order": 192}]},
    "d4": {"title": "D4 Symmetry Domain", "out": "d4_domain.html", "dir": B4D4, "prefix": "b4d4_map", "chamber": "D4",
           "symmetries": [{"key": "demitessic", "name": "Demitessic", "bracket": "[3¹,¹,¹]", "order": 192},
                          {"key": "kidemitessic", "name": "Kidemitessic", "bracket": "[3¹,¹,¹]+", "order": 96}]},
    "f4": {"title": "F4 Symmetry Domain", "out": "f4_domain.html", "dir": F4, "prefix": "f4_map", "chamber": "F4",
           "symmetries": [{"key": "icoic", "name": "Icoic", "bracket": "[3,4,3]", "order": 1152},
                          {"key": "contic", "name": "Contic", "bracket": "[[3,4,3]]", "order": 2304},
                          {"key": "kiicoic", "name": "Kiicoic", "bracket": "[3,4,3]+", "order": 576},
                          {"key": "kicontic", "name": "Kicontic", "bracket": "[[3,4,3]]+", "order": 1152},
                          {"key": "iocontic", "name": "Iocontic", "bracket": "[[3,4,3]+]", "order": 1152},
                          {"key": "icopyritic", "name": "Icopyritic", "bracket": "[3,4,3+]", "order": 576},
                          {"key": "toxitic", "name": "Toxitic", "bracket": "[3+,4,3+]", "order": 288},
                          {"key": "oxitic", "name": "Oxitic", "bracket": "[[3+,4,3+]]", "order": 576},
                          {"key": "oxitic_full", "name": "Oxitic, full domain", "bracket": "[[3+,4,3+]]",
                           "order": 576}]},
}
FAMILIES["h4"] = {"title": "H4 Symmetry Domain", "out": "h4_domain.html", "dir": H4, "prefix": "h4_map", "chamber": "H4",
                  # (ixitic's map from its exact sheets: symmap.sheets)
                  "path": lambda key: os.path.join(H4, "exact", f"{key}_map.json") if key == "ixitic" else
                  os.path.join(H4, f"h4_map_{key}.json"),
                  "symmetries": [{"key": "hyic", "name": "Hyic", "bracket": "[5,3,3]", "order": 14400},
                                 {"key": "kihyic", "name": "Kihyic", "bracket": "[5,3,3]+", "order": 7200},
                                 {"key": "ixitic", "name": "Ixitic", "bracket": "5[3+,4,3+]", "order": 1440},
                                 {"key": "ixoic", "name": "Ixoic", "bracket": "5[[3+,4,3+]]", "order": 2880}]}
PRISM = os.path.join(ROOT, "prism_atlas", "exact")
_PP = [("dopic", "Dopic", "[5,3,2]", 240), ("prodopic", "Prodopic", "[[5,3]+,2]", 120),
       ("kidopic", "Kidopic", "[5,3,2]+", 120), ("cupic", "Cupic", "[4,3,2]", 96),
       ("procupic", "Procupic", "[[4,3]+,2]", 48), ("kicupic", "Kicupic", "[4,3,2]+", 48),
       ("pyripic", "Pyripic", "[4,3+,2]", 48), ("pyrapic", "Pyrapic", "[4,(3,2)+]", 48),
       ("tepic", "Tepic", "[3,3,2]", 48), ("protepic", "Protepic", "[[3,3]+,2]", 24),
       ("kitepic", "Kitepic", "[3,3,2]+", 24), ("tetappic", "Tetappic", "[3,3⩫2]", 48),
       ("protetapic", "Protetapic", "[[3,3]⩫2]", 24), ("kitetapic", "Kitetapic", "[3,3⩫2]+", 24)]
_PP_BASE = {k: ("[5,3,2]", 240) if k.endswith("dopic") else
            ("[3,3,2]", 48) if k in ("tepic", "protepic", "kitepic", "tetappic", "protetapic", "kitetapic") else
            ("[4,3,2]", 96) for k, *_ in _PP}
FAMILIES["prism"] = {"title": "Polyhedral Prism Symmetry Domain", "out": "prism_domain.html", "dir": PRISM,
                     "path": lambda key: os.path.join(PRISM, f"{key}_map.json"), "chamber": "polyhedral prism",
                     "symmetries": [{"key": k, "name": n, "bracket": b, "order": o,
                                     "chamber": _PP_BASE[k][0],
                                     "chip": _PP_BASE[k][0] + " chamber = " + {1: "1 domain", 2: "½ domain"}[
                                         _PP_BASE[k][1] // o]
                                     + (" (shown twice: mirrored in x₃ = 0)" if _PP_BASE[k][0] == "[3,3,2]" else "")}
                                    for k, n, b, o in _PP]}
# (oxitic lines no list had, found on the exact map: names suggested to the community, research/oxitic_new_lines.md)
CHIPS = {"ixitic": "10 chambers = 1 domain", "pennic": "chamber = 1 domain", "kipennic": "chamber = ½ domain", "decaic": "chamber = 2 domains (the swap)",
         "iodecaic": "chamber = 1 domain", "kidecaic": "chamber = 1 domain",
         "tessic": "chamber = 1 domain", "kitessic": "chamber = ½ domain", "tessipyritic": "chamber = ½ domain",
         "demitessic": "D4 chamber = 1 domain",
         "kidemitessic": "D4 chamber = ½ domain",
         "icoic": "chamber = 1 domain", "kiicoic": "chamber = ½ domain", "contic": "chamber = 2 domains (the swap)",
         "kicontic": "chamber = 1 domain", "iocontic": "chamber = 1 domain", "icopyritic": "chamber = ½ domain",
         "toxitic": "chamber = ¼ domain", "oxitic": "domain = 1 chamber: ¼ T (b4 smallest)",
         "oxitic_full": "domain = 2 chambers: C and r4 C (β1 ≥ 0)",
         "hyic": "chamber = 1 domain", "kihyic": "chamber = ½ domain"}


OXITIC_COMMON = [
    "Its walls are curved: surfaces over Q(√2), cut exactly into faces (a4_atlas: a4_curves, a4_arcs, a4_exactmap). "
    "Each face is read once at a point inside it and each arc once at an exact point on it (f4_atlas/f4_arcread.py); "
    "each side of a face is a piece named by its sign on every surface, so a wall face's two regions are exact "
    "(f4_atlas/f4_signmap.py). Each shape is marked at a point near the middle of its piece, read to confirm it.",
    "<b>Names.</b> The community's agreed list (research/pages/oxitic_list.txt), matched by vertices and the edges at "
    "a vertex (research/pages/oxitic_match.py).",
    "<b>Curves in a mirror.</b> Tetabertetic, totabertetic and tatbitutic are curves in a mirror, each between two of "
    "the mirror's walls, drawn as lines.",
    "<b>Two lines the exact map found.</b> Gatawosbitac (where the bipyramidic sheet crosses the octahedral transitional "
    "one) and Awtotisbetic (where the octahedral and triangular transitional sheets cross), as the list of 2026-12-06 "
    "names them (matched by their edge profiles).",
    "<b>Names under the full symmetry.</b> A shape that is a higher symmetry's polychoron carries that name too: "
    "sabertetic = sabric, tetosbitac = snoc.",
    "So the map has 19 regions, 30 walls, 13 lines and 4 points."]


def notes(g, d):
    chart = ("The chamber is drawn in the gnomonic chart of the 3-sphere at its centre: the seed s (a point of the "
             "3-sphere) is shown where the ray through it meets the tangent space there, so the four mirrors are the "
             "faces of a flat tetrahedron, every plane of β is a plane and great circles are straight lines. Each "
             "corner is marked by the one β that is not zero there.")
    seeds = ("β are a seed's distances to the four mirrors, scaled to sum to 1. The seed is s = R⁻¹β, with R the "
             "generator's simple roots for A4, so it can be pasted into the generator's Coordinates mode.")
    if g == "pennic":
        dom = [f"Pennic symmetry [3,3,3] is the 5-cell's full symmetry group, order 120: the A4 reflection group. Its "
               f"chamber, the tetrahedron between four mirrors, is one fundamental domain: 1/120 of the 3-sphere.",
               "A seed's 120 images are the vertices of an isogonal polychoron. As a reflection group with no other "
               "symmetry, the polychoron is the same over each open face of the chamber: the fifteen Wythoffian "
               "polychora of the 5-cell family. The chamber's interior is gippid, its four faces two grips and two "
               "prips, its six edges two tips, two srips, deca and spid, and its corners two pens and two raps (each "
               "pair a shape and its dual, the same polychoron).",
               chart, seeds]
    elif g == "kipennic":
        dom = ["Kipennic symmetry [3,3,3]+ is the rotation half of pennic, order 60 (the alternating group A5). Its "
               "fundamental domain is two chambers, a chamber and its mirror image, so the chamber shown is half of "
               "one: 1/120 of the 3-sphere.",
               "On the chamber's faces a seed's 60 rotation images are its 120 pennic images (each reflection there "
               "fixes the seed or matches a rotation), so the faces carry the same Wythoffian polychora as pennic: "
               "grip and prip on the faces, tip, srip, deca and spid on the edges, pen and rap at the corners.",
               "Inside the chamber every seed makes one polychoron, snad: the snub decachoron in its kipennic version, "
               "5+5 snits, 10+10 gyro traps and 60 irregular tets, with 60 vertices (checked at 1500 random seeds: one "
               "polychoron throughout). It is chiral: the mirror chamber gives its mirror image.",
               chart, seeds]
    elif g == "iodecaic":
        dom = ["Iodecaic symmetry [[3,3,3]+] (order 120) keeps the 5-cell's rotations and takes its reflections only "
               "together with the swap of the 5-cell and its dual. It has no mirrors of its own, so the A4 chamber is "
               "one fundamental domain; the swap maps the group to itself, so a seed and its swap image (β read "
               "backwards) make the same polychoron, and the map is symmetric under β → (β4, β3, β2, β1).",
               "Its walls are curved: tetosbid and petosbid lie on planes, bipyosbid on a quartic. The map is built "
               "exactly, by computer algebra (a4_curves.py, a4_arcs.py, a4_walls.py), as for kidecaic: every pair of "
               "its 9 surfaces (the four mirrors and the fold planes β1 = β4 and β2 = β3 among them) split into its "
               "irreducible curves, here all straight lines, cut at their exact points (where they cross every other "
               "surface and meet every other curve). A wall is a whole piece of its surface between edges, and a curve "
               "is an edge only where walls hit each other. Checked: every wall's edges close, every edge is exact and "
               "met by a wall on its other surface, the map is its own swap image, every wall's example seed lies on "
               "that wall, and every line piece reads a known shape.",
               "On the mirrors a seed's images are the decaic ones, so the mirrors carry decaic's shapes.",
               chart, seeds]
    elif g == "kidecaic":
        dom = ["Kidecaic symmetry [[3,3,3]]+ (order 120) is the rotation half of decaic: the 5-cell's 60 rotations, "
               "and the swap of the 5-cell and its dual taken together with a reflection. It has no mirrors of its own, "
               "so the A4 chamber is one fundamental domain; the swap maps the group to itself, so a seed and its swap "
               "image (β read backwards) make the same polychoron, and the map is symmetric under β → (β4, β3, β2, β1). "
               "Its polychora are chiral: a mirror image of the chamber gives their mirror images.",
               "Its map is much finer than iodecaic's: 14 regions (abosid fills about half the chamber, apbosid a "
               "fifth, gabosid and bebosid most of the rest; several are thin slivers), 16 walls on planes and "
               "quadric and quartic surfaces, and three lines: snad all along the swap's axis, and the crossing lines "
               "sawbosid and gawbosid, where two surfaces meet.",
               "The map is built exactly, by computer algebra (a4_curves.py, a4_arcs.py, a4_walls.py): every pair of "
               "its 33 surfaces (the four mirrors among them) is split into its irreducible curves (Singular's prime "
               "decomposition), and each curve's points are solved exactly: where it crosses every other surface, "
               "where it meets every other curve, and where the swap-symmetric β1 + β4 turns along it. Each curve is "
               "traced only between its exact points. A wall is a whole piece of its surface between edges, and a "
               "curve is an edge only where walls hit each other; each piece is read once, at its deepest point. "
               "Checked: every wall's edges close, every edge is exact and met by a wall on its other surface, the "
               "map is its own swap image, every wall's example seed lies on that wall, and every arc reads a known "
               "shape.",
               "On the mirrors a seed's images are the decaic ones, so the mirrors carry decaic's shapes.",
               chart, seeds]
    else:
        dom = ["Decaic symmetry [[3,3,3]] is the 5-cell's symmetries with the swap of the 5-cell and its dual: order "
               "240. The swap reads β backwards, (β1, β2, β3, β4) → (β4, β3, β2, β1): a half-turn of the chamber about "
               "the axis β1 = β4, β2 = β3 (dashed). So half the chamber, β1 ≥ β4, is a fundamental domain (1/240 of "
               "the 3-sphere), and the whole chamber shows each shape twice, once on each side of the fold β1 = β4.",
               "The polychoron changes only on planes of β (every edge length form factors into linear forms), so "
               "the map is an exact arrangement of 22 planes besides the mirrors and the fold (decaic_atlas/"
               "arrangement.py): every face of it is classified (decaic_atlas/shapes.py) and named from the list. "
               "A face is drawn as a wall, line or point where its polychoron changes there; a plane where nothing "
               "changes is not drawn.",
               "On the mirrors the seed has fewer images (the Wythoffian shapes with decaic symmetry: bideca, spid, "
               "deca and their kin); the regions sabotid and gabotid fill the interior.",
               chart, seeds]
    return [
        {"title": "The domain", "items": dom},
        {"title": "Names and markers", "items": [
            "Shapes are named from the accepted lists; a shape found on several faces of the map is one row, its "
            "pieces counted under Where.",
            "Lightness shows dimension, as on the Symmetry Domain page: regions lightest, walls darker, lines darker "
            "still, points darkest.",
            "Every shape is marked by an example seed in each of its pieces: walls and lines at their most even seed "
            "(the least ratio of longest to shortest edge: decaic_atlas/optimize_seeds.py; for pennic and kipennic the "
            "uniform polychoron, equal β on its ringed nodes), regions at their central seed (the deepest point: "
            "decaic_atlas/central_seeds.py; the chamber's centre for pennic and kipennic). Selecting a region in the "
            "key paints its extent, the walls round it, in its colour, as on the swirlprism page.",
            "Boundaries are the shapes on the edges of a shape's pieces; separates lists the regions or walls a wall "
            "or line lies between."]},
        {"title": "Status", "status": True, "items": [
            "<b>Mapped:</b> " + ", ".join(f"{s['name']} {s['bracket']}" for s in SYMMETRIES if s["key"] in d) + ".",
            "<b>Next:</b> " + ", ".join(f"{s['name']} {s['bracket']}" for s in SYMMETRIES if s["key"] not in d)
            + " (curved walls: a4_exact.py)." if any(s_["key"] not in d for s_ in SYMMETRIES) else
            "<b>Next:</b> nothing: every A4 symmetry is mapped."]},
    ]


def notes_b4d4(g, d, syms):
    """The B4 and D4 pages' notes."""
    chart = ("The chamber is drawn in the gnomonic chart of the 3-sphere at its centre: a seed s is shown where the ray "
             "through it meets the tangent space there, so the mirrors are the faces of a flat tetrahedron and great "
             "circles are straight lines. Each corner is marked by the β that is not zero there.")
    seeds = ("β are a seed's distances to the B4 mirrors, scaled to sum to 1 (β1 the hexadecachoron's node, β4 the "
             "tesseract's). The seed is s = R⁻¹β, with R the generator's simple roots for B4; it works in the "
             "generator's Coordinates mode with any of these symmetries (their groups there are in the same basis).")
    flat = ("No group of the family has walls inside the B4 chamber (tessic_atlas/tessic_subgroups.md: the plane "
            "arrangement for tessic and demitessic; for the others the curved-wall map, a dense survey of the zones by "
            "the edges and the region closure check all find one region filling it). So the map is the chamber's "
            "fifteen faces, each classified by the polychoron a seed there makes (tessic_atlas/group.py), and checked "
            "at three more seeds to be one polychoron throughout (research/b4d4_atlas/b4d4_map.py).")
    if g == "tessic":
        dom = ["Tessic symmetry [4,3,3] is the tesseract's full symmetry group, order 384: the B4 reflection group. "
               "Its chamber, the tetrahedron between four mirrors, is one fundamental domain: 1/384 of the 3-sphere.",
               "A seed's 384 images are the vertices of the Wythoffian polychoron of its ringed nodes: gidpith inside, "
               "grit, proh, prit and tico on the faces, thex, sidpith, tat, rico, tah and srit on the edges, hex, ico, "
               "rit and tes at the corners.", flat, chart, seeds]
    elif g == "kitessic":
        dom = ["Kitessic symmetry [4,3,3]+ is the rotation half of tessic, order 192. Its fundamental domain is two "
               "chambers, a chamber and its mirror image, so the chamber shown is half of one.",
               "On the chamber's faces a seed's rotation images are its tessic ones, so the faces carry tessic's "
               "Wythoffian polychora. Inside, every seed makes snet, the snub tesseract: 192 vertices, 8 snub cubes, 16 "
               "snits, 24 gyro-squaps, 32 gyro-traps and 192 tets. It is chiral: the mirror chamber gives its mirror "
               "image.", flat, chart, seeds]
    elif g == "tessipyritic":
        dom = ["Tessipyritic symmetry [4,(3,3)+] keeps the tesseract's sign changes but only the even permutations of "
               "its coordinates: order 192. Of the chamber's mirrors only β4 = 0 (a sign change) is its own; the "
               "chamber is half of its fundamental domain.",
               "On the mirror β4 = 0 a seed makes sadi, the snub disicosatetrachoron (96 vertices, 2 degrees), where "
               "tessic has tico; inside, pysnet, the pyritosnub tesseract (192 vertices: 8 pyritosnub cubes, 16 snits, 24 "
               "rectangular trapezoprisms, 32 trips and 96 skew wedges). The other faces carry tessic's polychora: "
               "their tessipyritic orbit is the whole tessic one (prit's cells only fall in other classes here, so the "
               "classifier tells it apart until it is named by its vertices).", flat, chart, seeds]
    else:
        ki = g == "kidemitessic"
        dom = [("Kidemitessic symmetry D4+ is the rotation half of demitessic, order 96." if ki else
                "Demitessic symmetry [3¹,¹,¹] is the D4 reflection group, order 192: the tesseract's symmetries "
                "with an even number of sign changes.")
               + " The D4 chamber is drawn, a tetrahedron with corners β1 (hex), β2 (ico), β4 (hex) and β4′ (hex), β3's "
               "corner (rit) in the middle of the edge between the last two. It has the triangular symmetry of D4's "
               "triality, about the axis through ico's corner: its three hex corners, three tah faces and three rit "
               "edges are exchanged by it. Those symmetries of the chamber map D4 to itself (with D4 they make "
               "[3,4,3]), so seeds they exchange make congruent polychora and the map looks the same from each of its "
               "three sides. (The maps are found on one half of the chamber, the B4 chamber, cut off by the plane "
               "β4 = 0 through ico's corner, and carried to the rest by that symmetry; the plane is no D4 mirror and no "
               "shape's boundary, so it is not drawn.)",
               ("Inside, every seed makes sadi, the snub disicosatetrachoron: 8+8+8 snits, 24 disphenoids and 96 tets, "
                "3 degrees. On the mirrors a seed's rotation images are its demitessic ones, so the mirrors carry "
                "demitessic's shapes. (tico cannot be kidemitessic: it has 192 vertices.)" if ki else
                "Inside, every seed makes tico (24 truncated octahedra and 24 cubes, 3 degrees); on the mirrors rico "
                "and tah, on the edges rit and thex, at the corners hex and ico. thex has 1 degree here (an edge); the "
                "list gives it 2."), flat, chart, seeds]
    return [
        {"title": "The domain", "items": dom},
        {"title": "Names and markers", "items": [
            "Shapes are named from the accepted list (pages/tessic_source.txt); a shape found on several faces of the "
            "map is one row, its pieces counted under Where.",
            "Lightness shows dimension, as on the Symmetry Domain page: regions lightest, walls darker, lines darker "
            "still, points darkest.",
            "Every shape is marked by an example seed in each of its pieces: walls and lines at their most even seed "
            "(tessic_atlas/optimize_seeds.py) where that lies in the piece, else the uniform seed (equal β on its "
            "ringed nodes); the region at the chamber's centre. Selecting the region in the key paints its extent.",
            "Boundaries are the shapes on the edges of a shape's pieces; separates lists the regions or walls a wall "
            "or line lies between."]},
        {"title": "Status", "status": True, "items": [
            "<b>Mapped:</b> " + ", ".join(f"{s['name']} {s['bracket']}" for s in syms if s["key"] in d) + "."]},
    ]


PRISM_GROUP = {   # (each group as {(g, 1): g in K1} u {(g, z): g in K2}; z: h -> -h)
    "dopic": "Ih × {1, z}", "prodopic": "I × {1, z}", "kidopic": "I × 1 ∪ (Ih − I) × z",
    "cupic": "Oh × {1, z}", "procupic": "O × {1, z}", "kicupic": "O × 1 ∪ (Oh − O) × z",
    "pyripic": "Th × {1, z}", "pyrapic": "Th × 1 ∪ (Oh − Th) × z", "tepic": "Td × {1, z}",
    "protepic": "T × {1, z}", "kitepic": "T × 1 ∪ (Td − T) × z", "tetappic": "Td × 1 ∪ (Oh − Td) × z",
    "protetapic": "T × 1 ∪ (O − T) × z", "kitetapic": "T × 1 ∪ (Th − T) × z"}
def notes_prism(g, d, syms):
    """The polyhedral prism page's notes, from the map itself (symmap.single)."""
    m = d[g]
    s = next(x for x in syms if x["key"] == g)
    dop = g.endswith("dopic")
    full = s["chamber"]
    tet = full == "[3,3,2]"
    by = lambda dim: [t for t in m["types"] if t["dim"] == dim]   # noqa: E731
    name = lambda t: f"{t['id'].capitalize()}"                    # noqa: E731
    region = by("region")
    walls, lines = by("wall"), by("line")
    unlisted = [t for t in m["types"] if not t.get("listed", True)]
    dom = [f"{s['name']} symmetry {s['bracket']}, order {s['order']}, is {PRISM_GROUP[g]}: a 3D polyhedral group on "
           "(x₁, x₂, x₃) and the prism mirror z, h → −h, on the fourth coordinate (for the alterprism and antiprism "
           "groups, the elements of the second set come with z).",
           f"The reflection group {full} maps it to itself, so seeds that {full} maps to each other make congruent "
           f"polychora (the same one turned, or its mirror image), and the map is drawn on the {full} chamber, as the "
           "A4 page draws kipennic on the A4 chamber. The chamber is a tall tetrahedron: its base, the prism mirror "
           "h = 0 (β₄ = 0), is the [" + full[1] + ",3] triangle between the "
           + ("3-fold, 2-fold and 5-fold" if dop else "two 3-fold axes and the 2-fold" if tet else
              "3-fold, 2-fold and 4-fold") + " axes (β₁, β₂, β₃), where every polychoron is flat; its apex is the "
           "prism axis (β₄), a quarter turn of the 3-sphere above every point of the base."
           + (" Oh maps the group to itself as well: its mirror x₃ = 0 cuts the chamber in two halves with congruent "
              "polychora, so each shape shows twice, mirrored in that plane." if tet else ""),
           "Inside, every seed makes " + ", ".join(f"<b>{name(t)}</b> ({t['name']}: {t['vertices']} vertices, cells "
                                                  f"{t['cells']})" for t in region) + ". "
           + ("On the mirrors: " + "; ".join(f"{name(t)} on {t['locus'][3:]}" for t in walls) + ". " if walls else "")
           + ("On the edges from the prism axis: " + ", ".join(name(t) for t in lines) + "." if lines else "")]
    if unlisted:
        dom.append("Found on the map but not given under this symmetry in the list: "
                   + ", ".join(f"{name(t)} ({t['locus'][3:]})" for t in unlisted)
                   + ". The polytope there is that shape; the list's column of subsymmetries may want this symmetry "
                     "added.")
    how = ["Built with the symmap package (research/DOMAIN_VIEWER_GUIDE.md): the walls' candidate surfaces from the "
           "group itself (every pair of neighbouring cells becoming one hyperplane, a determinant of five orbit points "
           "in b, factored exactly"
           + (" over Q(√5)" if dop else " over Q") + ") and checked to cut the chamber into one-shape cells at 800 "
           "seeds; then the exact curves, arcs and faces, the faces read at their deepest points, walls and regions "
           "by pieces, lines and points from the arcs and the map's points (research/prism_atlas/exact).",
           ("The one wall inside the chamber lies in the plane x₃ = 0: there the alterprism's two halves line up and "
            "it becomes a prism (Pyripe). Every other wall lies in a mirror."
            if any(not t["mirrors"] for t in walls) else
            "No surface inside the chamber is a wall"
            + (": one candidate crosses it with the same polychoron on both sides and on it"
               if g in ("prodopic", "kidopic") else
               ": the plane x₃ = 0 has the same polychoron on both sides and on it" if tet else "")
            + ". So the map is the chamber's faces and edges, each read exactly; the walls lie in the mirrors."),
           "The chamber is drawn in the gnomonic chart of the 3-sphere at its circumcentre (the point at one distance "
           "from its four corners): mirrors are flat planes and the tetrahedron keeps its true proportions, the base "
           "level and the prism axis up. The larger the base's p, the smaller its triangle and the taller the "
           "tetrahedron looks.",
           "β are a seed's distances to the four mirrors of " + full + ", scaled to sum to 1. The seed is in the "
           f"generator's basis for its symmetry, <code>{m.get('generator') or g}</code> (the Prismatic family): paste "
           "it into the Coordinates mode, or use the Fundamental chamber mode with these β."]
    return [
        {"title": "The domain", "items": dom},
        {"title": "How the map was made", "items": how},
        {"title": "Names and markers", "items": [
            "Shapes are named from the community's list (pages/symmetry_list.txt); a shape that is another one under a "
            "larger symmetry shows that name in its badge.",
            "Lightness shows dimension: regions lightest, walls darker, lines darker still.",
            "Degenerate (flat): seeds whose images make no polychoron, listed apart and never counted with the "
            "polychora. On the prism mirror β₄ = 0 the images make a polyhedron (named as Bowers names the 3D isogonals, "
            "polytope.net/hedrondude/sym3.htm, with its 3D symmetry: doic, kidoic, cubic, kicubic, pyritic, tettic or "
            "kitettic); at the prism axis, the corner β₄, a dyad. The face, its edges and its corners are read as the "
            "map is: a flat shape of the face, of an edge where it differs from the face's, of a point where it differs "
            "from both. Drawn muted and dashed; hide them with the 'degenerate (flat)' box.",
            "Markers: every shape is marked in each of its pieces at a uniform point of the main symmetry of its "
            "chamber (Dopic, Cupic or Tepic): its Wythoffian seeds, equal β on the ringed mirrors and 0 on the others, "
            "where every edge has one length. Every symmetry on the chamber uses those same points, so a shape keeps "
            "its seed from one symmetry to the next (Sircope's is the same point under Cupic, Procupic, Kicupic and "
            "Pyrapic). Only where no uniform point lies in a piece is the marker the piece's deepest point (Snita's "
            "two pieces: Pyripe's wall runs through the uniform point). Every marker is read again and makes its "
            "shape."]},
        {"title": "Status", "status": True, "items": [
            "<b>Mapped:</b> " + ", ".join(f"{x['name']} {x['bracket']}" for x in syms if x["key"] in d) + "."]},
    ]


def notes_f4(g, d, syms):
    """The F4 page's notes."""
    chart = ("The chamber is drawn in the gnomonic chart of the 3-sphere at its centre: a seed s is shown where the ray "
             "through it meets the tangent space there, so the mirrors are the faces of a flat tetrahedron, every plane "
             "of β is a plane and great circles are straight lines. Each corner is marked by the β that is not zero "
             "there.")
    seeds = ("β are a seed's distances to the four F4 mirrors, scaled to sum to 1 (β1 and β2 the long mirrors, β3 and "
             "β4 the short ones; β1's corner is the 24-cell's vertex, β4's its dual's). The seed is s = R⁻¹β, with R "
             "the generator's simple roots for F4, so it can be pasted into the generator's Coordinates mode.")
    if g == "icoic":
        dom = ["Icoic symmetry [3,4,3] is the 24-cell's full symmetry group, order 1152: the F4 reflection group. Its "
               "chamber, the tetrahedron between four mirrors, is one fundamental domain.",
               "As a reflection group the polychoron is the same over each open face of the chamber: the fifteen "
               "Wythoffian polychora of the 24-cell family, nine shapes (a ringing and its reverse give congruent "
               "polychora, the 24-cell being self-dual). The interior is gidpii, the faces grico and prico, the edges "
               "tico, srico, icoi and sidpii, the corners ico and rico.", chart, seeds]
    elif g == "kiicoic":
        dom = ["Kiicoic symmetry [3,4,3]+ is the rotation half of icoic, order 576. Its fundamental domain is two "
               "chambers, a chamber and its mirror image, so the chamber shown is half of one.",
               "On the chamber's faces a seed's rotation images are its icoic ones, so the faces carry icoic's "
               "Wythoffian polychora. Inside, every seed makes snoc, the snub tetracontoctachoron in its kiicoic "
               "version: 576 vertices, 24+24 snub cubes, 96+96 octahedra and 576 tets. It is chiral: the mirror "
               "chamber gives its mirror image.", chart, seeds]
    elif g == "contic":
        dom = ["Contic symmetry [[3,4,3]] adds the swap of the 24-cell and its dual to icoic: order 2304. The swap "
               "reads β backwards, (β1, β2, β3, β4) → (β4, β3, β2, β1): a half-turn of the chamber about the axis "
               "β1 = β4, β2 = β3 (dashed). So half the chamber, β1 ≥ β4, is a fundamental domain, and the whole "
               "chamber shows each shape twice, once on each side of the fold β1 = β4.",
               "The polychoron changes only on planes of β, here over Q(√2) (contic_atlas/arrangement.py): every face "
               "of the exact arrangement is classified (contic_atlas/shapes.py) and named from the list (the Icoic "
               "and Contic Isogonals page). A face is drawn as a wall, line or point where its polychoron changes "
               "there.",
               "On the mirrors the seed has fewer images (bicont, spic, cont and their kin); the regions sabotic and "
               "gabotic fill the interior.", chart, seeds]
    elif g == "icopyritic":
        dom = ["Icopyritic symmetry [3,4,3+] (order 576) keeps the long mirrors (β1, β2) and turns the short ones into "
               "rotations. It is a normal half of icoic, so the chamber is half a fundamental domain: its image in a "
               "short mirror gives the mirror images of the same polychora.",
               "Pysnapi fills the whole chamber. On its own mirrors, the long ones, lie the new shapes: pysni on "
               "β1 = 0, prissi on β2 = 0 and sadi on their edge. On the short mirrors a seed's images are its icoic "
               "ones: grico on β4 = 0, and on β3 = 0 prico's orbit, which is pysnapi's polychoron, so no wall. The "
               "faces are classified under icopyritic (contic_atlas/group.py, CONTIC_SUB = icp) and named by the "
               "toxitic atlas's seeds (its two sheets: icp, and icpb read backwards).", chart, seeds]
    elif g == "toxitic":
        dom = ["Toxitic symmetry [3+,4,3+] (order 288) keeps an even number of long and of short reflections: a normal "
               "quarter of icoic, so the chamber is a quarter of a fundamental domain.",
               "One polychoron fills the whole chamber: sebtidi. Its mirror faces give pysni (β1 = 0, β4 = 0) and prissi "
               "(β2 = 0, β3 = 0), its edges sadi (β1 = β2 = 0 and β3 = β4 = 0), icoi and sidpii, its corners ico and "
               "rico.", chart, seeds]
    elif g == "oxitic":
        dom = ["Oxitic symmetry [[3+,4,3+]] (order 576) is toxitic with the swap. Toxitic's domain is the tetrahedron T of "
               "four F4 chambers (C, r1 C, r4 C, r1 r4 C). On T the map has three half-turns about axes through T's "
               "centre, each carrying every shape to itself: the swap b1 ↔ b3, b2 ↔ b4 (about sebtic), r1 r4: "
               "b1 ↔ b2, b3 ↔ b4 (about bimtec's line, where the four chambers meet), and their product b1 ↔ b4, "
               "b2 ↔ b3. (r1 r4 normalises oxitic, so a seed and its image under it give the same polychoron.) So the "
               "map's domain is a quarter of T, one chamber's worth: the tetrahedron with corners e1, e2, e3 and T's "
               "centre, where b4 is the smallest coordinate. Every seed has an image there. Its base is the mirror "
               "β3 + β4 = 0; each of its other three faces (b1 = b4, b2 = b4, b3 = b4) is a fold: its half-turn's axis "
               "runs across it from the centre to the middle of the opposite edge (drawn dashed) and turns one half of "
               "the face onto the other, so a curve meeting a fold goes on from the turned point of the same face. "
               "The planes β1 = 0 and β4 = 0 between the chambers run through it; the map crosses them.",
               ] + OXITIC_COMMON + [chart, seeds]
    elif g == "oxitic_full":
        dom = ["The same map on two F4 chambers: the F4 chamber C (where every β ≥ 0, the chamber the other F4 maps "
               "are drawn on) and its neighbour r4 C across β4 = 0 (their shared face drawn dotted), together the "
               "tetrahedron T ∩ {β1 ≥ 0}, with corners e2, e3, e4 and (e1 + e2) / 2. Its faces are the mirrors "
               "β2 = 0, β3 = 0, β3 + β4 = 0 and the fold β1 = 0, which the half-turn r1 r4 (b1 ↔ b2, b3 ↔ b4) turns "
               "onto itself about bimtec's line (drawn dashed). The swap and b1 ↔ b4, b2 ↔ b3 give the same "
               "polychora too, so each shape shows twice here, once in each chamber's half they exchange; the "
               "Oxitic map shows one of the two.",
               ] + OXITIC_COMMON + [chart, seeds]
    else:
        dom = [f"{g.capitalize()} has curved walls; its map is not built yet.", chart, seeds]
    mapped = [s for s in syms if s["key"] in d]
    rest = [s for s in syms if s["key"] not in d]
    return [
        {"title": "The domain", "items": dom},
        {"title": "Names and markers", "items": [
            "Shapes are named from the accepted lists (pages/contic_names.py, as on the Icoic and Contic Isogonals "
            "page); a shape found on several faces of the map is one row, its pieces counted under Where.",
            "Lightness shows dimension, as on the Symmetry Domain page: regions lightest, walls darker, lines darker "
            "still, points darkest.",
            "Every shape is marked by an example seed in each of its pieces: walls and lines at their most even seed "
            "(contic_atlas/optimize_seeds.py, toxitic_atlas/optimize_central.py) where that lies inside the shape, "
            "else its central seed or the uniform seed (equal β on its ringed nodes); regions at their central seed. "
            "Selecting a region in the key paints its extent.",
            "Boundaries are the shapes on the edges of a shape's pieces; separates lists the regions or walls a wall "
            "or line lies between."]},
        {"title": "Status", "status": True, "items": [
            "<b>Mapped:</b> " + ", ".join(f"{s['name']} {s['bracket']}" for s in mapped) + "."]
            + ([("<b>Next:</b> " + ", ".join(f"{s['name']} {s['bracket']}" for s in rest)
                 + " (curved walls: the exact pipeline of the A4 page).")] if rest else [])},
    ]


def notes_h4(g, d, syms):
    """The H4 page's notes."""
    chart = ("The chamber is drawn in the gnomonic chart of the 3-sphere at its centre: a seed s is shown where the ray "
             "through it meets the tangent space there, so the mirrors are the faces of a flat tetrahedron, every plane "
             "of β is a plane and great circles are straight lines. Each corner is marked by the β that is not zero "
             "there.")
    seeds = ("β are a seed's distances to the four H4 mirrors, scaled to sum to 1 (β1's corner is the 120-cell's "
             "vertex, hi; β4's the 600-cell's, ex). The seed is s = R⁻¹β, with R the generator's simple roots for H4, "
             "so it can be pasted into the generator's Coordinates mode.")
    exact = ("Exact: every shape here is a face of the chamber, on the mirrors β = 0, drawn with its exact corners. "
             "Each face is read at its centre (hyic_atlas/group.py) and checked against the symmetry: the fifteen faces "
             "read as the fifteen Wythoffian polychora, each once, with the vertex counts of the Hyic atlas, and every "
             "seed shown is read again and gives its own shape.")
    if g == "hyic":
        dom = ["Hyic symmetry [5,3,3] is the 120-cell's full symmetry group, order 14400: the H4 reflection group. Its "
               "chamber, the tetrahedron between four mirrors, is one fundamental domain.",
               "As a reflection group the polychoron is the same over each open face of the chamber: the fifteen "
               "Wythoffian polychora of the 120-cell family. The interior is gidpixhi; the faces grahi, prix, prahi "
               "and grix; the edges thi, srahi, sidpixhi, xhi, srix and tex; the corners hi, rahi, rox and ex.",
               exact, chart, seeds]
    elif g == "kihyic":
        dom = ["Kihyic symmetry [5,3,3]+ is the rotation half of hyic, order 7200. Its fundamental domain is two "
               "chambers, a chamber and its mirror image, so the chamber shown is half of one.",
               "On the chamber's faces a seed's rotation images are its hyic ones, so the faces carry hyic's "
               "Wythoffian polychora. Inside, every seed makes snixhi, the snub 600-120: 7200 vertices, 120 snids, "
               "600 snits, 720 pegyps, 1200 trigyps and 7200 irregular tets. It is chiral: the mirror chamber gives "
               "its mirror image.", exact, chart, seeds]
    elif g == "ixitic":
        un = d[g].get("unmeshed", []) if isinstance(d.get(g), dict) else []
        dom = ["Ixitic symmetry 5[3+,4,3+] = ±[I×T] is a rotation group of order 1440, inside H4 with index 10, so its "
               "domain is ten H4 chambers (sheets): sheet i is the chamber read under g_i⁻¹ (ixitic) g_i, and each "
               "mirror of a sheet is glued to the same mirror of another sheet. The ten chambers are placed as real chambers on "
               "the 3-sphere so that together they make one tetrahedron (of the glue graph's 8192 spanning trees, 86 "
               "give it, all the same tetrahedron): its corners are a β₁ corner (up) and three β₄ corners, its dihedral "
               "angles 36°, 36°, 60°, 60°, 108° and 120°. It is drawn in the gnomonic chart at its circumcentre; each of "
               "its four faces is made of chamber mirrors glued to those of other faces, and names them.",
               "Walls are curved over the golden field Q(√5): the map is exact (each sheet's curves, points and faces "
               "solved exactly, glued across the sheets and checked by the symmetry: every glued face reads the same "
               "shape from both sheets). Its surfaces passed a completeness check: 400 random points on each sheet, no "
               "sign cell reading two shapes.",
               "Every shape appears twice. Ixoic (order 2880, not inside H4) contains ixitic and carries this domain "
               "onto itself by its extra rotation, taking each polychoron to a congruent copy: region volumes come in "
               "swapped pairs, or are one volume the rotation turns onto itself. The checkbox for the cut shows the "
               "surface that halves the domain so that each polychoron is kept once (points nearer the domain's centre "
               "than their copy), drawn exactly: where the rotation acts on a piece of a sheet as one map T, the cut "
               "there is the plane x·c = (Tx)·c, met with the piece. Mirror images do not appear: ixitic and ixoic hold rotations only, and a reflection "
               "turns ±[I×T] into ±[T×I], another group.",
               "The checkbox for the ten H4 chambers draws each sheet's edges and its number.",
               "Seeds are the real points in the generator's ixitic (icosian form), to paste into its Coordinates mode; "
               "β are the seed's distances to its sheet's four mirrors, and each example names its sheet."]
        if un:
            dom.append(f"{len(un)} wall face{'s' if len(un) > 1 else ''} did not mesh and {'are' if len(un) > 1 else 'is'} "
                       "not drawn (sheet, face: " + ", ".join(f"{a_}, {b_}" for a_, b_, *_ in un) + ").")
    else:
        dom = [f"{g.capitalize()} has curved walls; its map is not built yet.", chart, seeds]
    mapped = [s for s in syms if s["key"] in d]
    rest = [s for s in syms if s["key"] not in d]
    return [
        {"title": "The domain", "items": dom},
        {"title": "Names and markers", "items": [
            "Shapes are named from the accepted list (pages/hyic_list.txt, as on the Hyic Isogonals page).",
            "Lightness shows dimension, as on the Symmetry Domain page: regions lightest, walls darker, lines darker "
            "still, points darkest.",
            "Every shape is marked by an example seed: walls, lines and points at their uniform seed (equal β on their "
            "ringed nodes: all edges equal), the region at its central seed (the Hyic atlas's deepest point). "
            "Selecting a region in the key paints its extent.",
            "Boundaries are the shapes on the edges of a shape; separates lists the regions or walls a wall or line "
            "lies between."]},
        {"title": "Status", "status": True, "items": [
            "<b>Mapped:</b> " + ", ".join(f"{s['name']} {s['bracket']}" for s in mapped) + "."]
            + ([("<b>Next:</b> " + ", ".join(f"{s['name']} {s['bracket']}" for s in rest)
                 + " (curved walls over ten sheets of the chamber: the exact pipeline of the F4 page).")] if rest else [])},
    ]


def outlines(d, tol=2.5e-3):
    """Each wall's and region's outline, for drawing when it is selected (as on the swirlprism page): the edges of its
    pieces (a wall's pieces; a region's outer walls and mirror patches), each labelled with the named line it lies along
    ("" where it is only where walls meet), chained into polylines. Edges along the chamber's own edges are left to the
    frame; a wall's edge shared by two of its own pieces (where another wall crosses it) is inside it, not drawn."""
    from collections import defaultdict
    from scipy.spatial import cKDTree
    dom = d["domain"]
    DV = np.asarray(dom["verts"], float)
    frame = [(DV[a], DV[b]) for a, b in dom["edges"]]

    def seg_dist(p, a, b):
        ab = b - a
        s = np.clip((p - a) @ ab / max(ab @ ab, 1e-30), 0, 1)
        return np.linalg.norm(p - (a + s * ab))
    on_frame = lambda p: min(seg_dist(p, a, b) for a, b in frame) < tol
    # (the named lines, densified, in one tree)
    LP, LI = [], []
    for s in d["lines"]:
        P = np.asarray(s["pts"], float)
        for a, b in zip(P, P[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / (tol / 2))))
            for m in range(n + 1):
                LP.append(a + (b - a) * m / n)
                LI.append(s["id"])
    tree = cKDTree(np.array(LP)) if LP else None

    def line_of(p, q):
        if tree is None:
            return ""
        got = None
        for x in (p, q, (p + q) / 2):
            ids = {LI[i] for i in tree.query_ball_point(x, tol)}
            got = ids if got is None else got & ids
            if not got:
                return ""
        return sorted(got)[0]

    def edges_of(meshes, drop_shared):
        cnt, at = defaultdict(int), {}
        for V, F in meshes:
            V = np.asarray(V, float)
            k = [tuple(np.round(v, 5)) for v in V]
            ec = defaultdict(int)
            for f in F:
                for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                    ec[(min(k[a], k[b]), max(k[a], k[b]))] += 1
            for e, c in ec.items():
                if c == 1:
                    cnt[e] += 1
                    at[e] = (np.array(e[0]), np.array(e[1]))
        out = []
        for e, c in cnt.items():
            if drop_shared and c > 1:
                continue
            p, q = at[e]
            if on_frame(p) and on_frame(q) and on_frame((p + q) / 2):
                continue
            out.append((line_of(p, q), e[0], e[1]))
        return out

    def chain(edges):
        by = defaultdict(list)
        for lab, a, b in edges:
            by[lab].append((a, b))
        res = []
        for lab, E in by.items():
            adj = defaultdict(list)
            for n, (a, b) in enumerate(E):
                adj[a].append(n)
                adj[b].append(n)
            used = set()
            order = sorted(range(len(E)), key=lambda n: min(len(adj[E[n][0]]), len(adj[E[n][1]])))
            for n in order:
                if n in used:
                    continue
                a, b = E[n]
                start = a if len(adj[a]) == 1 else b
                line, cur, m = [start], start, n
                while m is not None and m not in used:
                    used.add(m)
                    x, y = E[m]
                    cur = y if x == cur else x
                    line.append(cur)
                    m = next((k for k in adj[cur] if k not in used), None)
                res.append({"line": lab, "pts": [list(map(float, p)) for p in line]})
        return res
    out = {}
    by_wall = defaultdict(list)
    for w in d["walls"]:
        by_wall[w["id"]].append((w["verts"], w["faces"]))
    for wid, meshes in by_wall.items():
        out[wid] = chain(edges_of(meshes, True))
    for rid, sh in (d.get("shells") or {}).items():
        # (a wall's faces in the shell joined into one mesh: the seams between them are no edges of the region)
        joined = defaultdict(lambda: ([], []))
        for wi in sh.get("walls", []):
            w = d["walls"][wi]
            V, F = joined[w["id"]]
            o = len(V)
            V += w["verts"]
            F += [[a + o, b + o, c + o] for a, b, c in w["faces"]]
        meshes = list(joined.values())
        if sh.get("verts"):
            meshes.append((sh["verts"], sh["faces"]))
        out[rid] = chain(edges_of(meshes, False))
    return out


def compact(d, nd):
    """The map's drawing to nd decimals (the chart spans about 1, so 4 places is far below a pixel), each polyline
    thinned to points at least a pixel's tenth apart (its ends kept)."""
    gap = 3 * 10.0 ** -nd

    def rnd(v):
        return [round(x, nd) for x in v]

    def thin(P):
        if len(P) < 3:
            return [rnd(q) for q in P]
        out = [P[0]]
        for q in P[1:-1]:
            if max(abs(a - b) for a, b in zip(q, out[-1])) >= gap:
                out.append(q)
        out.append(P[-1])
        return [rnd(q) for q in out]

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "pts" and isinstance(v, list) and v and isinstance(v[0], list):
                    o[k] = thin(v)
                elif k == "verts" and isinstance(v, list) and v and isinstance(v[0], list):
                    o[k] = [rnd(q) for q in v]
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    for k in ("walls", "shells", "outlines", "lines", "edges"):
        walk(d.get(k))


def pack(d):
    """The map's meshes (walls, shells) packed: each mesh's points as 16-bit steps across the map's box and its
    triangles as 16- or 32-bit indices, both base64 (a point lands within 2e-5 of where it was, far below a pixel).
    The page unpacks them when the map is loaded (a4_template.html, unpackMap)."""
    import base64
    meshes = [w for w in d.get("walls", [])] + [sh for sh in d.get("shells", {}).values()]
    allv = [q for m in meshes for q in m.get("verts", [])]
    if not allv:
        return
    A = np.asarray(allv, float)
    lo, hi = A.min(0), A.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    for m in meshes:
        V = np.asarray(m.get("verts", []), float).reshape(-1, 3)
        F = np.asarray(m.get("faces", []), np.int64).reshape(-1, 3)
        q = np.round((V - lo) / span * 65535).astype("<u2")
        m["v"] = base64.b64encode(q.tobytes()).decode()
        wide = len(V) > 65535
        m["f"] = base64.b64encode(F.astype("<u4" if wide else "<u2").tobytes()).decode()
        if wide:
            m["f32"] = 1
        del m["verts"], m["faces"]
    d["packed"] = {"lo": [float(x) for x in lo], "span": [float(x) for x in span]}


UNIFORM_HOW = {"uniform": "uniform seed: all edges equal, every face regular, every cell uniform",
               "scaliform": "scaliform seed: all edges equal, some cells not uniform"}


def add_uniform(d, path, prefix, g, base=False):
    """The map's uniform and scaliform seeds (../uniform_seeds.py: <prefix>_uniform_<group>.json or
    <group>_uniform.json beside the map), added to its example seeds: one that falls on an example seed already
    there marks that seed, the others are seeds of their own (kind: uniform or scaliform). On the family's base
    (Wythoffian) symmetry the uniform seed is the shape's seed: it moves the shape's nearest example seed to it,
    with no square beside it."""
    here = os.path.dirname(path)
    src = next((p for p in (os.path.join(here, f"{prefix}_uniform_{g}.json"), os.path.join(here, f"{g}_uniform.json"))
                if os.path.exists(p)), None)
    if not src:
        return
    for u in json.load(open(src))["seeds"]:
        how = UNIFORM_HOW[u["kind"]] + (" (one point of a curve of them)" if u.get("family") else "")
        same = [e for e in d["examples"] if e["id"] == u["id"] and np.abs(np.subtract(e["q"], u["q"])).max() < 1e-5]
        mine = [e for e in d["examples"] if e["id"] == u["id"] and not e.get("kind")]
        if same:
            for e in same:
                e["how"] = how
        elif base and mine:
            e = min(mine, key=lambda e: np.abs(np.subtract(e["q"], u["q"])).max())
            e.update(q=u["q"], beta=u["beta"], seed=u["seed"], how=how)
            for t in d["types"]:                # (and its row in the key gives that seed)
                if t["id"] == u["id"] and t.get("seed") != u["seed"]:
                    t.update(seed=u["seed"], beta=u["beta"], example="uniform seed (all edges equal)")
        else:
            d["examples"].append({"id": u["id"], "q": u["q"], "beta": u["beta"], "seed": u["seed"],
                                  "kind": u["kind"], "how": how})


def main(fam="a4"):
    FAM = FAMILIES[fam]
    syms = FAM["symmetries"]
    maps, light, dark = {}, [], []
    if os.environ.get("PAGE_ONLY"):
        syms = [s for s in syms if s["key"] in os.environ["PAGE_ONLY"].split(",")]
    for s in syms:
        path = os.environ.get(f"MAP_{s['key'].upper()}") or (FAM["path"](s["key"]) if "path" in FAM else
                                                             os.path.join(FAM["dir"], f"{FAM['prefix']}_{s['key']}.json"))
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        g = s["key"]
        add_uniform(d, path, FAM.get("prefix", ""), g, base=g == FAM["symmetries"][0]["key"])
        for dim in [*DIM_N, "flat"]:
            members = [t for t in d["types"] if t["dim"] == dim]
            for k, t in enumerate(members):
                h = 25 + 360 * k / max(len(members), 1)
                t["color"] = f"--ty-{g}-{t['id']}"
                n = DIM_N[dim] if dim != "flat" else t.get("flatDim", 0)   # (a flat shape: its locus's lightness)
                light.append(f"--ty-{g}-{t['id']}: {_oklch_to_hex(*LIGHT[n], h)};")
                dark.append(f"--ty-{g}-{t['id']}: {_oklch_to_hex(*DARK[n], h)};")
        for k, f in enumerate(d["domain"]["faces"]):
            f["ids"] = [t["id"] for t in d["types"] if k in t.get("mirrors", [])]
        ch = s.get("chamber", FAM["chamber"])
        d.update(key=g, title=f"{FAM['title']} · {s['name']}",
                 eyebrow=f"{ch} · {s['name'].lower()} {s['bracket']} · order {d['order']}",
                 lede=f"A map of every isogonal polychoron the {s['name'].lower()} group {s['bracket']} produces from a "
                      f"single seed. Each point of the {ch} chamber is a seed; it is coloured by the polychoron its "
                      f"{d['order']} images make."
                      + (f" Choose another {ch} symmetry above to see its map on the same chamber." if len(syms) > 1
                         else ""),
                 domainChip=CHIPS.get(g) or s.get("chip", ""))
        if g in ("decaic", "contic"):
            half = lambda b: (F4M if fam == "f4" else M).chart(np.asarray(b, float))
            d["fold"] = {"axis": [M.r5(half([1, 0, 0, 1])), M.r5(half([0, 1, 1, 0]))],
                         "axisName": "the swap's axis β1 = β4, β2 = β3 (seeds here are fixed by the swap)",
                         "plane": [M.r5(half([1, 0, 0, 1])), M.r5(half([0, 1, 0, 0])), M.r5(half([0, 0, 1, 0]))]}
        if not d.get("outlines"):               # (the map's own, from its exact arcs, where it has them)
            d["outlines"] = outlines(d)
        elif g == "ixitic":                     # (its walls' and regions' outlines exact, from symmap.sheets)
            d["outlines"] = {**outlines(d), **d["outlines"]}
            d.pop("open_edges", None)
        if os.environ.get("PAGE_DIGITS"):       # (a smaller page: coordinates to fewer digits, polylines thinned)
            compact(d, int(os.environ["PAGE_DIGITS"]))
        if g in os.environ.get("PAGE_PACK", "").split(","):   # (meshes packed in binary: a much smaller page)
            pack(d)
        maps[g] = d
    ids = {g: {t["id"] for t in d["types"]} for g, d in maps.items()}
    names = {s["key"]: s["name"] for s in syms}
    for g, d in maps.items():                   # (the family's other symmetries whose maps have the same polychoron)
        d["notes"] = (notes(g, maps) if fam == "a4" else notes_prism(g, maps, syms) if fam == "prism" else notes_f4(g, maps, syms) if fam == "f4"
                      else notes_h4(g, maps, syms) if fam == "h4" else notes_b4d4(g, maps, syms))
        for t in d["types"]:
            t["shared"] = [names[h] for h in maps if h != g and t["id"] in ids[h]]
            sa = same_as(t["id"])               # (its name under the full symmetry, from the community's list)
            if sa and sa["id"] != t["id"]:
                t["same"] = sa
            fn = FORMAL.get(g, {}).get(t["id"])   # (its formal name, from pages/4D isogonals.txt: pages/formal_names.py)
            if fn:                              #  replaces the shape's own full name, in the same title case
                t["name"] = " ".join(w if w == "or" else w[:1].upper() + w[1:] for w in fn.split(" "))
    type_css = (f":root {{ {' '.join(light)} }}\n@media (prefers-color-scheme: dark) {{ :root:not([data-theme=\"light\"]) "
                f"{{ {' '.join(dark)} }} }}\n:root[data-theme=\"dark\"] {{ {' '.join(dark)} }}")
    out = os.environ.get("PAGE_OUT") or os.path.join(ROOT, "..", "assets", FAM["out"])
    for g in [x for x in os.environ.get("PAGE_SPLIT", "").split(",") if x in maps]:   # (a map in a file of its own,
        name = f"{FAM['prefix']}_{g}.data.json"                                         #  fetched when chosen)
        json.dump(maps[g], open(os.path.join(os.path.dirname(os.path.abspath(out)), name), "w"), separators=(",", ":"))
        maps[g] = {"src": name}
    data = {"symmetries": syms, "family": FAM["chamber"], "maps": maps}
    page = (open(os.path.join(HERE, "a4_template.html")).read().replace("__TITLE__", FAM["title"])
            .replace("__FAMILY__", FAM["chamber"])
            .replace("__TYPE_CSS__", type_css).replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))
    open(out, "w").write(page)
    summary = ", ".join(f"{g} {len(d['types'])} shapes" if 'types' in d else f"{g} (its own file)" for g, d in maps.items())
    print(f"{out}: {summary}, {len(page) // 1024} KB")


if __name__ == "__main__":
    for f_ in sys.argv[1:] or ["a4"]:
        main(f_)
