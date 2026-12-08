"""A symmetry's definition: everything the pipeline needs to know of it, in one place.

A definition lives in symmap/symmetries/<name>.py as ``SYMMETRY = Symmetry(...)``. The pipeline's steps (../a4_atlas:
a4_curves, a4_arcs, a4_exactmap, a4_outerloops; symmap.sphere; the viewer and page builders) never test a symmetry's
name: whatever differs between symmetries is a field here.

The domain is always one tetrahedron with coordinates b1..b4 >= 0 summing to 1, whose faces b_k = 0 are surfaces 0..3
(GUIDE section 0). A symmetry whose fundamental domain is several chambers that do not make one tetrahedron is given
as sheets: each sheet a tetrahedron of its own, the sheets glued along their faces by ``glue``.

Fields
  name        the symmetry's name (ixitic), used in file names: <out_dir>/<name>_exact.json, ...
  family      the page family (a4, f4, h4): which domain page shows it
  field       "Q", or "sqrt2", "sqrt5", ...: the square root the surfaces' coefficients need
  sheets      the exact pipeline's group names, one per sheet (["ixitic0", ..., "ixitic9"]; one sheet: [name])
  glue        {(sheet index, face k): (sheet index j, face k2, A or None)}: the point y on face k of sheet i is the
              point A y (b coordinates; None: y itself) on face k2 of sheet j, approached from inside sheet j. A face
              of the domain with no entry is the boundary of the map (a mirror of the group itself)
  out_dir     where the sphere step's results go (the exact steps' files go where datapath puts them)
  legacy_spec True: the sheets' specs are exactspec's own (a symmetry built before this package); False: built by
              symmap.spec from the fields below
  surfaces    sheet index -> the walls' surfaces as polynomial texts in b1..b4 (sqrt(d) allowed); the domain's four
              faces are added first
  classify    sheet index -> function(points in b, tol) -> each point's shape key (None where the hull test fails)
  M           beta = M b: the domain's coordinates to the chamber's betas (identity for a single chamber)
  perm, syms  the domain's symmetries as permutations of b (perm: the swap; None: none), for the curves and checks
  tags        per surface, the chambers of the domain it matters in (None: everywhere)
  shapes      function() -> the atlas's shapes: [{"name", "key", "kind", "seed" (beta), "sheet"}]
  group       () -> a symmap.polytope.Group (the group's exact elements and the seed map x = W b), for a symmetry
              whose surfaces and classifier the package finds itself (`python -m symmap <name> surfaces`)
  seed_points () -> [(b, label)]: the points markers are put at where one lies in a shape's piece: the uniform points
              of the main symmetry drawn on the same chamber (its Wythoffian seeds, equal beta on the ringed mirrors),
              the same for every symmetry on that chamber (GUIDE 3.5); seed_points_name: that symmetry's name
  generator   the generator's name for the group (named_symmetry), when it has it
  seed_basis  the orthogonal map from the domain's coordinates x to the generator's basis for that group: the page's
              seeds are given there, so they paste into its Coordinates mode (None: x itself)
  viewer      how the viewer map is built: "f4_curved" (domain maps of one tetrahedron), "a4" (a4_map / a4_snub),
              "sheets" (symmap.view, for glued sheets)
"""
from __future__ import annotations

import importlib
import os
import pkgutil
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Callable

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)


@dataclass
class Symmetry:
    name: str
    family: str
    field: str = "Q"
    sheets: list = None
    glue: dict = dc_field(default_factory=dict)
    out_dir: str = None
    legacy_spec: bool = False
    surfaces: Callable = None
    classify: Callable = None
    M: list = None
    perm: list = None
    syms: list = None
    tags: list = None
    shapes: Callable = None
    viewer: str = "sheets"
    notes: str = ""
    group: Callable = None
    generator: str = None
    seed_points: Callable = None
    seed_points_name: str = None
    seed_basis: list = None

    def __post_init__(self):
        if not self.sheets:
            self.sheets = [self.name]
        if self.out_dir is None:
            self.out_dir = os.path.join(RESEARCH, f"{self.family}_atlas", "exact")

    @property
    def d(self):
        """The field: None for Q, the square root's square for Q(sqrt d) (2 for sqrt2), or the field itself
        (symmap.field) for more than one root ("sqrt2,sqrt5")."""
        if self.field == "Q":
            return None
        if "," in self.field:
            from .field import field
            return field(self.field)
        return int(self.field.replace("sqrt", ""))

    def out(self, what, ext="json"):
        return os.path.join(self.out_dir, f"{self.name}_{what}.{ext}")

    def check(self):
        """The definition's own consistency: every glue entry's partner glues back (the gluing is an involution on
        faces), and every sheet index is in range."""
        bad = []
        n = len(self.sheets)
        for (i, k), (j, k2, _A) in self.glue.items():
            if not (0 <= i < n and 0 <= j < n and 0 <= k < 4 and 0 <= k2 < 4):
                bad.append(f"glue entry {(i, k)} -> {(j, k2)} out of range")
                continue
            back = self.glue.get((j, k2))
            if back is None or (back[0], back[1]) != (i, k):
                bad.append(f"face {k} of sheet {i} is glued to face {k2} of sheet {j}, which is not glued back")
        return bad


def names():
    """The symmetries defined in symmap/symmetries (a definition that fails to load is reported and left out, so one
    broken definition never stops the steps of another symmetry)."""
    out = []
    for m in pkgutil.iter_modules([os.path.join(HERE, "symmetries")]):
        if m.name.startswith("_"):
            continue
        try:
            load(m.name)
        except Exception as e:          # noqa: BLE001
            import sys
            print(f"symmap: the definition {m.name} does not load: {e!r}", file=sys.stderr)
            continue
        out.append(m.name)
    return out


_LOADED = {}


def load(name) -> Symmetry:
    if name not in _LOADED:
        _LOADED[name] = importlib.import_module(f"symmap.symmetries.{name}").SYMMETRY
    return _LOADED[name]


def owner(group):
    """The definition one of whose sheets is the exact pipeline's group `group`, and the sheet's index; else
    (None, None)."""
    for n in names():
        S = load(n)
        if group in S.sheets:
            return S, S.sheets.index(group)
    return None, None
