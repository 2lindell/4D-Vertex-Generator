# The polyhedral prism list: what needs fixing

Notes on the list of the 14 polyhedral prism symmetries (Dopic … Kitetapic), checked against the exact maps built
from it (`research/prism_atlas`, page preview `prism_domain.html`). For every row, the vertex count, the cell classes
and the kind (Monic = region, Dyadic = wall, Peppyric / Trippyric / Rectpyric / Squippyric = line) match what the maps
find. So no shape is wrong or missing, and no new shape turned up. What follows is the list's own bookkeeping.

## 1. Rows with columns out of place

These rows don't parse as written. In `pages/symmetry_list.txt` they are already corrected as shown.

| Row | As given | Should be |
|---|---|---|
| Pyripe | `Pyritic Icosahedron Prism · 24 · Pyripic` | `Pyritic Icosahedron Prism · Pyripic · 24`: the symmetry and the vertex count are swapped |
| Pysniccup | `Pyritosnubc Cube Prism · 48 · Pyripic` | `… · Pyripic · 48`: the same swap |
| Snitgyp | `Snub Tetrahedral Gyroprism · 24 · 24` | `… · Protetapic · 24`: the symmetry column holds the vertex count |

## 2. Subsymmetries the maps find but the list doesn't give

The last column lists the subsymmetries a shape also has. Checked against the maps:

- **Sircope should list Pyrapic.** Under Pyrapic, a seed on the mirror x₂ = x₃ makes Sircope as a wall of its own
  (the alterprism's two pysnics line up there and it becomes a prism). Sircope lists Kicupic, Procupic and Pyripic
  only.
- **Pyripe appears under Kitetapic.** On the plane x₃ = 0 inside the [3,3,2] chamber, Kitetapic's two snub
  tetrahedra line up and the polytope is Pyripe, a wall between Snita's two pieces. Pyripe's last column holds "Ipe"
  (its name under full symmetry), so the list has no place to say this. It needs a way to give both: a second column
  for a subsymmetric shape's own subsymmetries, or "Ipe; Kitetapic".
- **Ipe should then list Kitetapic too.** Ipe lists Pyripic and Protepic because the regular icosahedral prism is a
  special Pyripe and a special Snittip. By the same logic, it is a special case of Kitetapic's Pyripe.
- **Pikap should list Protetapic.** Pikap lists Kitepic because Snittap is a Pikap (Snittap's last column says so).
  Snitgyp's last column also says Pikap, so Pikap is Protetapic-isogonal as well.
- **Cupe, Ratettip, Rateta and Tetap have no subsymmetries listed**, because their last column holds a full-symmetry
  name (Tes, Cope, Cope, Hex). On the maps they appear under:
  - Cupe: Procupic, Kicupic, Pyripic and Pyrapic, as a line;
  - Ratettip: Protepic and Kitepic, as a wall;
  - Rateta: Protetapic and Kitetapic, as a wall;
  - Tetap: Protetapic and Kitetapic, as a line.

  Cupe is the clearest case: Ope and Cope list every symmetry they appear under, and Cupe lists none. Same fix as
  for Pyripe.

The others agree with the maps: Ope, Cope, Ticcup, Tope, Tiddip, Tipe, Sriddip, Iddip, Dope, Tepe, Tuttip and Tutcup.
The duoprism subsymmetries in Ope's and Tepe's columns (3-appippic, 3-proprismippic, 2-appippic, 2-kiprismippic) are
outside these maps and were not checked.

## 3. Names spelled two ways

- **Tetappic / Tetapic**: the header is Tetappic, but the rows Tetap, Tutcup, Rateta and Grateta give their
  symmetry as Tetapic.
- **Protetapic / Protetappic, Kitetapic / Kitetappic**: the headers have one p. Ope's and Cope's columns spell them
  with two (Protetappic, Kitetappic), so a program reading the list can't match them.

Pick one spelling for each and use it everywhere. The page uses the headers' spellings: Tetappic, Protetapic and
Kitetapic.

## 4. Brackets

| Symmetry | As given | Note |
|---|---|---|
| Prodopic | `[[5,3+,2]` | Unbalanced. The group is I × {1, z}, the rotations of the icosahedron times the prism mirror; the page writes `[[5,3]+,2]`. |
| Procupic | `[[4,3],2+]` | Doesn't match Prodopic's form for the same kind of group (O × {1, z}); the page writes `[[4,3]+,2]`. Please check which is intended. |
| Pyrapic | `[4,[3,2]+]` | The page writes `[4,(3,2)+]`. Please confirm. |

## 5. Typos and smaller points

- Pysniccup: "Pyritosnubc Cube Prism" should read "Pyritosnub Cube Prism".
- Snittip: "Snub Tetrahedral prism" should read "Snub Tetrahedral Prism".
- Sniccup's cells: "24 skewwedges"; Sniddip, Pysna and Snittip have "skewedges". Use one spelling.
- Tuttip's cells: "4 trips, 4 ditrips" share one column, where other rows use one column per class or "4+4".

## How this was checked

Each symmetry was built as a group of 4×4 matrices and mapped exactly with the symmap package
(`research/DOMAIN_VIEWER_GUIDE.md`):
- Every shape was read at the main symmetry's uniform points and across its whole chamber.
- Every shape was matched to the list by its vertices and cell classes.
- The groups were checked element by element against the generator's, and every example seed gives its shape there.
