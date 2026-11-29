# Kicontic Name Corrections

*Kicontic [[3,4,3]]+ · names list of 2026-11-29*

The kicontic list follows the kidecaic names from before the change of 2026-11-16. This note explains that change,
shows that the kicontic and kidecaic shapes correspond one to one, and lists each row of the kicontic list that needs
fixing.

## What changed in the kidecaic names on 2026-11-16

- **Apybosid was not a shape.** It had been listed as region 22, with 3 degrees of variation. It turned out to be a
  single point of wall 15 (Epybosid), so it was removed.
- **The Pyramidic names moved down one letter** to close the gap. The name each wall had before the change now
  belongs to the wall listed after it. Ipybosid dropped out, and Apybosid became the name of a wall.
- **Ebybosid was a repeat.** Kidecaic wall 24 (Ebybosid, found by the crossing search) has the same arrangement key,
  surface, neighbouring regions and seed as wall 23 (Debybosid). It is the same polychoron found twice, and the
  repeat was removed.
- **Two of the list's columns were noted as off.** Gabybosid's edges at a vertex are 88,4^6,3^6, not the listed
  688,4^3,3^8. Gapybosid's and Thepybosid's are 56688,44,3^7, not 55668,44,3^7.

## Kicontic and kidecaic correspond one to one

Both symmetries have 55 shapes: 14 regions, 22 walls, 13 lines and 6 points. The pairs have the same kind and the same
edges at a vertex. The kicontic counts are 1152/120 = 9.6 times the kidecaic ones, so the per-vertex profile is the
same.

- **Regions, sawbosc, gawbosc and snoc:** each pairs with its kidecaic name (-sid becomes -sc; snoc pairs with snad).
- **Walls, lines and points on the mirrors:** each pairs with its contic name, for example sabipard with sabiparc,
  bimted with bimtec and deca with cont.
- **The 12 Pyramidic and Bipyramidic walls:** these come in 6 pairs that share a profile. Within a pair, each wall
  takes the name of its nearest kidecaic counterpart on the map.

| Edges at a vertex | Kidecaic (current) | Kicontic atlas walls | Kicontic names |
|---|---|---|---|
| 568,4^4,3^5 | Apybosid, Zepybosid | 02, 08 | Apybosc, Zepybosc |
| 5689,4^4,3^6 | Bepybosid, Hepybosid | 28, 23 | Bepybosc, Hepybosc |
| 56688,44,3^7 | Gapybosid, Thepybosid | 29, 31 | Gapybosc, Thepybosc |
| 78,4^5,3^5 | Depybosid, Epybosid | 03, 07 | Depybosc, Epybosc |
| 688,4^3,3^8 | Abybosid, Bebybosid | 27, 30 | Abybosc, Bebybosc |
| 88,4^6,3^6 | Debybosid, Gabybosid | 32, 24 | Debybosc, Gabybosc |

## Rows of the kicontic list to fix

The data in these rows is right. What's wrong is mostly the name on each row: every Pyramidic row carries the profile
of the kidecaic name one letter earlier. Rename the rows below, keeping their columns, except where a column change is
given.

| Row in the list | Its edges | Fix | Why |
|---|---|---|---|
| Apybosc | 78,4^5,3^5 | **Delete row** | This is the old Apybosid region 22, which is a point of a wall. Kicontic has no such region. |
| Bepybosc | 568,4^4,3^5 | Rename **Apybosc** | Has Apybosid's edges. |
| Gapybosc | 5689,4^4,3^6 | Rename **Bepybosc** | Has Bepybosid's edges. |
| Depybosc | 55668,44,3^7 | Rename **Gapybosc**; edges **56688,44,3^7** | Has Gapybosid's profile. Both kicontic walls with these cells have edges 5,6,6,8,8. |
| Epybosc | 78,4^5,3^5 | Rename **Depybosc** | Has Depybosid's edges. |
| Zepybosc | 78,4^5,3^5 | Rename **Epybosc** | Has Epybosid's edges. |
| Hepybosc | 568,4^4,3^5 | Rename **Zepybosc** | Has Zepybosid's edges. |
| Thepybosc | 5689,4^4,3^6 | Rename **Hepybosc** | Has Hepybosid's edges. |
| Ipybosc | 55668,44,3^7 | Rename **Thepybosc**; edges **56688,44,3^7** | Has Thepybosid's profile. There is no ninth Pyramidic shape. |
| Gabybosc | 688,4^3,3^8 | Edges **88,4^6,3^6** | The same error as on the decaic list. Its wall (atlas wall 24) has 88,4^6,3^6. |
| Ebybosc | 88,4^6,3^6 | **Delete row** | This is the kidecaic repeat of Debybosid. Kicontic has only two walls with this profile, Debybosc and Gabybosc. |

Abybosc, Bebybosc and Debybosc are right as listed.

## Other differences from the atlas

These rows don't match the cells or degrees the atlas reads at the shape's seed.

| Row | List says | Atlas finds |
|---|---|---|
| Gawbosc | 0 degrees | 1 degree: it is a line, as Gawbosid is (the decaic list notes the same). |
| Sigawbosc | includes 288 rhodows | No 288 orbit: 48 + 144 + 192 + 576 + 576 + 1152 = 2688 cells. |
| Petbosc | includes 288 rhodows | No 288 orbit: 48 + 144 + 192 + 576 + 1152 = 2112 cells. |
| Gigawbosc | 192 trips, 144 squigyps | 192 cells with 6 vertices and 8 faces (trigyps), and 144 with 8 vertices and 6 faces (square prisms, not squigyps). 2976 cells in all. |

## Iocontic

- The names match the atlas: sosbic, mosbic, gosbic, catosbic, petosbic and bipyosbic.
- **Bipyosbic:** its group column says Iodecaic; it should say Iocontic.
- **Mosbic:** its edges read `55556,43^6`; it should read `55556,4,3^6`.

## Not checked

The second profile column (the vertex figure's faces, such as `5,444,3^11`) wasn't recomputed here. In the renamed
rows it moves with the row, so it stays with the right shape. The cell totals of every Pyramidic and Bipyramidic row
match their walls: 3552 for 568 and 78, 4704 for 5689 and 56688, and 4128 for 688 and 88.

The names used in the atlas are in `a4_atlas/exactspec.py` (`NEW_NAMES`) and `pages/contic_names.py`.
