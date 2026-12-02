# Oxitic: the map from the symmetry (no calculation)

Oxitic [[3+,4,3+]], order 576. Its normaliser is kicontic, not [[3,4,3]], so a seed and its mirror image give
different polychora: the shape space is **two half-chambers** (b1 ≥ b4), sheet **ox** (oxitic orbits) and sheet **oxb**
(their mirror images), glued along the chamber's mirror faces b_k = 0, which are no walls. The fold b1 = b4 is the swap
(oxitic holds it). Source: toxitic_atlas/toxitic_shapes.json, toxitic_shapes.md, structure_ox.json.

## Totals

| kind | shapes | on ox only | on oxb only | on both |
|---|---|---|---|---|
| point | 4 | 0 | 0 | 4 |
| line | 8 | 5 | 0 | 3 |
| wall | 32 | 21 | 1 | 10 |
| region | 19 | 16 | 2 | 1 |

Total 63 shapes.

**Correction from the exact equations (2026-12-01):** three of the atlas's walls are curves in a mirror, so the map has
**29 walls and 11 lines** (30 walls with depyosbitac, found later on the exact 3-sphere map between regions 18 and 19). Each lies on a mirror and on one more equation, with a mirror wall on each side:

| shape | mirror | its equations restricted to the mirror | between |
|---|---|---|---|
| tetabertetic | b4 = 0 | all 12 share the line b1 + (1 − √2/2)(b2 − b3) = 0 | gabertetic, sabertetic |
| totabertetic | b4 = 0 | its one quadric is stitosbetic's: stitosbetic's surface meeting the mirror | mabertetic, sabertetic |
| tatbitutic | b2 = 0 | all 5 share one conic | gabtutic, sabtutic |

The atlas found them in its survey of the mirror faces and counted them as walls there.

## 1. Points: the chamber's corners (the base F4 points, where the symmetry fixes more)

The half-chamber's corners: (1,0,0,0), (0,1,0,0) and (0,0,1,0) (one shape, bamic), (1,0,0,1) on the fold, (0,1,1,0) on
the fold. All lie on mirrors, so both sheets share them.

| point | vertices | where |
|---|---|---|
| bicont | 48 | point (1,0,0,0) |
| spic | 144 | point (1,0,0,1) |
| bamic | 192 | point (0,0,1,0), point (0,1,0,0) |
| cont | 288 | point (0,1,1,0) |

## 2. Lines: the chamber's edges and the fold line (base F4), then the lines where walls cross

| line | vertices | where | sheets |
|---|---|---|---|
| bitac | 192 | line b3 = b4 = 0 | ox, oxb |
| bipec | 288 | line b2 = b3 = 0 | ox, oxb |
| sebtic | 288 | line b1 = b4, b2 = b3 | ox |
| bimtec | 576 | line b1 = b4 = 0 | ox, oxb |
| (unnamed line b771df) | 576 | ox where the walls b2 = b3 and a quadric cross (reported by the commun | ox |
| (unnamed line a40436) | 576 | ox found where walls cross (crossing_search.py) | ox |
| (unnamed line a02e13) | 576 | ox found where walls cross (crossing_search.py) | ox |
| (unnamed line 9f3d3a) | 576 | ox found where walls cross (crossing_search.py) | ox |

## 3. Walls: between the lines

| wall | vertices | cells | where | sheets |
|---|---|---|---|---|
| tetabertetic | 576 | 336 | face b4 = 0, line b2 = b4 = 0 | ox, oxb |
| totabertetic | 576 | 384 | face b4 = 0, line b2 = b4 = 0 | ox, oxb |
| tatbitutic | 576 | 672 | face b2 = 0, face b3 = 0, line b1 = b4, b2 = 0, line b1 = b4, b3 = 0 | ox, oxb |
| snoc_oxitic | 576 | 816 | on b1 - sqrt(2)*b2/2 + b2 - b3 + sqrt(2)*b3/2 - b4…; face b2 = 0 | ox |
| sabertetic | 576 | 864 | face b4 = 0, line b2 = b4 = 0 | ox, oxb |
| (unnamed wall b86bc6) | 576 | 1008 | on b2 - b3… | ox |
| gabertetic | 576 | 1056 | face b4 = 0, line b2 = b4 = 0 | ox, oxb |
| sabtutic | 576 | 1152 | face b2 = 0, face b3 = 0, line b1 = b4, b2 = 0, line b1 = b4, b3 = 0 | ox, oxb |
| stitosbetic | 576 | 1248 | on b1**2 - sqrt(2)*b1*b2 + b1*b2 - 2*b1*b3 - b1*b4 + b2**2 - b2…; on b1*b3 - sqrt(2)*b1*b4/2 + b1*b4 - sqrt(2)*b2*b3/2 + b2*b3 - …; face b2 = 0; face b2 = 0, fold b1 = b4 | ox, oxb |
| mabertetic | 576 | 1248 | face b4 = 0, line b2 = b4 = 0 | ox, oxb |
| (unnamed wall d43bc4) | 576 | 1728 | on b1*b2 + sqrt(2)*b1*b3/2 - sqrt(2)*b2*b4/2 - b3*b4… | ox |
| (unnamed wall 0f3812) | 576 | 1728 | on b1*b3 - sqrt(2)*b2*b4 + b2*b4 - 2*b3*b4 + sqrt(2)*b3*b4… | ox |
| mitatosbitac | 576 | 1824 | on b1**2 - sqrt(2)*b1*b2 + b1*b2 - 2*b1*b3 - b1*b4 + b2**2 - b2… | ox |
| gywosbitic | 576 | 1968 | on b2 - b3… | ox |
| (unnamed wall ead1cb) | 576 | 2112 | on b1*b3 - sqrt(2)*b1*b4/2 + b1*b4 - sqrt(2)*b2*b3/2 + b2*b3 - … | ox |
| awosbitac | 576 | 2112 | on b1*b3 - b2*b4… | ox |
| (unnamed wall 49bf2e) | 576 | 2112 | on b1*b3 - sqrt(2)*b1*b4/2 + b1*b4 - sqrt(2)*b2*b3/2 + b2*b3 - …; fold b1 = b4 | ox |
| gabtutic | 576 | 2112 | face b2 = 0, face b3 = 0, line b1 = b4, b2 = 0, line b1 = b4, b3 = 0 | ox, oxb |
| gosbitic | 576 | 2112 | face b2 = 0 | ox, oxb |
| (unnamed wall 64e209) | 576 | 2112 | on b1**2*b2*b3 - sqrt(2)*b1**2*b2*b4/2 + b1**2*b2*b4/2 + sqrt(2…; fold b1 = b4 | oxb |
| (unnamed wall e86435) | 576 | 2400 | on b1**2 - sqrt(2)*b1*b2 + b1*b2 + b1*b3 + 2*sqrt(2)*b1*b3 - b1… | ox |
| (unnamed wall bc46a0) | 576 | 2400 | on b1*b3 - sqrt(2)*b1*b4/2 - sqrt(2)*b2*b3/2 + b2*b3 + sqrt(2)*… | ox |
| depyosbitac (Delta Pyramidic Omnisnub Bitetrahedral 48; added 2026-12-02, not in the atlas) | 576 | 3264 | on bc46a0's quadric, between regions 18 and 19 (found on the exact 3-sphere map) | ox |
| (unnamed wall dc7e7a) | 576 | 2688 | on b1**2*b2*b3 - sqrt(2)*b1**2*b2*b4/2 + b1**2*b2*b4/2 + sqrt(2… | ox |
| (unnamed wall c3f240) | 576 | 2688 | on b1**2*b2*b3 - sqrt(2)*b1**2*b2*b4/2 + b1**2*b2*b4/2 + sqrt(2…; fold b1 = b4 | ox |
| (unnamed wall 9d5f2a) | 576 | 2688 | on b1*b3 - sqrt(2)*b2*b4 + b2*b4 - 2*b3*b4 + sqrt(2)*b3*b4… | ox |
| otosbitac | 576 | 2688 | on b1*b3 - sqrt(2)*b2*b4 + b2*b4 - 2*b3*b4 + sqrt(2)*b3*b4… | ox |
| (unnamed wall b723ef) | 576 | 2688 | on b1*b2 + sqrt(2)*b1*b3/2 - sqrt(2)*b2*b4/2 - b3*b4… | ox |
| (unnamed wall d2cbba) | 576 | 2688 | ox found where walls cross (crossing_search.py) | ox |
| (unnamed wall 5a2322) | 576 | 2688 | ox found where walls cross (crossing_search.py) | ox |
| (unnamed wall bb055e) | 576 | 2976 | on b1*b2 + sqrt(2)*b1*b3/2 - b1*b4/2 + sqrt(2)*b1*b4/2 - sqrt(2… | ox |
| (unnamed wall 0eb4d0) | 576 | 2976 | on b1**2 - sqrt(2)*b1*b2 + b1*b2 - b1*b3 + sqrt(2)*b1*b3 - b1*b…; fold b1 = b4 | ox |
| (unnamed wall b8c25a) | 576 | 2976 | ox found where walls cross (crossing_search.py) | ox |

## 4. Regions: between the walls

| region | cells | where | sheets |
|---|---|---|---|
| sosbitic | 1728 | inside the chamber (map); face b2 = 0; face b2 = 0, fold b1 = b4 | ox, oxb |
| gitatosbitac_or_mosbitic_1 | 2304 | inside the chamber (map) | ox |
| gitatosbitac_or_mosbitic_2 | 2304 | inside the chamber (map) | ox |
| gitatosbitac_or_mosbitic_3 | 2304 | inside the chamber (map); fold b1 = b4 | ox |
| sidwosbitac | 2688 | inside the chamber (map) | ox |
| (unnamed region 22386f) | 2688 | inside the chamber (map); fold b1 = b4 | oxb |
| (unnamed region a54766) | 3168 | inside the chamber (map) | ox |
| (unnamed region 0e9339) | 3264 | inside the chamber (map); fold b1 = b4 | ox |
| medwosbitac | 3264 | inside the chamber (map) | ox |
| (unnamed region 25be69) | 3264 | inside the chamber (map) | ox |
| (unnamed region 4546bb) | 3264 | inside the chamber (map); fold b1 = b4 | oxb |
| gidwosbitac | 3552 | inside the chamber (map) | ox |
| (unnamed region 2a7c00) | 3840 | inside the chamber (map) | ox |
| (unnamed region dfc583) | 3840 | inside the chamber (map) | ox |
| (unnamed region 63f47e) | 3840 | inside the chamber (map); fold b1 = b4 | ox |
| gadwosbitac | 3840 | inside the chamber (map); fold b1 = b4 | ox |
| (unnamed region 58e252) | 3840 | inside the chamber (survey) | ox |
| (unnamed region a4b56b) | 4128 | inside the chamber (survey) | ox |
| (unnamed region 1f09ce) | 4128 | inside the chamber (survey) | ox |

## What the calculation must reproduce

- The domain: the two half-chambers, not four chambers. Every shape above once per sheet it lies on (and its pieces).
- Exactly these 4 points at the corners, 11 lines (4 along the chamber's edges and the fold line, 4 where walls cross,
  3 in the mirrors), 30 walls (29 and depyosbitac, which the atlas missed) and 19 regions; nothing more. A shape the calculation finds that is not here, or one here it does not find,
  is reported, not patched.
- Which lines bound which walls, and which walls bound which regions, is not recorded by the atlas reliably (its map's
  wall sides are read on a grid); it comes out of the calculation, checked against the counts above.
