# Building a symmetry-domain viewer page

How to build the Symmetry Domain viewer (the A4, B4/D4, F4 and H4 domain pages) for a new symmetry. It records the
pipeline as it stands and every mistake made on the way, so none is made twice. The order matters: **the exact map
on the 3-sphere comes first, and it is checked; meshing and drawing come after, and they only draw what the exact map
already says.** Nothing on the page is decided by sampling, by a grid, or by how a mesh happens to look.

## The package: `research/symmap/`

Every step is run through one package, for any symmetry. A symmetry is defined once, in
`research/symmap/symmetries/<name>.py` (copy `_template.py`; `definition.py` lists every field):

- the field (Q, Q(√2), Q(√5), ...);
- its sheets, one exact-pipeline group name per tetrahedron, and the glue table joining their faces;
- the walls' surfaces, the domain map `beta = M b` and the domain's symmetries;
- how a point is read (its classifier), the atlas's shapes, the data folder, and the kind of viewer.

Nothing in the pipeline tests a symmetry's name: whatever differs between symmetries is a field of the definition.
The shared exact steps (`a4_atlas`) find a defined symmetry's spec and files through two hooks (`symmap/hooks.py`,
asked first by `exactspec.get` and `datapath.DP`). Symmetries built before the package are unchanged by them.

Run from `research/`:

```bash
python -m symmap list                        # the symmetries defined
python -m symmap <name> check                # the definition's glue table: every face glued back
python -m symmap <name> surfaces             # §1.1 from the group itself: candidate walls, and the completeness check
python -m symmap <name> status               # each sheet's exact steps, and curve pairs done
python -m symmap <name> exact [sheets]       # §1.2-1.5: curves, arcs, faces per sheet; resumable
python -m symmap <name> sphere [sheets]      # §1.6-1.7: pieces, readings, walls, regions, gluing, checks
python -m symmap <name> lines | points       # §1.6: the line and point shapes
python -m symmap <name> kinds                # each shape's kind on the map, against the atlas's
python -m symmap <name> view                 # §2-3: the viewer map
python -m symmap <name> page                 # §5: the family's domain page, copied to docs
python -m symmap <name> all [sheets]         # exact, sphere, lines, points and kinds in turn
```

| Module | What it does | Guide |
|---|---|---|
| `definition.py` | `Symmetry`, `load`, `owner`, the glue-table check | §0 |
| `polytope.py` | any group's classifier (orbit, hull, arrangement key: the same keys as the hyic and contic atlases); the walls' candidate surfaces from the group, exactly; the sign-cell completeness check | §1.1 |
| `spec.py` | each sheet's spec; factoring over Q or Q(√d) by Singular, checked by multiplying back | §1.1 |
| `hooks.py` | answers `exactspec.get` and `datapath.DP` for defined symmetries | §1.1 |
| `steps.py` | curves, arcs and faces per sheet, each as its own process, with logs in `<out_dir>/logs`; skips what is done | §1.2-1.5 |
| `sphere.py` | pieces by sign, readings, walls, regions, gluing by the glue table (any point map), checks, lines, points, kinds | §1.6-1.7 |
| `single.py` | the viewer map of a one-tetrahedron domain from the package's own exact map (`viewer = "single"`) | §2-3 |
| `sheets.py` | the viewer map of glued sheets (`viewer = "sheets"`, ixitic): the sheets arranged as one tetrahedron, exact outlines, overlays (the sheets' chambers, the exact halving cut) | §2-3, §3.0 |
| `view.py` | the viewer map, by the definition's `viewer`; the page | §2-3, §5 |

What is still in the older scripts:

- **The viewer for one tetrahedron** is `symmap/single.py` (`viewer = "single"`), first used for the polyhedral
  prism symmetries (`symmetries/_polyprism.py`, page `assets/prism_domain.html`). A symmetry with a `group` in its
  definition needs nothing else: the package finds its surfaces and classifier itself.
- **The viewer for glued sheets** is `symmap/sheets.py` (`viewer = "sheets"`), first used for ixitic (ten H4
  chambers, the H4 page). §3.0 says how its domain is chosen. The F4 maps use `f4_atlas/f4_curved.py` and the A4
  maps `a4_atlas/a4_map.py` and `a4_snub.py`.
- **The A4 and F4 maps were read with older steps** of the same method: `a4_walls.py` / `a4_seedsolve.py` for
  kidecaic and iodecaic, `f4_signmap.py` / `f4_sphere.py` / `f4_atlasdb.py` for oxitic. They are not defined in
  the package; their pages are built as before.

Ixitic is the first symmetry defined in the package (`symmetries/ixitic.py`). `h4_atlas/ixitic_exact.py` now only
calls `symmap.sphere`, and the package gave exactly the earlier results on the nine finished sheets: the same region
volumes, walls, lines, points and checks.

The rest of the code lives in `research/a4_atlas/` (the shared exact steps and the page builder), `research/f4_atlas/`
(single-domain viewer maps, `f4_curved.py`) and `research/swirlprism_atlas/` (where the method was first worked out:
`DOMAIN_PLAN.md`, `domain_view.py`). Each script's docstring says what it reads and writes.

---

## 0. Before any computation: the conceptual map

1. **Count what the symmetry must have.** From the group and its subgroups, work out the shapes there must be and
   how many vertices each has. A shape's kind follows from the number of free parameters of its seed: region (3),
   wall (2), line (1), point (0). The base group's own elements (the Wythoffian faces of the chamber for a mirror
   subgroup, the shapes of the larger symmetry on its mirrors) are always there; add those first.
2. **Sketch the map from the symmetry alone.** Points where the symmetry elements meet, then the lines and curves
   between them, then the walls between those, then the regions. No numbers are needed. The calculations must then
   reproduce this map. A count that disagrees means the computation is wrong, not the sketch.
3. **Choose the domain.**
   - It is one cohesive cell, a single tetrahedron of coordinates `b1..b4 >= 0`, summing to 1. Never two pieces side
     by side.
   - Where the fundamental domain needs more than one chamber, use a larger tetrahedron that holds all of it. Oxitic
     uses `T = C u r1 C u r4 C u r1 r4 C`, with `b = (beta2, beta1 + beta2, beta3, beta3 + beta4)`; see `exactspec.py`.
   - Chiral pairs do not both need to be in it, so a smaller domain is fine.
   - **A normal subgroup of a reflection group F is drawn on F's chamber.** Seeds that F maps to each other then
     give congruent polytopes (the same one turned, or its mirror image), so the chamber holds every shape once and
     needs no gluing; every face is a mirror of F. The A4 page does this for kipennic, and the prism page for all 14
     polyhedral prism groups, each on its base's chamber ([5,3,2], [4,3,2] or [3,3,2]). A group that a larger
     group also maps to itself shows each shape more than once (the [3,3,2] groups, mirrored in Oh's plane x3 = 0).
     Draw it on its own base's chamber all the same, and say so on the page. Check that the
     group is normal in F before relying on it.
   - Prefer a domain that keeps each shape in as few pieces as possible. Tatbitutic falling into three pieces was a
     sign of a poor choice.
   - The 3-sphere map holds everything whichever domain is chosen. The domain only decides which copy of each piece
     is drawn.
4. **Where the group is not inside a chamber's group** (ixitic: index 10 in H4), the domain is several chambers, each
   a *sheet*. Sheet i is the chamber C under `g_i^-1 E g_i`, and the sheets are glued along their mirrors by a fixed
   table: mirror k of sheet i is glued to sheet `sigma[k][i]` at the same point
   (`hyic_atlas/ixitic_sheet_glue.json`). Every `sigma_k` is a fixed-point-free involution: check that first.
5. **Get the seeds' coordinates right.** A seed is `beta`, the distances to the mirrors. The generator's Coordinates
   mode takes `s = R^-1 beta`, with R the simple roots of the generator's chamber. Every example seed is pasted back
   into the generator and must give its shape's vertex and cell counts (`f4_atlas/check_seeds.py`). **Never change a
   seed without the user's confirmation.**

---

## 1. The exact map (no drawing yet)

Everything here is exact: computer algebra (Singular) over the right field, with points solved to 30 digits. No probe
votes, no grids, no "nearest shape". The steps are shared (`a4_atlas`); `datapath.DP` puts each symmetry's files next
to its family's atlas.

### 1.1 Surfaces (`exactspec.py`)

- The walls' surfaces in the domain's `b` coordinates, the four domain faces first (`b_k = 0`), the field, the swap or
  other symmetries of the domain, and how a point is classified.
- Fields: A4 over Q, F4 over Q(√2), H4 over Q(√5). Singular gets the root as an extra variable `s` with `s^2 - 2`
  (or `s^2 - 5`) in every ideal, and only the right sign of `s` is kept.
- **Clear denominators before handing polynomials to Singular.** It silently dropped surfaces written as `^3/2`, and it
  rejects `b^2*s/2`. Errors from Singular must raise, never pass silently.
- **Factor over the extension field with Singular, not sympy.** Use `factorize` in `ring (0,s)` with `minpoly s^2-5`.
  Sympy hung for hours on one H4 sheet. Check every factorisation by multiplying the factors back and comparing
  exactly, with `Poly(..., extension=sqrt5)` and one leading coefficient (`exactspec.factor_q5`).
- Merge duplicate surfaces: sympy's `cancel` with √2 left equal surfaces looking different (`same_surface`).
- Add the swap images of the surfaces, or the swap check fails for lack of them (kicontic).
- **Count multiplicities when checking a factorisation.** `spec.factor` once multiplied each factor back only once, so
  `b1^2 b3 b4` failed its own check. Singular's `factorize(f)` (not `factorize(f, 1)`) gives the multiplicities.
- **A new symmetry's surfaces from its group** (`python -m symmap <name> surfaces`, `polytope.py`): at sample seeds,
  for every pair of neighbouring cells of the hull (one at vertex 0), the determinant of five orbit points saying
  the two lie in one hyperplane, as a polynomial in b, factored exactly. Keep a factor that changes sign in the
  domain. Then check at hundreds more seeds, near the faces too, that each sign cell reads one shape; a cell with two
  shapes means a surface is missing. A candidate can cross the domain without being a wall (prodopic, kidopic): the
  exact steps find that, so keep it rather than guess.
- **Close a sheeted symmetry's surface lists under its glue, before the exact steps.** Each sheet's list, found
  from sample seeds, can miss walls that the next sheet has: ixoic's lists did, and it showed only after a day of
  exact runs, at the gluing (§1.7: 153 glued faces reading another shape across a mirror, and 642 wall curves on a
  chamber mirror of one sheet with no curve of the glued sheet through them). Where the glue across mirror k is the
  identity, sheet j's group is R_k (sheet i's group) R_k, with R_k the simple reflection in these coordinates (check
  this), so every wall of sheet i meeting mirror k is also a wall of sheet j as f_i,m(R_k b). Add exactly those
  missing from sheet j: carry across only the surfaces whose wall curves on the mirror have no partner, and
  deduplicate against sheet j's list (ixoic: 88 surfaces over the ten sheets, recorded with where each came from in
  `h4_atlas/exact/ixoic_mirror_closure.json`). A blind closure (every surface of every sheet across every mirror,
  repeated until nothing changes) grew to thousands of surfaces. Compose the polynomials with
  `sympy.polys.rings` over the field; `sympy.expand` was far too slow on degree-12 surfaces.
- **Repeat the targeted closure after the next gluing.** A surface added to one sheet can cross a mirror into
  another sheet whose list lacks it. Ixoic's second gluing (with the 88) still had 68 glued faces reading another
  shape and 38 unpartnered wall curves, which needed 12 more surfaces on four sheets, mostly round-1 surfaces carried
  on. Test each curve against the glued sheet's whole list. A definition's `surfaces(i)` leaves out the four mirrors,
  while the spec's list starts with them. One check skipped "the first four" of `surfaces(i)` and so reported 513
  curves, not 38.
- **Append new surfaces at the end of a sheet's list; never insert or reorder.** The curve step's caches are kept
  when the old list is a prefix of the new one (§1.2), so only what involves the new surfaces is computed.

### 1.2 Curves (`a4_curves.py`)

- Take every pair of surfaces. The prime components of the ideal `(S, T)` come from Singular's `minAssChar`
  (characteristic sets), within a minute, else from `minAssGTZ`, within ten.
- Each component is kept as its reduced Groebner basis, so a curve found from several pairs is recognised exactly.
- A curve's surfaces are every surface whose polynomial reduces to 0 modulo its ideal.
- **A pair that neither method finishes**: take the swap image of a finished pair, or decompose by shadows
  (`shadow_pair`), or lift (`LIFT`). A pair that nothing finishes is reported, never left out.
- **Long runs.** A large sheet has hundreds of pairs, and some take minutes each.
  - Run each pair as its own job with a timeout; batch jobs stalled for half an hour.
  - Save the pair cache after every finished pair, whatever order it finishes in (`as_completed`). Saving in order let
    one slow pair hold back all the others' saving, and a killed run lost them.
  - A background job stops at 2 hours: restart it, and it carries on from the cache.
  - Kill orphaned Singular processes (parent PID 1) after stopping a run.
  - Cap memory (`ulimit -v`) on the big steps. The critical-point minors once took 12 GB.
  - **Surfaces appended to a sheet's list keep the caches** (`a4_curves.py`): the pairs cache keeps its pairs while
    the old list is a prefix of the new; the `_on` cache records how many surfaces each curve was tested against
    (`_k`) and tests it on the new ones only; a curve's cached points record their count (`n`) and only the new
    surfaces' crossings are solved and merged. Ixoic sheet 4 with one new surface: points 111 s instead of 3766 s,
    and the same map elsewhere.
  - **One pair's error must fail that pair only.** A timeout escaping a worker thread stopped the main loop's
    saving, while the other workers went on computing: three hours of ixoic pairs were computed and thrown away.
    Catch every error per pair, and write the cache aside and move it into place, so a stop mid-write never breaks
    it.
- **A hard pair kept whole** (`A4_WHOLE_PAIR=1`; ixoic, over Q(√2, √5), where GTZ and the shadows took hours a pair):
  when characteristic sets do not split it in their minute, the pair's whole meeting is one curve (its ideal with the
  field's equation, reduced: about a minute). The later steps take it as it is:
  - a surface holding one of its pieces is marked degenerate on it (`D`), and its isolated crossings with the other
    pieces are solved all the same (§1.3): over Q, the meeting saturated by its top-dimensional part; over a
    field (below), the curve saturated by the surface (its other pieces) then met with it, which also keeps
    where those pieces meet the one on the surface (true crossings, already vertices: ixitic sheets 0 and 3 gave
    the same arcs). The top-dimensional part ran past 10 minutes on a quartic of ixoic sheet 0 even over the
    field; the saturation takes a second;
  - every one of its point jobs is done over the field itself (Singular's ring (0,s) with the minpoly,
    b4 = 1 − b1 − b2 − b3), not over Q with s a variable: there a saturation took over 10 minutes a surface and a
    critical-point basis 644 s (6 s over the field), and converting back to Q for `solve()` as long. The points
    come from the basis by `a4_fieldsolve.py`: the multiplication matrices on its standard monomials with s set to
    its value, every solution as an eigenvector (numpy), each real one in the chamber refined by Newton to 100
    digits on the job's own equations and kept when they hold there to 1e-30. A multiple solution's eigenvalues
    spread (about eps^(1/m)): a start that does not converge is retried from its cluster's mean (complex members
    too), and a coordinate within 1e-12 of 0 set to 0 where the equations hold as well (ixoic sheet 0's corner
    (1, 0, 0, 0), a fourfold crossing, was lost, or found 1e-15 outside the chamber, without these). Each equation is scaled to its largest coefficient 1 (a split
    curve's basis mixes coefficients near 1 with 1e132; unscaled, Newton followed the large ones and real
    crossings were dropped). Every eigenvector must satisfy the equations (complex ones too); where one fails,
    the double-precision decomposition is not trusted and is taken again at about 48 digits (python-flint's
    arb, `pip install python-flint`; mpmath at 40 digits without it, far slower): badly scaled ixoic jobs lost
    real solutions no start came near. A real start that refines to nothing is reported in the log
    (`unresolved`): near a multiple solution these are its cluster's members, harmless. A looser
    test (1e-12) took points 1e-5 from that corner for crossings. Checked on ixitic sheets 0 and 3 (every pair
    whole): the same arcs (67, 243) and points (1787, 6435) as `solve()`; on an ixoic sheet 0 curve the same 21
    points in 70 s, where `solve()` over Q had run for hours;
  - each traced arc of it gets the degenerate surfaces it lies on (zero at three of its traced points) (§1.4);
  - an arc running through an exact point of the map is cut there: a whole curve can lack a point another curve
    sharing one of its pieces has (§1.4);
  - it is written as its pair's own equations, marked by a generator 0, and its basis is never computed: on a few
    ixoic pairs even that took over an hour. Its surfaces are the pair's own (more per arc, above);
  - where its pieces meet (its singular points: every 2 x 2 minor of its two surfaces' gradients in b zero) is
    solved directly: the critical points that hold them are dropped where L's determinant vanishes on a piece, and
    a crossing with a surface holding a piece takes out the points on that piece;
  - where L is constant on one of its pieces (no level crosses it), it is also traced out of its own exact points.
  Checked on ixitic sheets 0 and 3 with every pair kept whole: the same arcs as the split curves gave (67 and 243),
  their ends, paths and surfaces alike. Each of the last three rules came from a difference that check found.
- At ixoic's size (curves of degree 12 with coefficients near 1e32, hundreds of thousands of pairs), these
  rules keep the steps finishing (ixoic sheets 0, 1 and 5):
  - **meets**: a pair is solved only where it must be. When each curve lies on a surface the other neither lies
    on nor holds a piece of, every point where they meet is a crossing of each with that surface, which the
    points step has (§1.3, `a4_oncheck.py` checks it): 72–96% of pairs skip, and on five finished sheets every
    one of ~90,000 points those pairs gave was in both curves already. The cache is one line per curve, keyed by
    a hash (keyed by the ideals and rewritten whole, it reached 4 GB and every curve waited minutes on it).
    **Each cached meet names its partner by its ideal's hash, never by its index:** adding surfaces renumbers the
    curves, and cached points went to curves they are not on (5086 on ixoic sheet 5). The arcs of a line then ran
    through them off its surface (sheet 1 curve 371 left the mirror), so a face of the glued sheet held two shapes.
    Check: every point of every curve lies on the curve's own surfaces;
  - **arcs**: Newton's rows are scaled to norm 1 (unscaled, a basis with 1e32 coefficients swamped b1+…+b4 = 1
    and only 1e-8 steps were taken: a trace ran for hours); points within 1e-6 are one, the copy found most
    often kept, and no level falls between L values within 1e-6 (where many curves meet, the point is a root of
    high multiplicity and its solves stop up to 1e-6 apart; kept apart, the copies shrank the arrival radius to
    1e-13 and put a level through the point); a trace dipping out of the chamber just short of a known point
    on its boundary arrives there (a curve meeting a face nearly along it), as one Newton fails short of a
    singular point does;
  - after each sheet: `a4_oncheck.py` (no point missing from a curve), every `no arc found` curve has no branch
    into the chamber at its points, and an `unresolved` meet lies at a point the curves hold.

### 1.3 Points (`a4_curves.py`)

- On each curve, find where every surface not containing it crosses it.
- Also find its critical points for a generic linear function L: these are its singular points, plus a point on every
  closed loop.
- Solve each to 30 digits, and keep the real ones in the domain.
- A curve has a real stretch in the domain only if it has such a point.

### 1.4 Arcs (`a4_arcs.py`)

- The known points cut each curve into arcs, and L is monotone along each arc.
- A level `L = c` between two consecutive known values crosses every arc spanning it. The curve's points on that
  level give a smooth point inside every arc.
- From each such point, trace both ways, Newton-corrected onto the curve's own equations. No step goes more than a
  third of the way to the nearest known point, so none is passed. Stop on arrival at a known point, within 1e-10.
- **Every arc ends exactly on an exact point.** These are the "clear endpoints" everything later snaps to.
- Merge points within 1e-12. Deduplicate arcs found from two levels by comparing three points, within 5e-5; a 1e-6
  tolerance was too tight.
- **Deduplicate across curve entries too.** Two curve entries can share one real stretch: a pair decomposed by its
  shadows (`shadow_pair`) can give its curve with something more beside it outside the chamber, so the two ideals
  differ and the curve step's merge (by the reduced basis) keeps both. Ixitic sheet 6 had 20 such pairs and 63 arcs
  traced twice. Each twin's equations vanish on the other's arc. The faces happened to use one of each, so the map
  was unchanged. Same ends and the same path is one arc, lying on every surface either lies on.
- Where an arc and its swap image disagree, replace the worse-traced side by the exact image of the other
  (`a4_swapfix.py`). A trace can run past a hub and come back as a loop, or follow a neighbouring branch 1e-4 off.
- Known trouble spots:
  - singular points, like `(0, 1/2, 1/2, 0)` (snap rule);
  - traces stopping 1e-4 short of a corner (lower `SING`);
  - lines over Q(√2) misread as having no arcs (the `is_line` bug: 0 arcs and no error, so check the arc count of
    every curve).

### 1.5 Faces (`a4_exactmap.py`, `a4_faces.faces_on`, `a4_outerloops.py`)

- On each surface, walk the arcs' graph with the face on the left. Every face is bounded by exact loops: every corner
  an exact point, every edge an exact arc.
- A loop that runs against the surface's normal is an outer loop, not a face (`a4_outerloops.py`):
  - one along the domain's planes is the patch's outer edge, and is dropped;
  - one inside a true face is that face's hole;
  - the first rule tried (making patch-edge loops holes) made things worse.
- **Each face is read once, at its deepest point**: the sample point farthest from its own loop, tested to lie inside
  the loop (`a4_facepoint.py`). A sample point beside the face reads the wrong shape.
- **One copy of a twice-traced edge** (`a4_faces._drop_spanning`). A chamber edge can be traced by two curve
  entries split at different points (one has a point the other lacks). Walking both gave overlapping faces: on
  ixoic, 2235 glued points lay in two faces of one mirror. A segment that runs past a graph point lying on it is
  dropped when a chain of other segments runs along it end to end. On a domain plane, skip too a segment said
  to lie on that plane but off it (to 1e-7): an inexact arc on ixoic sheet 9 claimed a mirror it left. Test only
  the plane being walked: dropping every segment with any wrong claim also dropped ixoic sheet 2's edge b3 = b4 = 0
  (wrongly said to lie on b1 = 0 too), and a strip of both b3 = 0 and b4 = 0 was left without faces. The tiling
  check below found it: their faces added up to 0, one outer loop of area -0.49 against the rest.
- **Check that the faces tile each domain plane** (`a4_mirrortile.py <sheet>`): on b_k = 0 the faces' signed areas
  have one sign and add up to the triangle's 1/2. Over 1/2 is a region covered twice, under it a missing face. Run
  it on every sheet before the gluing; it takes seconds.

### 1.6 Pieces by sign, walls and regions (`f4_signmap.py`, `ixitic_exact.py`, `a4_walls.py`)

This is the swirlprism 3-sphere method. **Use whole pieces, never probe votes.**

- **Piece.** A piece of the arrangement is the set of points with one sign on every surface of its chamber. Each side
  of a face is a piece, named exactly by the signs at the face's deepest point. Use the side points at `EPS = 2e-6`,
  along the surface's gradient in the slice `sum b = 1`.
- **Reading a piece.** Read it at two side points, each moved up to 1e-3 inside while the piece's signs still hold.
  Near-flat hull faces gave wrong readings 3e-6 from a wall. The two readings must agree. Skip a point that reads
  nothing, rather than counting it as a second shape.
- **Read again where a point reads nothing.** The hull test reads at 1e-7 first; a point it calls ambiguous is read
  again at 1e-8, then 1e-9 (`sphere.Reader`, `READ_TOLS`). Ixoic's 2880-vertex orbits have near-coplanar cells, and
  1e-7 alone left 1061 faces reading nothing; on sheet 0, 242 of its 250 such points read at the finer tolerances.
  A reading at 1e-7 is never changed.
- **Wall.** A face is a wall when its reading differs from its pieces' region. Walls are solved together until nothing
  changes. A curve is an edge only where another wall is actually there (`a4_walls.py`).
- **Region.** A region is a union-find component of pieces joined across faces that are not walls.
  - Join with confidence ordering, and refuse a join that contradicts another; one wrong join merged the whole map.
  - Use the live face list of the current domain. Faces read in an earlier domain leaked regions together.
- **Walls in the map's edge.** A face of the domain with no glue entry is a mirror. It is a wall where it reads other
  than the region beside it: a mirror group's walls all lie in its mirrors. `sphere.py` once skipped those faces, so a
  reflection group's map had no walls at all. A mirror face that reads nothing is where the polytope is flat (the
  prism mirror h = 0).
- **Degenerate (flat) shapes.** A face, arc or point reading nothing may be a seed whose images span fewer than
  four dimensions: on a prism mirror a polyhedron, at a prism axis a dyad. Read those again as what they span
  (`polytope.flat_describe`), with the same rule for kinds: a flat shape of the faces; one of the arcs where it
  differs from the faces'; one of the points where it differs from both. Never count them with the polychora. Name
  them as Bowers names the 3D isogonals (polytope.net/hedrondude/sym3.htm):
  - the symmetry: doic, kidoic, cubic, kicubic, pyritic, tettic or kitettic, from the group the 4D symmetry induces on
    the flat 3-space. It can be larger than either half of the group: kidopic's base is grid (doic), because its
    two halves together are all of Ih at h = 0;
  - the polyhedron: grid, snid, tid, ti, srid, ike, doe, id, girco, snic, tic, toe, sirco, co, oct, cube, tet, tut;
  - its variant under a smaller symmetry where Bowers gives one: gratet and ratet (tettic), pyritic ike and pysnic
    (pyritic), snit (kitettic). The plain name shows as "the toe, isogonal under tettic symmetry".
- **Line.** A line is an arc whose reading at its middle is no region's or wall's shape (`ixitic_exact.py arcs`).
- **Point.** A point is a map point whose reading is no region's, wall's or line's shape
  (`ixitic_exact.py points`).
- **Seed solve.** Alternatively, grow every shape from its atlas seed over the exact graph (`a4_seedsolve.py`): walls
  across curves where no other wall comes in, regions across faces that are no wall, lines along their own curve.
  Report what no seed reaches, and what two seeds claim; never guess.

### 1.7 Gluing on the 3-sphere and the symmetry checks (`f4_sphere.py`, `f4_atlasdb.py`, `ixitic_exact.py`)

- **Glue across the domain's boundary.** Carry the point just outside each boundary face back into the domain by the
  group element that does so, and find its piece there by its signs.
  - Region volumes join across boundary faces that are no wall.
  - A wall on the boundary (a mirror's wall) gets its second region from beyond it.
- **Sheets.** Glue by reading, not by matching outlines. The sheets cut their faces differently, and loop matching
  gave 84 false mismatches. For each mirror face, find the face of the glued sheet that contains its point
  (`in_mirror_face`), check that both read the same shape, and join the pieces.
  - **A glued face reading another shape across a mirror is a missing surface, not a reading error.** One sheet
    has a wall there that the other's list lacks (§1.1). List the wall curves on each mirror with no curve of the
    glued sheet through them: each points to the missing surface.
  - **Never join two unread pieces across a face that reads nothing** (`sphere.py`: join only when the face's
    reading is not None and equals both pieces'). Three Nones compared equal, merged unrelated pieces and stopped
    the run at the gluing.
- **Checks.** All of these must pass before anything is drawn. A failure is reported and its cause fixed; the data is
  never patched to hide it.
  - Every face has a region on both sides. Every outline closes: no edge point of odd degree on any surface.
  - An edge of a wall on surface k along surface m lies on a wall of m too: the walls hit each other there.
  - The symmetry carries every wall piece onto a wall piece of the same shape, and every face onto a face of the same
    shape. The swap maps every curve onto a curve.
  - A boundary face that is no wall has the same region on both sides.
  - Every line piece on an outline ends on a point or on another curve.
  - Every arc is exact: on all its surfaces to 1e-7.
  - Every region, wall, line and point the conceptual map expects is found, and nothing else. An unexpected shape is
    either new (describe it and suggest a name) or a mistake.
- **Red flag.** A wall or region carrying on across a named line is wrong, unless it is a mirror copy. Check by
  reading shapes on a circle round the line: each point should read the same shape as the point opposite it.
- **A shape's kind comes from the map, not from the atlas.**
  - A seed lying on a mirror (a seam between sheets) can make what the atlas called a region a wall, found on the
    seam only with other shapes on both sides. This happened for stotathi, mestuthi, misrethi, giserthi, gastuthi and
    sestuthi.
  - A seed on a mirror and a wall at once can make a "wall" a line.
  - A whole atlas "wall" can be a mirror curve.

---

## 2. Meshing

**Everything drawn comes from exact data. No grids, anywhere.** Meshes are made only from the exact faces of step 1,
never by marching cubes or tetrahedra, and never by growing a grid or sampling a field on one. The same holds for
everything else on the page: overlays (a cut, a fold, a chamber), outlines, lines and seeds are all computed from
exact pieces. (The old swirlprism meshes were grid-grown and came out speckled, with patched corners. The first
ixitic halving cut was drawn by marching tetrahedra on a grid and came out ragged where it met walls; it is now made
of exact polygons, §3.0.)

- **One face, one mesh, inside its own exact loop** (`a4_pieces.triangulate`, `a4_faces.tri_face`):
  1. Lay the loop flat across the surface's mean normal, the plane through the loop's centre square to it.
  2. Triangulate inside it with Shewchuk's `triangle`, options `pYq20a<max area>`: `Y` adds no point on the rim, and
     `q20` keeps every angle over 20°. If that fails, try `pYq25` with four times the area; a flat face uses plain
     `pY`. Holes are marked by a point inside each inner loop.
  3. Move every inner vertex along the normal onto the exact surface (Newton).
  4. If the flat loop crosses itself, or a triangle turns over, try other normals (sampled point normals, the best-fit
     plane). Triangulate a pinched loop lobe by lobe.
  5. Remove repeated points first: `triangle` segfaults on duplicates.
- **Cusps.** Where two arcs leave a corner tangent to each other, their traced polylines can cross by rounding near
  the tip, and the loop crosses itself in every flattening. Cut the little overlap out: where two segments cross and
  the loop between them is short (12 points or fewer), replace that stretch by the crossing point
  (`sheets.untangle`). This let 12 of 13 failing ixitic faces mesh.
- **A face that bends away from every flattening**: its loop lies flat without crossing itself, but some inner
  points cannot be lifted onto the surface along the normal. `sheets.mesh_folded` places each of those at the mean of
  its lifted neighbours and moves it onto the surface along the gradient, then smooths until no triangle folds over.
  Use it last, and check its mesh stays in the face: for ixitic face 102 it did not, because the face's loop itself
  was wrong (above). A face is never left out of the drawing.
- **Check every face's loop against its signs.** Each arc of a face's cycle must have, at its middle, the face's own
  signs on every surface it does not lie on. Where a cycle passes a curve lying on many surfaces at once, the tracing
  can leave the face and run round other faces' arcs (ixitic sheet 9, face 102, on a curve lying on 13 surfaces: 9 of
  its 15 arcs were not its own, and its mesh lay mostly outside it, which showed as a wall folded over itself).
  Rebuild such a face from the arcs of its surface whose middles have its signs, dead ends pruned, chained at their
  ends (`sheets.repair_cycle`). Four of ixitic's 2753 faces needed it.
- **A surface singular along a face's edge** (its gradient zero there) leaves every normal-based flattening
  undefined. Lay the loop on its best-fit plane, triangulate, and lift each inner point by bisection to the surface
  inside the face (the face's signs); drop points that cannot be, and triangulate the loop and the rest again with
  no point added (`sheets.mesh_plane`). Check any mesh made by a fallback: every vertex on the surface and inside
  the face. A fallback that smooths points on the surface can carry them off the face.
- **The loop's points are the only rim vertices**, and they are the arcs' own traced points. So two faces sharing an
  arc share exactly the same rim points, and there are no cracks and no overlaps between neighbouring faces.
- A wall piece is its faces' meshes joined. A face too curved to lie flat is cut along an exact curve first.
- A face lying in a cutting plane of the domain is kept whole (`+1e-12` in the clip test). Walls in a cutting plane
  were otherwise kept or dropped at random.
- Drop zero-area slivers along an edge of the domain. They wrongly listed walls as bordering regions.
- When adding a wall's copy that lies in a face of the domain (a fold or mirror), skip only triangles that exactly
  duplicate ones already drawn. A 0.002 "nearby" test cut a 1% band out of sigwosbitic and megwosbitic along sebtic.
- Keep the wall meshes packed as binary in the page data (see §5).

---

## 3. Drawing: walls, cuts, lines and region boundaries

**The chart.** Draw the domain as it is on the 3-sphere: the gnomonic chart, so mirrors and every great sphere are
flat planes. `single.py` centres it at the domain's circumcentre (the point at one distance from its four corners),
which keeps the tetrahedron's true proportions as nearly as a flat chart can, and turns it so that one face lies level
with the opposite corner up. A [p,3,2] chamber is then a tall tetrahedron: its base is the [p,3] triangle at h = 0 and
its apex is the prism axis, a quarter turn above every point of the base. The larger p is, the smaller the base and
the taller it looks. Don't replace the true shape with a regular tetrahedron to make it easier to read: the shape is
part of what the page shows. (A chart centred on the corners' mean showed the prism chambers edge-on, as slivers.)

### 3.0 A domain of several chambers: one tetrahedron if it can be

A symmetry whose domain is several chambers glued together (ixitic: ten H4 chambers, one in each coset) is drawn with
its chambers placed as real chambers on the 3-sphere, side by side across glued mirrors, and the arrangement chosen so
that **the whole domain is one tetrahedron** when any arrangement gives one.

- **Placing.** Sheet i is the chamber read under g_i⁻¹ (G) g_i. Across a glued mirror k, the neighbour of a chamber
  h C is h r_k C, which holds the same orbits as the glued sheet (g_i r_k lies in G g_j). So walking a spanning tree
  of the glue graph from one sheet places every sheet as a real chamber h_i C, with h_i in G g_i (check it).
- **Choosing.** Every connected arrangement of whole chambers comes from a spanning tree of the glue graph. Try them
  all, and keep one whose union is a tetrahedron: in a gnomonic chart, the hull of all the chambers' corners has four
  corners, and its volume is the chambers' volume. For ixitic the glue graph has 8192 spanning trees; 86 of them give
  a tetrahedron, all the same one (corners β₁ and three β₄; dihedral angles 36°, 36°, 60°, 60°, 108°, 120°). Without
  one, take the most compact union.
- **Drawing.** The chart is centred at the tetrahedron's circumcentre, a distinguished corner up (§3). Draw its four
  corners (labelled by the chamber corner each one is), six edges and four faces, each face named with the faces its
  chamber mirrors are glued to. The mirrors inside it are not drawn except as the chambers' overlay.
- **Inside faces.** A mirror of a sheet is inside the domain when its neighbour there is the chamber of the sheet it
  is glued to (h_j = h_i r_k). Draw a wall face or arc on such a mirror once, not from both sheets.

**Copies under a larger symmetry.** When the symmetry's normaliser is larger (ixoic for ixitic, index 2), each extra
element carries the domain onto itself and every polychoron onto a congruent copy: every shape appears twice, its
volumes swapped in pairs or one volume turned onto itself. Say so on the page; check it by mapping a point of each
volume. Mirror images appear only when the normaliser holds an orientation-reversing element: ixitic and ixoic are
rotations only, and a reflection turns ±[I×T] into ±[T×I], another group, so no chiral pair appears twice.

A copy-free half cannot always be a tetrahedron: a tetrahedron of mirrors needs the normaliser inside a reflection
group (ixoic, 2880 rotations, is in none), and its Dirichlet domains have 13 to 23 faces. Keep the full domain and
offer **the cut halving it** as a checkbox: the points nearer the domain's centre c than their copy τx. On each piece
of a sheet where the extra element acts as one map T (the sheet's chamber met with n⁻¹ g C, a convex cone), the cut
is the plane x·c = (Tx)·c met with the piece: a convex polygon from half-space intersections. Check it against τ
computed point by point.

**Overlays.** Extra drawings a map can switch on (`overlays` in the map; each gets a checkbox, off by default):
the domain's chambers drawn as faint faces in the mirror colour (`--mirror`, opacity 0.05, as the swirlprism page's
H4 mirrors; no lines), with each chamber's number at its centre; the cut as a translucent surface with a thin solid
edge.

The viewer map is built by `symmap/single.py` (any one-tetrahedron domain defined in the package), `symmap/sheets.py`
(glued sheets),
`f4_curved.py` (F4) or `a4_snub.py` / `a4_map.py` (A4),
in the layout `a4_atlas/build_page.py` reads. The page template is `a4_atlas/a4_template.html`.

### 3.1 Walls

- Draw each wall from the exact pieces the data cut it into: each face is cut along every curve where another wall
  crosses it. Do not split a wall triangle by triangle by which region is beside it; that made staircase edges next to
  lines. Each part's two sides are the regions its own triangles read just off the true surface, by area.
  - Never one reading per face: a face's sample point can sit where another surface just touches it, and read a
    region that is beside the face only at that point (ixitic sheet 6, face 1244: region_08 within 2% of the
    point, region_11 on both sides everywhere else). That put the whole face into the wrong region's shell.
  - Move each triangle's middle onto the surface (a few Newton steps) before stepping off it: a flat triangle's
    middle lies off a curved surface by more than the step, and both steps then land on one side.
  - A face has no curve across it, so its sides are one pair: take the vote of its triangles. A few rim triangles
    reach a neighbouring piece; they are outvoted. The viewer lists every face whose vote is not unanimous
    (`<group>_split.json`), and dumps each shell edge left open with the faces near it (`<group>_open.json`).
- A wall lying inside one region, with the same region on both sides, is still drawn as a wall, but it is no part of
  that region's boundary (tetosbitac in alosbitic).
- **Wall pieces as the user sees them.** A piece is what shows as one contiguous sheet: the wall's drawn parts joined
  where they share a stretch of edge. A wall going on across another wall it meets is still one piece, but parts only
  touching at a point are not joined. Copies lying in a mirror of the domain are more of the same sheet. Only copies
  in a fold are kept apart: a contiguous piece has two parts only when they are mirror copies on the cell wall.
  Expect at most 3 pieces of a wall in a domain (`f4_curved.wall_seeds`).

### 3.2 A wall's outline: solid on named lines, dashed where walls meet

Shown when the wall is selected (`f4_curved.shells_outlines`; template lines 284–297; swirlprism
`domain_view.dashed_edge`).

- **The edge of its drawn surface.** Take the triangle edges used once, over all its pieces together.
- **Not along a face of the domain.** A wall going on past a face (turned at a fold, mirrored at a mirror) has no edge
  there, unless the wall lies in that face (a real area of it, not a sliver along the edge).
- **Not along a seam.** A seam between two pieces of the same wall is inside the wall. An edge whose middle lies on
  another piece of the same wall is left out. Megwosbitic's "dotted curve with no wall" was such a seam.
- **Plus every named line lying on the wall,** inside it as well as on its edge. Where the wall goes on across a line
  as its own copy, the line is still an edge of each copy.
- **From the exact arcs** where the map has them (`symmap/sheets.py`): a wall's edges are the arcs round its faces
  that no other face of the same wall runs along, plus **every arc reading a line shape**, at its edge or across
  it: a named line on a wall divides it into pieces by definition, so it is always drawn. Match arcs by where they
  lie, not by their ends or points: the two sheets of a mirror split the same curve at different points, and trace
  it separately (an arc's middle within 1e-4 of the other arc's polyline). Matching by midpoint left ixitic walls
  and regions with edges that looked open. Matching mesh edges to lines by distance missed whole edges of the
  curved ixitic walls; use it only where there are no exact arcs.
- **Dashes of one length.** Cut every dashed curve into dashes of a fixed length in the chart (0.012 on, 0.009 off)
  and draw them solid. Plotly's own dash pattern is spread over each polyline segment, so a long curve thinned to a
  few points got dashes as long as the curve.
- **Style.** Along a named line, draw solid, in that line's colour but thinner than the line itself (width 3). Along a
  curve where walls meet, which is no shape, draw dashed in light grey (`--edge-open`; width 2). Dashed is used both
  where the wall goes on across the other wall (a *cut*: two pieces of the wall share the edge) and where it ends
  there. **Every** edge where walls meet is drawn in this one style, selected or not (the map's `edges`); no other
  dotted or dashed lines stand for wall meetings.

### 3.3 Region boundaries from wall pieces

- **A region's shell** is the wall pieces with the region on one side. Each wall part's sides come from its own
  triangles' readings, not from one record per wall section; wrong sides left boundaries missing or extending past.
- **Only the side drawn next to a face.** Where a domain's faces are glued to other faces (several sheets, §3.0),
  a wall face on an outer face of the domain is drawn there with only its own sheet's region beside it; the region
  across the glue is drawn at the partner face, elsewhere. Put such a face in its own side's shell only, never in the
  glued side's: otherwise a selected region shows copies of walls that do not touch it (ixitic). A face on a mirror
  inside the domain, and any face off the mirrors, borders both its sides where it is drawn. (The boundary column
  still lists every wall the region meets on the sphere.)
- **A boundary reading a region's own shape.** Where two regions meet across a face whose polytope is one of the
  two regions' own shapes (no wall shape there), the face is their boundary: put it in both shells, and never draw
  it as a wall. (ixitic: faces reading gypsobtady were drawn in gypsobtady's colour as a "wall", and left the
  neighbouring regions' shells open.)
- **Check that every shell closes.** Every arc round a region's shell faces must be run along by another shell face,
  or lie on an outer face of the domain (where the region goes on across the glue). Report any other edge: it is a
  missing face (`sheets.py` prints the open edges per region).
- **Faces of the domain are never a region's boundary.** Where a region carries on past a mirror or a fold, it is
  open there: no fill on any face. A face shows only where a real wall lies in it (sabretic, mabretic and
  gabretic lie in β1 = 0; megwosbitic and sigwosbitic in the fold b2 = b4).
- **Walls in a face.** A wall whose copy lies in a face of the domain is added, and assigned to the region beside it,
  even where the domain's own data have none of it there. Megwosbitic was missing for exactly this reason.
- **A region's outline**, shown when it is selected:
  - Solid: every named line along which the region itself is met. Read across each whole arc at five points inside
    it, with the region taken where at least three readings agree. Draw the whole arc end to end, or none of it.
  - Count only readings inside the domain. A ball read on a domain edge reached the next chamber, and drew copies of
    curves away from the region.
  - Arcs must run between known ends: split a line arc wherever a wall crosses it (`split_at_walls`).
  - Dashed: where two different walls of its shell meet with no named line there.
  - Outlines refer to line arcs by index instead of repeating their points.

### 3.4 Lines, points and the frame

- Lines are the line-reading arcs, joined into runs at shared points. Each arc is stored once; storing it once per
  copy made out-and-back traces.
- Points are map points reading a point shape.
- **Draw the dashed half-turn axes and the grey frame edges only where no line lies along them.** Drawn on top, their
  gaps made straight lines (sebtic, bimtec) look broken.
- Draw the fold faces' and axes' dashed styles distinctly from the edge dashes (template lines 216–228).

### 3.4b Degenerate (flat) shapes

Draw them apart from the polychora: a "degenerate (flat)" group in the key, below the points; its own checkbox,
shown only when the map has any; faces muted (low opacity), lines dotted, markers open diamonds, swatches dashed.
Each entry gives the polyhedron's faces, its 3D symmetry and where it lies (`symmap/single.py`, `a4_template.html`).

### 3.5 Seeds (markers)

**Uniform points first.** Put every marker at a uniform point of the main symmetry of its chamber: the reflection
group whose chamber is drawn (pennic, tessic, icoic, hyic; dopic, cupic, tepic for the prisms). Its uniform points are
its Wythoffian seeds: β equal on the ringed mirrors and 0 on the others, so every edge has one length. Check that
before using them: the hull at each has a single edge length. Every subsymmetry drawn on the same chamber uses
**the same points**, so a shape keeps its seed from one symmetry to the next, and a subsymmetry's own shapes (its
snubs, alterprisms and so on) are marked at the main symmetry's uniform point in their piece. In each piece of a shape,
take a uniform point lying in that piece and reading its shape. Only where none does (a wall of the subsymmetry runs
through it: kitetapic's Pyripe wall splits Snita at its uniform point) fall back to the rules below, and say on the
page which markers those are. A definition gives these points as `seed_points` (symmap.single uses them).

Where no uniform point lies in a piece:

- **Regions**: the point farthest from both the neighbouring regions and the domain's faces, so the marker sits in
  the middle of the part that shows.
- **Walls**: one per piece (§3.1), at the point farthest from the piece's edges as drawn. Merge the mesh's repeated
  corners first; without that, one wall got 122 seeds.
- **Lines**: one at the middle of each piece, never one per arc: a line is broken into arcs wherever anything crosses
  it (ixitic's tatehi had 29 arcs, ratehi 38), so join its arcs where they share an end first. A piece ends only where
  the curve ends or branches, or where it crosses
  a half-turn axis into its own copy. Snap the marker onto the exact arc, so it reads as the line. Crossing another
  line, or running along a face or an axis, does not cut a line.
- **Points**: the map point.
- Every marker is read again and kept only where it reads its shape. Every shape must have a marker inside the domain.

### 3.6 The boundary column

Fill it from the map's geometry, as the A4 pages do:

- **Region**: its shell's walls, the named lines on its outline, and its points.
- **Wall**: the named lines on its edge, and its points.
- **Line**: its points.

The F4 build once left this empty for every shape. Fill the "separates" note under each wall and line from the same
lists.

---

## 4. Names

- **Names come from the community list**, `research/pages/symmetry_list.txt`, read by `symmetry_list.py`. Add a new
  family's list there first, in the same columns; fix rows whose columns are swapped, so they parse.
- **Seeds in the generator's basis.** A definition can give the generator's name for its group (`generator`) and the
  map from its coordinates to the generator's basis (`seed_basis`). The page's seeds are then given in that basis.
  Check every example seed in the generator's own group: its vertex and cell counts must be its shape's. If the
  generator lacks the group, add it to `library.py` in the same basis as its family's chamber, and check it equals
  the definition's group element by element.
  - Column 15 is either a full shape's subsymmetries, or, for a subsymmetric shape, the name of the same shape under
    its full symmetry.
  - Show that name prominently: the `t.same` badge on domain viewers, and `name_badge` on list pages. Don't use a
    sentence at the end of the entry.
  - Keep naming history off the list pages.
- **Renames** go through `pages/rename_maps.py`, keyed by shape key, not by the old name, so running them twice is
  safe. Replace whole names only: `OXITIC = {` matched inside `TOXITIC = {` and damaged files.
- **Suggested names for unnamed shapes**: build them as the list builds its own. The rules so far:
  - **Series order**: by the number of faces of the dual cell (edges at a vertex), then by the largest edge
    valences in turn, smallest first. Shapes with the same structure are consecutive.
  - **Series words**: one shape alone takes no size word. Two take Small and Great; three, Small, Medial and Great.
    Four take Small, Medial, Great and Grand, with Great written Gi- and Grand Ga-. Past four, use Greek letters:
    A-, Be-, Ga-, De-, E-, Ze-, He-, The-…
  - **Series splits (oxitic)**: gyropodial, formerly antipodial (two trigypo orbits), plain (16 or fewer edges at a vertex), disphenoidal
    (17 or more) and pyramidic, each its own series. Check that a split fits the family's own list before using it:
    the ixoic list's disphenoidals are defined by cells.
  - **Twins**: a shape that is also isogonal under a related group takes that group's name in its own form (ixoic 240
    → ixitic Dis120, written -dy).
  - **Presentation**: show suggestions in the hyic format, with a tag, the full name, the reasoning and a confidence.
    The community confirms them.
- **Seeds and names never change without the user's confirmation.** Show comparisons before replacing a page.

---

## 5. The page

- **Building.** `a4_atlas/build_page.py <family>` fills `a4_template.html` with every built map. `tools/build_pages.py`
  copies the assets into `docs/` and adds the tab icon; copying by hand lost the icon once. The public site builds
  from this branch, so a push publishes it.
- **Size.**
  - A page must stay under 16 MB. Pack the wall and shell meshes as binary, refer to line arcs by index, and round to
    `PAGE_DIGITS`.
  - Leave out heavy optional maps if the viewer gets slow; the oxitic full domain was dropped for that, and stays built
    for later.
  - Preview with `PAGE_ONLY` / `PAGE_OUT` and publish the preview as an artifact for the user. A 14 MB file does not
    load in the app pane.
- **Build settings per page.** Rebuild a page with the settings it was built with, or its maps change. Before
  replacing a page, build it to a scratch file and compare the map data with the page in `assets/`:
  - a4, b4, d4: no settings.
  - f4: `PAGE_DIGITS=4 PAGE_ONLY=icoic,contic,kiicoic,kicontic,iocontic,icopyritic,toxitic,oxitic
    PAGE_PACK=contic,kicontic,iocontic,oxitic`.
  - h4: `PAGE_DIGITS=4 PAGE_PACK=ixitic`.
  - prism: `PAGE_DIGITS=5 PAGE_PACK=<all 14 groups>`.
- **Formal names** (`pages/formal_names.py [symmetry ...]`). It matches each map shape to `pages/4D isogonals.txt` by
  vertices, cells / faces / edges and edge classes, and writes `pages/formal_names.json` (and a report,
  `formal_names.md`); `build_page.py` shows the formal name in place of the shape's own full name (title case).
  Variants alike in every count are settled from the Drive .off files (`pages/drive_offcheck.py`: the file of the
  entry's code with the same face lattice, or the same vertex set where the variants share a lattice;
  `pages/formal_names_drive.json`), never guessed: the list's Greek-letter aliases do not follow the viewers'
  lettering. Rerun it after a map changes, then rebuild the page with its settings.
- **Uniform and scaliform seeds** (`uniform_seeds.py <family>`; `ixitic` and `prism` too). For each shape, it looks
  on the shape's own locus for a seed where all edges are equal. The search holds the shape's mirror β at 0 and keeps
  its faces and cells flat; without mirrors (ixitic) the seed itself is the unknown. A point is kept only if the
  classifier reads the same key there. All edges equal makes it scaliform; uniform also needs regular faces and
  uniform cells. The page marks an example seed that is one of these, and adds the others as squares.
  - Never replace a map's own example seed with one of these on a subgroup's map; add it.
  - On the family's base (Wythoffian) symmetry, the first in its list, the uniform seed is the shape's seed: it
    moves the shape's example seed there, with no square beside it (icoic's gidpii had both).
  - A second family's key is the arrangement key plus a letter, so compare the first 12 characters.
  - Check the results against what is known: every Wythoffian uniform should be found under the full group; the snub
    is missing under the rotation group (it is not uniform there); and a subgroup's map finds only the uniform shapes
    its group keeps (ixitic: rox, tex and ex).
- **In the web app** (app.py `render_page_tab`), Streamlit lays out every tab at once. Each viewer's frame starts as
  a placeholder that opens the page only when its tab is first shown; loading them all together ran out of memory
  and WebGL contexts, and the biggest (F4, H4) did not load except in their own tab.
- **Domain chip.** Every map needs one (`CHIPS` in build_page.py): how many chambers the view shows per domain
  (ixitic: 10 chambers = 1 domain, order 1440 of hyic's 14400).
- **Viewer behaviour**, all fixed in the template; keep them:
  - Read the live camera from the scene before every redraw, so a click in the list never moves the view.
  - Turn off Plotly's automatic resize and redraw fully after a size change. Otherwise the surfaces catch the cursor in
    front of the seeds, and hover and click stop working until a new shape is picked.
  - Use one camera for the whole page.
  - Give the panel grid `minmax(0, 1fr)` columns. Without it the viewer pushed out of its box and the page scrolled
    sideways on phones.
  - Shape column about 9 rem.
- **Check in a browser.** Before publishing, take screenshots (Playwright) of every changed shape selected, check the
  console for errors, and measure rather than eyeball: coverage of each mirror face, region shares summing to 100%,
  every region's sample points inside its own boundary and no other, no loose line ends, every shape with a marker.

---

## 6. Repository and environment

- **Large files.** Never commit a file over 100 MB; store a large JSON gzipped, with a loader fallback (the oxitic
  curves were 232 MB). Gitignore caches and reading pickles, such as `h4_atlas/exact/ixitic_reads_*.pkl` and
  `f4_atlas/exact` big pickles.
- **Commit everything else.** A stop hook refuses to end a turn with changes left uncommitted. Push to the session's
  branch only.
- **Setup after a container reset:** `python -m pip install -e . sympy mpmath triangle pillow networkx`,
  `apt-get install singular`, and `LIB "primdec.lib"` for `sat` and the decompositions.
- **Background jobs.**
  - Run long steps as tracked background jobs, not detached `nohup`, so they show in the side pane. A tracked job
    stops at 2 hours, so every step must resume from its caches.
  - Never run two copies of a build at once; two once wrote to the same files.
  - Make sure a script defines its helpers before `__main__`: a whole build twice ran to its very end and then failed.
  - **To redo a step, move its output aside in both forms.** `steps.done` takes a step as finished when its output
    or a gzipped copy of it (`.json.gz`, kept in git for large files) exists; moving only the plain file aside
    left the step skipped.
  - **Stop a job by its PIDs, not `pkill -f <pattern>`** in the same command line: the pattern matched that shell's
    own command line, which killed itself (exit 143).
  - **Edit a file that running jobs read again by writing a copy and moving it into place**, so no job reads it
    half-written.
  - **Every long step must resume from a cache, the arcs included.** The arcs step once had none: a container
    reset sent ixoic sheet 9's arcs (over ten hours) back to the start eight hours in. `a4_arcs.py` now appends
    one record per finished curve (`a4_arcs_<sheet>_cache.pkl`, gitignored, removed once the arcs are written),
    used only while the sheet's exact points are unchanged. With it a run can also be stopped and restarted at
    will, for example with more processes (`A4_ARCS_PROCS`) once the other sheets are done.
  - A watch loop that restarts the steps every few minutes (`h4_atlas/ixoic_run.sh`, three sheets at a time) keeps a
    many-sheet build going across the 2-hour limit and container resets; the caches make each restart resume.
  - **The gluing step resumes from its reading caches too.** `sphere` writes each sheet's readings to
    `h4_atlas/exact/<name>_reads_<sheet>.pkl` (written aside, then renamed). Ixoic's gluing ran four days, and the
    machine rebooted twice (all processes gone, uptime 0). Each time: check every reads cache still loads, append a
    "restarted after reboot" line to the log, and start the same command again. The finished sheets replayed to the
    same counts in minutes, and the sheet being read carried on from its cache. Its last sheet (52,632 faces) grew
    its cache by about 0.2 MB an hour, so a file's size, not the log, shows a long sheet is still moving.
  - **A waiter that watches a detached run needs its own timeout set**, up to the 2-hour maximum; left at the
    default it is stopped after 30 minutes, and nothing then reports the run finishing.
- **Report what was checked.** Say what is unverified, and correct a wrong claim as soon as it is found.

---

## Checklist for a new symmetry

1. Conceptual map: the shape counts, the symmetry elements, and the expected points, lines, walls and regions (§0).
2. Domain, a single tetrahedron (or the sheets and their glue table), and the seed coordinates (§0).
3. Definition `symmap/symmetries/<name>.py`: the surfaces, field, domain map, symmetries, classifier, shapes and glue
   table; or a `group` (its exact elements and x = W b) and `python -m symmap <name> surfaces`, which finds the
   surfaces and checks them. Run `python -m symmap <name> check` (§1.1).
   For several sheets, close the surface lists under the glue first (§1.1).
4. `python -m symmap <name> exact`: curves, points, arcs and faces, cached and resumable (§1.2–1.5).
   After each sheet: `a4_oncheck.py` (no crossing lost) and `a4_mirrortile.py` (the faces tile the domain's planes).
5. `python -m symmap <name> sphere`, then `lines` and `points`: pieces by sign, walls, regions, lines and points,
   read at deepest points (§1.6).
6. Every check in the sphere report passing; `kinds` against the atlas; unexpected shapes described (§1.7).
7. `python -m symmap <name> view`: meshes inside exact loops (no face left unmeshed), walls from exact parts,
   outlines from exact arcs, shells, seeds and boundaries (§2–3). Nothing drawn from a grid. For several chambers,
   the arrangement that makes one tetrahedron, and the copies under the normaliser checked and stated (§3.0).
8. Names from the list, with badges; suggestions in the hyic format; nothing renamed unconfirmed (§4).
9. Preview, screenshots and measured checks, under 16 MB; the user's approval; then `python -m symmap <name> page`
   (§5).
