"""symmap: the symmetry-domain map pipeline, for any symmetry (DOMAIN_VIEWER_GUIDE.md).

A symmetry is defined once, in symmap/symmetries/<name>.py (definition.py lists the fields; _template.py is a start).
From that definition the shared exact steps (../a4_atlas) build each sheet's exact map, symmap.sphere glues the sheets
on the 3-sphere and checks it by the symmetry, and symmap.view builds the viewer map and the page.

    python -m symmap list
    python -m symmap <name> all            (exact steps, sphere, lines, points, kinds)
    python -m symmap <name> view | page

Modules: definition (Symmetry, load, owner), spec (sheet specs, factoring over Q(sqrt d)), hooks (exactspec.get and
datapath.DP ask here first), steps (curves, arcs, faces per sheet, resumable), sphere (pieces, readings, walls,
regions, gluing, checks, lines, points, kinds), view (viewer map, page).
"""
