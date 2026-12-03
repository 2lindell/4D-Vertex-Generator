"""Names given to the kidecaic and iodecaic shapes (kidecaic: the list of 2026-12-03, revised, pages/kidecaic_list.txt,
matched by pages/relabel_bosid.py), matched to the atlas's shapes.

Each list entry was matched by its two profile columns: the edges at a vertex by how many cells meet there (e.g.
5568 10,4^3,3^6) and the vertex figure's faces (e.g. 5,44,3^17), computed from each shape's .off file (all vertices are
alike). Where several shapes share both columns, the list's Greek letters follow the order the shapes have on the
decaic page (regions 01-09, 21, then walls 10-20, 23, then lines 25, 26), as they do everywhere the columns do
tell the shapes apart.
"""

ORDER = "where the columns are alike, by the list's order, which follows the page's order everywhere else"

# atlas name -> (short name, full name, note)
GIVEN = {
    'kidecaic_region_01_120v_560c': ('Gabosid', 'Gamma Biomnisnub Decachoron',
        ''),
    'kidecaic_region_02_120v_680c': ('Zedwebosid', 'Zeta Disphenoidal Biomnisnub Decachoron',
        ''),
    'kidecaic_region_03_120v_680c': ('Dedwebosid', 'Delta Disphenoidal Biomnisnub Decachoron',
        ''),
    'kidecaic_region_04_120v_560c': ('Debosid', 'Delta Biomnisnub Decachoron',
        ''),
    'kidecaic_region_05_120v_560c': ('Ebosid', 'Epsilon Biomnisnub Decachoron',
        ''),
    'kidecaic_region_06_120v_560c': ('Bebosid', 'Beta Biomnisnub Decachoron',
        ''),
    'kidecaic_region_07_120v_680c': ('Edwebosid', 'Epsilon Disphenoidal Biomnisnub Decachoron',
        ''),
    'kidecaic_region_08_120v_680c': ('Gadwebosid', 'Gamma Disphenoidal Biomnisnub Decachoron',
        ''),
    'kidecaic_region_09_120v_680c': ('Adwebosid', 'Alpha Disphenoidal Biomnisnub Decachoron',
        ''),
    'kidecaic_region_21_120v_680c': ('Bedwebosid', 'Beta Disphenoidal Biomnisnub Decachoron',
        ''),
    'kidecaic_wall_10_120v_380c': ('Apybosid', 'Alpha Pyramidic Biomnisnub Decachoron',
        ''),
    'kidecaic_wall_11_120v_440c': ('Gabybosid', 'Gamma Bipyramidic Biomnisnub Decachoron',
        ''),
    'kidecaic_wall_12_120v_500c': ('Thepybosid', 'Theta Pyramidic Biomnisnub Decachoron',
        ''),
    'kidecaic_wall_13_120v_500c': ('Zepybosid', 'Zeta Pyramidic Biomnisnub Decachoron',
        'Its edges at a vertex are 56688,44,3^7; the list has 56668,44,3^7.'),
    'kidecaic_wall_14_120v_380c': ('Depybosid', 'Delta Pyramidic Biomnisnub Decachoron',
        ''),
    'kidecaic_wall_15_120v_380c': ('Gapybosid', 'Gamma Pyramidic Biomnisnub Decachoron',
        ''),
    'kidecaic_wall_16_120v_380c': ('Bepybosid', 'Beta Pyramidic Biomnisnub Decachoron',
        ''),
    'kidecaic_wall_17_120v_440c': ('Debybosid', 'Delta Bipyramidic Biomnisnub Decachoron',
        ''),
    'kidecaic_wall_18_120v_440c': ('Abybosid', 'Alpha Bipyramidic Biomnisnub Decachoron',
        ''),
    'kidecaic_wall_19_120v_500c': ('Hepybosid', 'Eta Pyramidic Biomnisnub Decachoron',
        ''),
    'kidecaic_wall_20_120v_500c': ('Epybosid', 'Epsilon Pyramidic Biomnisnub Decachoron',
        'Its edges at a vertex are 56688,44,3^7; the list has 56668,44,3^7.'),
    'kidecaic_wall_23_120v_440c': ('Bebybosid', 'Beta Bipyramidic Biomnisnub Decachoron',
        ''),
    'iodecaic_region_01_120v_500c': ('Gosbid', 'Great Omnisnub Bidecachoron',
        "First named Dawosbid (Disphenoidal Omnisnub Bidecachoron); the list's earlier Gosbid is now Mosbid."),
    'iodecaic_wall_02_120v_260c': ('Bipyosbid', 'Bipyramidal Omnisnub Bidecachoron',
        ''),
    'kidecaic_line_25_120v_200c': ('Sawbosid', 'Small Antiwedged Biomnisnub Decachoron',
        ''),
    'kidecaic_line_26_120v_200c': ('Gawbosid', 'Great Antiwedged Biomnisnub Decachoron',
        "The list gives it no degrees of variation; the atlas finds one (it lies on a curve that three of the map's walls contain)."),
}

# the named entries of the original page whose names changed (old heading -> (name, full name))
RENAMED = {"Sabosid": ("Abosid", "Alpha Biomnisnub Decachoron"),
           "Mebosid": ("Zebosid", "Zeta Biomnisnub Decachoron"),
           "Gabosid": ("Hebosid", "Eta Biomnisnub Decachoron"),
           "Gosbid": ("Mosbid", "Medial Omnisnub Bidecachoron")}


def given(name):
    """(short, full, note) for an atlas name (with or without the _NNNv_NNNc ending), or None."""
    for k, v in GIVEN.items():
        if name == k or k.startswith(name + "_") or name.startswith(k):
            return v
    return None


# The unnamed kicontic and iocontic shapes, named from their kidecaic / iodecaic counterparts: -bid becomes -bic and
# -sid becomes -sc, as the listed pairs (Sosbid / Sosbic, Sabosid / Sabosc) (2026-11-16; -sid fixed 2026-11-20). Counterparts: the same edges at a vertex by how many cells meet there (the contic counts are
# 1152/120 = 9.6 times the decaic ones); where several decaic shapes share those, the one nearest on the map (the two maps
# are laid out alike: every pair matched this way is within 0.4 of each other in beta, every other candidate 0.66 or
# more away). Full names: Decachoron -> 48, as the listed contic snubs (Small Biomnisnub 48, Small Omnisnub Bi48).
CONTIC_FROM_DECAIC = {
    "kicontic_region_02_1152v_5280c": "Gabosid",
    "kicontic_region_03_1152v_5280c": "Debosid",
    "kicontic_region_07_1152v_5280c": "Ebosid",
    "kicontic_region_08_1152v_5280c": "Bebosid",
    "kicontic_region_09_1152v_6432c": "Dedwebosid",
    "kicontic_region_10_1152v_6432c": "Bedwebosid",
    "kicontic_region_11_1152v_6432c": "Zedwebosid",
    "kicontic_region_12_1152v_6432c": "Edwebosid",
    "kicontic_region_13_1152v_6432c": "Adwebosid",
    "kicontic_region_14_1152v_6432c": "Gadwebosid",
    "kicontic_wall_02_1152v_3552c": "Apybosid",
    "kicontic_wall_03_1152v_3552c": "Depybosid",
    "kicontic_wall_07_1152v_3552c": "Gapybosid",
    "kicontic_wall_08_1152v_3552c": "Bepybosid",
    "kicontic_wall_23": "Hepybosid",
    "kicontic_wall_24": "Abybosid",
    "kicontic_line_25": "Sawbosid",
    "kicontic_line_26": "Gawbosid",
    # (found by the kicontic region closure check, 2026-11-16: contic_atlas/kicontic_closure.md)
    "kicontic_wall_27": "Gabybosid",
    "kicontic_wall_28": "Thepybosid",
    "kicontic_wall_29": "Zepybosid",
    "kicontic_wall_30": "Debybosid",
    "kicontic_wall_31": "Epybosid",
    "kicontic_wall_32": "Bebybosid",
    "iocontic_region_03_1152v_4704c": "Gosbid",
    "iocontic_wall_06": "Bipyosbid",
}


def _contic(dname):
    full = next(v[1] for v in GIVEN.values() if v[0] == dname)
    full = full.replace("Bidecachoron", "Bi48").replace("Decachoron", "48")
    cname = dname[:-3] + "sc" if dname.endswith("sid") else dname[:-1] + "c"   # (-bid -> -bic, -sid -> -sc)
    return (cname, full, f"Named from the {'iodecaic' if 'osbid' in dname else 'kidecaic'} {dname}, its "
            "counterpart: the same edges at a vertex, and the nearest of those on the map.")


CONTIC_GIVEN = {k: _contic(v) for k, v in CONTIC_FROM_DECAIC.items()}
# (the listed contic names changed to follow their decaic counterparts: Gosbid -> Mosbid)
CONTIC_RENAMED = {"gosbic": ("Mosbic", "Medial Omnisnub Bi48"),
                  # (the kicontic shapes named on the list, lettered as the list of 2026-12-03 letters them:
                  #  pages/relabel_bosid.py, rename_kicontic.json)
                  "sabosc": ("Abosc", "Alpha Biomnisnub 48"),
                  "mabosc_or_gabosc_1": ("Zebosc", "Zeta Biomnisnub 48"),
                  "mabosc_or_gabosc_2": ("Hebosc", "Eta Biomnisnub 48"),
                  "sigawbosc": ("Sigwebosc", "Small Gyrowedged Biomnisnub 48"),
                  "gigawbosc": ("Gigwebosc", "Great Gyrowedged Biomnisnub 48"),
                  "catbosc": ("Tetbosc", "Tetrahedral Transitional Biomnisnub 48")}


def given_any(name):
    """given() for decaic names, then the contic ones."""
    g = given(name)
    if g:
        return g
    for k, v in CONTIC_GIVEN.items():
        if name == k or k.startswith(name + "_") or name.startswith(k):
            return v
    return None
