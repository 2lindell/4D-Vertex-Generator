"""The accepted names of the F4 (icoic / contic) family's shapes, from the lists the project was given: name ->
(full name, the other symmetries it is also isogonal under)."""

ICOIC = {
    "ico": ("Icositetrachoron", "Kiicoic, Icopyritic, Toxitic, Tessic, Kitessic, Demitessic, Kidemitessic, Tessipyritic"),
    "rico": ("Rectified Icositetrachoron", "Kiicoic, Icopyritic, Toxitic, Tessic, Kitessic, Demitessic, Kidemitessic, Tessipyritic"),
    "sidpii": ("Small Disprismatoicositetricositetrachoron", "Spic"),
    "tico": ("Truncated Icositetrachoron", "Kiicoic, Icopyritic, Tessic, Kitessic, Demitessic"),
    "srico": ("Small Rhombated Icositetrachoron", "Kiicoic, Icopyritic, Toxitic"),
    "icoi": ("Icositetricositetrachoron", "Cont"),
    "grico": ("Great Rhombated Icositetrachoron", "Kiicoic, Icopyritic"),
    "prico": ("Prismatorhombated Icositetrachoron", "Kiicoic, Icopyritic"),
    "gidpii": ("Great Disprismatoicositetricositetrachoron", "Gippic"),
}
CONTIC = {
    "bicont": ("Bitetracontoctachoron", "Kicontic, Iocontic, Oxitic"),
    "spic": ("Small Prismatotetracontoctachoron", "Icoic, Kiicoic, Kicontic, Iocontic, Icopyritic, Toxitic, Oxitic"),
    "bamic": ("Biambo48", "Kicontic, Iocontic, Oxitic"),
    "cont": ("Tetracontoctachoron", "Kicontic, Iocontic, Icoic, Kiicoic, Icopyritic, Toxitic, Oxitic"),
    "bipec": ("Biprismato48", "Kicontic, Iocontic, Oxitic"),
    "bitec": ("Bitruncato48", "Kicontic, Iocontic"),
    "bimtec": ("Bimesotruncato48", "Kicontic, Iocontic, Oxitic"),
    "sabric": ("Small Birhombato48", "Kicontic, Iocontic, Oxitic"),
    "mabric": ("Medial Birhombato48", "Kicontic, Iocontic, Oxitic"),
    "gabric": ("Great Birhombato48", "Kicontic, Iocontic, Oxitic"),
    "respic": ("Rectified Spic", "Kicontic, Iocontic, Oxitic"),
    "recont": ("Rectified Cont", "Kicontic, Iocontic, Oxitic"),
    "gippic": ("Great Prismatotetracontoctachoron", "Icoic, Iocontic"),
    "sabiparc": ("Small Biprismatorhombato48", "Kicontic, Iocontic"),
    "mabiparc": ("Medial Biprismatorhombato48", "Kicontic, Iocontic"),
    "gabiparc": ("Great Biprismatorhombato48", "Kicontic, Iocontic"),
    "tabiparc": ("Transitional Biprismatorhombato48", "Kicontic, Iocontic"),
    "tispic": ("Truncated Spic", "Kicontic, Iocontic"),
    "sobcotic": ("Small Bicantitruncato48", "Kicontic, Iocontic"),
    "mobcotic": ("Medial Bicantitruncato48", "Kicontic, Iocontic"),
    "gobcotic": ("Great Bicantitruncato48", "Kicontic, Iocontic"),
    "tabcatic": ("Transitional Bicantitruncato48", "Kicontic, Iocontic"),
    "ticont": ("Truncated Cont", "Kicontic, Iocontic"),
    "sabotic": ("Small Biomnitruncato48", ""),
    "gabotic": ("Great Biomnitruncato48", ""),
    "catbotic": ("Cubic Transitional Biomnitruncato48", ""),
    "pitbotic": ("Prismatic Transitional Biomnitruncato48", ""),
}
KICONTIC = {
    # (the names follow the current kidecaic ones, -sid -> -sc; exactspec.NEW_NAMES)
    "snoc": ("Snub Tetracontoctachoron", "Kiicoic, Oxitic"),
    "abosc": ("Alpha Biomnisnub 48", ""), "bebosc": ("Beta Biomnisnub 48", ""), "gabosc": ("Gamma Biomnisnub 48", ""),
    "apbosc": ("Antipodial Biomnisnub 48", ""), "debosc": ("Delta Biomnisnub 48", ""),
    "adwebosc": ("Alpha Disphenoidal Biomnisnub 48", ""), "bedwebosc": ("Beta Disphenoidal Biomnisnub 48", ""),
    "ebosc": ("Epsilon Biomnisnub 48", ""), "zebosc": ("Zeta Biomnisnub 48", ""), "hebosc": ("Eta Biomnisnub 48", ""),
    "gadwebosc": ("Gamma Disphenoidal Biomnisnub 48", ""), "dedwebosc": ("Delta Disphenoidal Biomnisnub 48", ""),
    "edwebosc": ("Epsilon Disphenoidal Biomnisnub 48", ""), "zedwebosc": ("Zeta Disphenoidal Biomnisnub 48", ""),
    "apybosc": ("Alpha Pyramidic Biomnisnub 48", ""),
    "sigawbosc": ("Small Gyrowedged Biomnisnub 48", ""), "gigawbosc": ("Great Gyrowedged Biomnisnub 48", ""),
    "catbosc": ("Cubic Transitional Biomnisnub 48", ""), "petbosc": ("Prismatic Transitional Biomnisnub 48", ""),
    "bepybosc": ("Beta Pyramidic Biomnisnub 48", ""), "abybosc": ("Alpha Bipyramidic Biomnisnub 48", ""),
    "gapybosc": ("Gamma Pyramidic Biomnisnub 48", ""), "depybosc": ("Delta Pyramidic Biomnisnub 48", ""),
    "epybosc": ("Epsilon Pyramidic Biomnisnub 48", ""), "zepybosc": ("Zeta Pyramidic Biomnisnub 48", ""),
    "hepybosc": ("Eta Pyramidic Biomnisnub 48", ""), "bebybosc": ("Beta Bipyramidic Biomnisnub 48", ""),
    "gabybosc": ("Gamma Bipyramidic Biomnisnub 48", ""), "thepybosc": ("Theta Pyramidic Biomnisnub 48", ""),
    "debybosc": ("Delta Bipyramidic Biomnisnub 48", ""),
    "sawbosc": ("Small Antiwedged Biomnisnub 48", ""), "gawbosc": ("Great Antiwedged Biomnisnub 48", ""),
}
IOCONTIC = {
    "sosbic": ("Small Omnisnub Bi48", ""), "mosbic": ("Medial Omnisnub Bi48", ""), "gosbic": ("Great Omnisnub Bi48", ""),
    "catosbic": ("Cubic Transitional Omnisnub Bi48", ""), "petosbic": ("Prismatic Transitional Omnisnub Bi48", ""),
    "bipyosbic": ("Bipyramidic Omnisnub Bi48", ""),
    "gippic": ("Great Prismatotetracontoctachoron", "Icoic, Contic"),
}
ICOPYRITIC = {
    "sadi": ("Snub Disicosatetrachoron", "Tessipyritic, Kidemitessic, Toxitic"),
    "prissi": ("Prismatorhombisnub Icosatetrachoron", "Toxitic"),
    "pysni": ("Pyritosnub Icositetrachoron", "a lower-symmetry srico"),
    "pysnapi": ("Pyritosnub Prismatoicositetrachoron", "a lower-symmetry prico"),
}
TOXITIC = {"sebtidi": ("Snub Bitetrahedral Dis24", "a lower-symmetry sebtic")}
OXITIC = {
    "bitac": ("Bitetrahedral 48", ""), "sebtic": ("Snub Bitetrahedral 48", "Toxitic; under toxitic symmetry it is sebtidi"),
    "sabertetic": ("Small Birhombitetratetrahedral 48", "a lower-symmetry sabric"),
    "mabertetic": ("Medial Birhombitetratetrahedral 48", "a lower-symmetry mabric"),
    "gabertetic": ("Great Birhombitetratetrahedral 48", "a lower-symmetry gabric"),
    "totabertetic": ("Triangular Transitional Birhombitetratetrahedral 48", "a lower-symmetry respic"),
    "tetabertetic": ("Tetrahedral Transitional Birhombitetratetrahedral 48", "a lower-symmetry recont"),
    "sabtutic": ("Small Bitruncatotetrahedral 48", ""), "sosbitic": ("Small Omnisnub Bitetrahedral 48", ""),
    "gosbitic": ("Great Omnisnub Bitetrahedral 48", ""),
    "stitosbetic": ("Small Triangular Transitional Omnisnub Bitetrahedral 48", ""),
    "oxitic_line_01": ("Transitional Gyrowedged Omnisnub Bitetrahedral Tetracontoctachoron", ""),
    "awosbitac": ("Antiwedged Omnisnub Bitetrahedral 48", ""), "gywosbitic": ("Gyrowedged Omnisnub Bitetrahedral 48", ""),
    "sidwosbitac": ("Small Disphenoidal Omnisnub Bitetrahedral 48", ""),
    "medwosbitac": ("Medial Disphenoidal Omnisnub Bitetrahedral 48", ""),
    "gidwosbitac": ("Great Disphenoidal Omnisnub Bitetrahedral 48", ""),
    "gitatosbitac": ("Great Triangular Transitional Omnisnub Bitetrahedral 48", ""),
    "tatbitutic": ("Triangular Transitional Bitruncatotetrahedral 48", ""),
    "gabtutic": ("Great Bitruncatotetrahedral 48", ""),
    "mitatosbitac": ("Medial Triangular Transitional Omnisnub Bitetrahedral 48", ""),
    "otosbitac": ("Octahedral transitional Omnisnub Bitetrahedral 48", ""),
    "mosbitic": ("Medial Omnisnub Bitetrahedral 48", ""),
    "snoc_oxitic": ("Snub Tetracontoctachoron, oxitic version", "a lower-symmetry snoc"),
    "gadwosbitac": ("Grand Disphenoidal Omnisnub Bitetrahedral 48", ""),
    "depyosbitac": ("Delta Pyramidic Omnisnub Bitetrahedral 48", ""),   # (proposed 2026-12-02; not on the given list)
}

# (notes added to an entry's text on the Icoic and Contic Isogonals page)
OXITIC_NOTES = {
    "tetabertetic": "The atlas listed it as a wall; it is a curve in the mirror b4 = 0: all 12 of its equations meet the "
                    "mirror in one straight line, b1 + (1 - sqrt2/2)(b2 - b3) = 0, between the mirror walls gabertetic "
                    "and sabertetic.",
    "totabertetic": "The atlas listed it as a wall; it is a curve in the mirror b4 = 0, where stitosbetic's quadric meets "
                    "the mirror, between the mirror walls mabertetic and sabertetic.",
    "tatbitutic": "The atlas listed it as a wall; it is a curve in the mirror b2 = 0: all 5 of its equations meet the "
                  "mirror in one conic, between the mirror walls gabtutic and sabtutic.",
    "depyosbitac": "It was found on the exact 3-sphere map as the wall between two regions the atlas had joined "
                   "(oxitic_region_18 and oxitic_region_19), on the quadric of oxitic_wall_22: the flat moment of a "
                   "diagonal flip, where 288 tetrahedra flatten into squares and 1152 merge in pairs into 576 square "
                   "pyramids. Its name is proposed by the project.",
}
