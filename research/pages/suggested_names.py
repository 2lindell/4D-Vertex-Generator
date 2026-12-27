"""Suggested names for unnamed atlas shapes, deduced from relations to named ones (not on the accepted lists).

The list names each ixoic '... Snub Bitetrahedral 240' that is also ixitic with an ixitic twin '... Snub Bitetrahedral
Dis120' (Sobted / Sabtedy, Sagybted / Sagyptady, Gypsobted / Gypsobtady, Petsobted / Petsobtady, Awosbited /
Awosbitdy, ...). hyic_atlas/ixitic_relations.py finds three more ixoic shapes that are the same polytope as an unnamed
ixitic one (same vertices, same edges at each valence, the stabilising half-turn not in ixitic); their twins get the
same treatment here.
"""

# (atlas name -> (suggested short name, suggested full name, why))
SUGGESTED = {
    "ixitic_wall_01": ("Tetsobtady", "Tetrahedral Transitional Snub Bitetrahedral Dis120",
                       "Suggested from ixoic Tetsobted (1440 vertices), which is this wall's polychoron where its two "
                       "orbits of 120 etuts become equal and its symmetry doubles to ixoic (beta = (0.443263, 0.113474, "
                       "0.443263, 0) in sheet 5); the list's other ixoic and ixitic twins are named the same way."),
}

# (atlas name -> note on a relation that does not give a name)
RELATED = {
}
