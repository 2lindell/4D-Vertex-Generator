"""A new symmetry's definition: copy to symmap/symmetries/<name>.py and fill in (definition.py lists every field).

Before writing it, do GUIDE section 0 on paper: the shapes the symmetry must have, the domain (one tetrahedron, or
sheets and how they glue), and the seeds' coordinates."""
import os

import numpy as np

from symmap.definition import RESEARCH, Symmetry


def surfaces(i):
    """Sheet i's wall surfaces, as polynomial texts in b1..b4 (sqrt(5) etc. allowed)."""
    raise NotImplementedError


def classify(i):
    """Sheet i's classifier: points in b (each summing to 1) -> each one's shape key, None where the hull test fails."""
    def run(points, tol=1e-7):
        raise NotImplementedError
    return run


def shapes():
    """The atlas's shapes: [{"name", "key", "kind", "seed" (beta), "sheet"}]."""
    return []


SYMMETRY = Symmetry(
    name="newsym", family="h4", field="sqrt5",
    sheets=["newsym"],                  # (several: one group name per sheet, and a glue table)
    glue={},                            # {(sheet, face k): (sheet j, face k2, A or None)}
    surfaces=surfaces, classify=classify, shapes=shapes,
    M=np.eye(4).tolist(), perm=None,
    viewer="sheets",
)
