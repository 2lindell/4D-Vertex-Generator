"""A sheet's spec for the exact steps (../a4_atlas/exactspec.Spec), built from a symmetry's definition.

    spec_for(S, i)        -> the Spec of sheet i: the domain's four faces b_k = 0, then every factor of every wall
                             surface (over the field, by Singular, each factorisation checked by multiplying back),
                             duplicates merged; the field's root as Singular's s; the domain map, symmetries and the
                             classifier from the definition

Factorisations are cached in <out_dir>/<name>_factors_<sheet>.json (a surface's text is its key).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import sympy as sp

from .definition import RESEARCH

A4 = os.path.join(RESEARCH, "a4_atlas")
if A4 not in sys.path:
    sys.path.insert(0, A4)


def factor(e, B, d=None):
    """The factors of a polynomial over Q (d None) or the field d (an int for Q(sqrt d), or a symmap.field Field:
    Q(sqrt2, sqrt5) as one root), by Singular's factorize (sympy's factoring over an extension can take hours on a
    quartic). Checked: their product, each to its multiplicity, is the polynomial up to a constant, exactly (in the
    field's s form, crosswise, so no division). -> the factors as sympy text (square roots for s)."""
    from .field import S as s_, field
    F = field(d) if d else None
    ee = F.to_s(e) if F else sp.expand(e)
    gens = list(B) + ([s_] if F else [])
    P = sp.Poly(ee, *gens, domain="QQ").clear_denoms()[1]     # (integer coefficients: Singular trips on b^2*s/2)
    txt = sp.sstr(P.as_expr()).replace("**", "^")
    ring = (f"ring r = (0,s),({','.join(map(str, B))}),dp; minpoly = {F.minpoly};" if F else
            f"ring r = 0,({','.join(map(str, B))}),dp;")
    code = (f"{ring}\npoly f = {txt};\nlist L = factorize(f);\nint i; for (i = 1; i <= size(L[1]); i++) "
            "{ print(L[1][i]); print(\"##\"); print(L[2][i]); print(\"@@\"); }\nquit;\n")
    with tempfile.NamedTemporaryFile("w", suffix=".sing", delete=False) as fh:
        fh.write(code)
    try:
        out = subprocess.run(["Singular", "-q", fh.name], capture_output=True, text=True, check=True).stdout
    finally:
        os.remove(fh.name)
    if "? " in out or "error" in out:
        raise ValueError(f"Singular could not factor {txt[:80]}: {out[:300]}")
    loc_s = {str(b): b for b in B} | ({"s": s_} if F else {})
    facs_s, mult = [], []
    for chunk in out.split("@@"):
        if not chunk.strip():
            continue
        t, m = chunk.split("##")
        f = sp.expand(sp.sympify(t.strip().replace("^", "**"), locals=loc_s))
        if f.free_symbols & set(B):
            facs_s.append(f)
            mult.append(int(m.strip()))
    prod = sp.expand(sp.Mul(*[f ** m for f, m in zip(facs_s, mult)]))
    if F:
        prod = F.to_s(prod)                             # (reduced by the minimal polynomial)
    Pe, Pp = sp.Poly(ee, *B), sp.Poly(prod, *B)
    m = Pe.monoms()[0]
    ce, cp = Pe.coeff_monomial(m), Pp.coeff_monomial(m)
    diff = sp.expand(Pe.as_expr() * cp - Pp.as_expr() * ce)
    if cp == 0 or (F.to_s(diff) if F else diff) != 0:
        raise ValueError(f"Singular's factors of {txt[:80]} do not multiply back to it")
    return [sp.sstr(F.from_s(f) if F else f) for f in facs_s]


def spec_for(S, i):
    import exactspec as ES
    B = ES.B
    sp_ = ES.Spec()
    sp_.group, sp_.sub = S.sheets[i], S.sheets[i]
    from .field import field
    d = S.d
    F = field(d) if d else None
    if F:
        sp_.vars, sp_.extra, sp_.nvar = "b1,b2,b3,b4,s", F.minpoly, 5
        sp_.root, sp_.rootval, sp_.minpoly = F.root, F.rootval, F.minpoly
        sp_.to_s = F.to_s
    else:
        sp_.vars, sp_.extra, sp_.nvar = "b1,b2,b3,b4", "", 4
        sp_.root, sp_.rootval, sp_.minpoly = sp.sqrt(2), 2 ** 0.5, "s^2-2"   # (unused over Q)
    sp_.perm = S.perm
    sp_.syms = S.syms if S.syms is not None else ([S.perm] if S.perm else [])
    sp_.tags = S.tags
    sp_.M = np.asarray(S.M, float) if S.M is not None else np.eye(4)
    names, exprs = [f"b{k + 1}" for k in range(4)], list(B)
    cpath = S.out(f"factors_{i}")
    try:
        cache = json.load(open(cpath))
    except (FileNotFoundError, ValueError):
        cache = {}
    loc = {f"b{k + 1}": B[k] for k in range(4)}
    for text in S.surfaces(i):
        e = sp.expand(sp.sympify(text, locals={**loc, "sqrt": sp.sqrt}))
        if not (e.free_symbols & set(B)):
            continue
        if text not in cache:
            cache[text] = factor(e, B, d)
            os.makedirs(os.path.dirname(cpath), exist_ok=True)
            json.dump(cache, open(cpath, "w"), indent=0)
        for ftext in cache[text]:
            fac = sp.expand(sp.sympify(ftext, locals={**loc, "sqrt": sp.sqrt}))
            if not fac.free_symbols & set(B) or any(ES.same_surface(fac, g) for g in exprs):
                continue
            names.append(f"{S.sheets[i]}: {sp.sstr(fac)[:60]}")
            exprs.append(fac)
    sp_.names, sp_.exprs = names, exprs
    sp_.classify = S.classify(i)
    return sp_
