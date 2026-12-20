"""The exact curves and points of a curved A4 map, by computer algebra (Singular), with no grid and no seed search.

  1. curves: for every pair of surfaces (the four mirrors among them), the prime components of the ideal (S, T)
     (Singular's minAssChar, characteristic sets; minAssGTZ stalls on a few pairs): each one an irreducible curve, given by its reduced Groebner basis, so the same curve
     found from several pairs is recognised exactly. Each curve's surfaces: every surface lying in its ideal (its
     polynomial reduces to 0), decided exactly.
  2. points: on each curve, where every surface not containing it crosses it (the ideal of the curve and the surface,
     0-dimensional), and the curve's critical points for a generic linear function L (the 4x4 minors of its Jacobian
     with grad L and (1,1,1,1)), which are its singular points and a point on every closed loop of it. Each solved
     to 30 digits (solve.lib); the real ones in the chamber (beta >= 0, sum 1) kept.

A curve has a real stretch in the chamber only if it has a point here: a stretch either ends on the chamber's
boundary (a crossing with a mirror) or is a closed loop (where L has a minimum).

    python a4_curves.py kidecaic        (a4_curves_<group>.json)
"""
from __future__ import annotations

import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from datapath import DP  # noqa: E402  (F4 data in f4_atlas/exact)
import a4_pieces as P  # noqa: E402

L2 = "b1+2*b2+3*b3+5*b4"   # (a generic linear function: only to tell whether a curve enters the chamber)
L = "b1+b4"     # (the linear function whose critical points are added: swap-symmetric, so a curve's and its swap
                #  image's are each other's images; constant on no curve of the map but the chamber edge b1 = b4 = 0)


def sing(script, timeout=None):
    with tempfile.NamedTemporaryFile("w", suffix=".sing", delete=False) as f:
        f.write(script + "\nquit;\n")
        path = f.name
    try:
        def cap():
            import resource
            m = int(float(os.environ.get("A4_SING_GB", "5")) * 2 ** 30)
            resource.setrlimit(resource.RLIMIT_AS, (m, m))
        r = subprocess.run(["Singular", "-q", path], capture_output=True, text=True, timeout=timeout, preexec_fn=cap)
    finally:
        os.unlink(path)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    if "   ? " in r.stdout or "   ? " in r.stderr:
        # (Singular prints an error and goes on: a polynomial it could not read would drop out of every pair)
        bad = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("   ? ")]
        raise RuntimeError("Singular: " + " | ".join(bad[:6]))
    return r.stdout


def whole(key):
    """a curve kept whole (A4_WHOLE_PAIR): its ideal written as its pair's equations, the generator 0 first."""
    return key.startswith("0,")


def G_of(key):
    """Singular: the curve's ideal G, with its reduced basis unless kept whole (whose basis is not needed)."""
    return f"ideal G = ideal({key});" if whole(key) else f"ideal G = std(ideal({key}));"


def poly_str(e):
    return sp.sstr(sp.expand(e)).replace("**", "^")


VARS, EXTRA, NVAR = "b1,b2,b3,b4", "", 4      # (set from exactspec: F4 adds s = sqrt2, s^2 - 2 in every ideal)
KEEP = None
TAGS = None                                   # (per surface, its chambers of the domain (exactspec.Spec.tags), or None)
HEAD = 'ring r=0,(b1,b2,b3,b4),dp; option(redSB); LIB "primdec.lib";\n'


ROOT, ROOTVAL, MINPOLY = sp.sqrt(2), 2 ** 0.5, "s^2-2"   # (the field's square root s; set from the spec)


def set_spec(sp_):
    global VARS, EXTRA, NVAR, KEEP, HEAD, L, TAGS, ROOT, ROOTVAL, MINPOLY
    VARS, NVAR, KEEP, L = sp_.vars, sp_.nvar, sp_.keep_point, sp_.L
    ROOT, ROOTVAL, MINPOLY = sp_.root, sp_.rootval, sp_.minpoly
    TAGS = None if sp_.tags is None else [set(x) for x in sp_.tags]
    EXTRA = ("," + sp_.extra) if sp_.extra else ""
    HEAD = f'ring r=0,({VARS}),dp; option(redSB); LIB "primdec.lib";\n'


def ring():
    return f"ring r=0,({VARS}),dp; option(redSB);"


def crit_expr():
    """The critical points of L along the curve G, and its singular points: the 4x4 minors of its Jacobian in
    b1..b4 (not s) with grad L and (1,1,1,1)."""
    return ("matrix JT[4][size(G)+2]; for(jj=1;jj<=4;jj++){ for(ii=1;ii<=size(G);ii++){ JT[jj,ii]=diff(G[ii],var(jj)); } "
            f"JT[jj,size(G)+1]=diff({L},var(jj)); JT[jj,size(G)+2]=1; }} ideal CR = minor(JT,4);")


def keep(z):
    if KEEP is not None:
        return KEEP(z)
    return max(abs(v.imag) for v in z[:4]) <= 1e-20 and min(v.real for v in z[:4]) >= -1e-20


HARD = set()           # (pairs known not to finish whole: their swap image is used first when it is done)
POINT_CACHE = None   # (each curve's points as solved, kept across runs)
SYMS = []        # (the domain's symmetries as permutations of b1..b4, each with every surface's image's index)
PAIR_CACHE = None      # (each pair's components, kept as they are found: a rerun redoes only the pairs not done)


def shadow_pair(p, q, i, j, log=print):
    """A pair over Q(sqrt2) too hard to decompose whole: by its shadows. The resultants of p and q in b4 and in b1
    (every curve of theirs is over a factor of one of them; a line through the corner b4 = 1 is over a point of the
    first, so the second) factored over Q(sqrt2); each factor's piece, the ideal (p, q, factor), decomposed (minAssGTZ,
    two minutes), or else its top-dimensional radical part taken (equidimMax, radical): the curve over an irreducible
    factor, one curve when a generic point of the factor lifts to one common point. Each written over Q with s."""
    import subprocess as _sp
    PR = f'ring r=(0,s),(b1,b2,b3,b4),dp; minpoly={MINPOLY}; option(redSB); LIB "primdec.lib";'
    body = [PR, f"poly p = {p}; poly q = {q};", "list F; int c; int e; poly R;",
            'for(e=1;e<=2;e++){ if(e==1){R=resultant(p,q,b4);} else {R=resultant(p,q,b1);} F=factorize(R); '
            'for(c=1;c<=size(F[1]);c++){ if(deg(F[1][c])>0){ print("F "+string(cleardenom(F[1][c]))); } } }']
    try:
        out = sing("\n".join(body), timeout=600)
    except _sp.TimeoutExpired:
        return None
    facs = sorted({ln[2:].strip() for ln in out.splitlines() if ln.startswith("F ")})
    comps = []
    for f in facs:
        got = None
        # (A4_SHADOW_LIFT=1: the lift first, GTZ after; over Q(sqrt2, sqrt5) GTZ almost never finished a factor in its
        #  two minutes and the lift then did, so the two minutes were lost on every factor)
        order = ("L = minAssGTZ(I);", "LIFT", "L = list(radical(equidimMax(I)));")
        if os.environ.get("A4_SHADOW_LIFT") == "1":
            order = ("LIFT", "L = minAssGTZ(I);", "L = list(radical(equidimMax(I)));")
        for how in order:
            if how == "LIFT":
                # (the curve over an irreducible factor f of the resultant in b4 when it lies over f one to one: an
                #  element a*b4 - c of the pair's ideal with a not vanishing on f gives b4 = c/a there, and
                #  (f, a*b4 - c) saturated by a is the curve's prime ideal (its ring is that of f with a inverted, a
                #  domain); kept only if p and q lie in it)
                v = "b4" if "b4" not in f else "b1"
                rest = [w for w in ("b1", "b2", "b3", "b4") if w != v]
                body = [PR.replace("(b1,b2,b3,b4),dp", f"({v},{','.join(rest)}),(dp(1),dp(3))"),
                        f"poly p = {p}; poly q = {q}; poly f = {f};",
                        f"ideal F0 = std(ideal(f)); ideal J = std(sat(std(ideal(p,q,f)), {'*'.join(rest)})); int k; poly g; "
                        "poly a; matrix Co; ideal K;",
                        f"for(k=1;k<=size(J);k++){{ if(deg(J[k],intvec(1,0,0,0))==1){{ Co=coeffs(J[k],{v}); "
                        "if(reduce(Co[2,1],F0)!=0){ g=J[k]; a=Co[2,1]; break; } } }",
                        'if(g!=0){ K=std(sat(ideal(f,g),a)); if(dim(K)==2 && reduce(p,K)==0 && reduce(q,K)==0){ '
                        'for(k=1;k<=size(K);k++){ K[k]=cleardenom(K[k]); } print("P "+string(K)); } }']
                try:
                    r_ = [ln[2:].strip() for ln in sing("\n".join(body), timeout=600).splitlines()
                          if ln.startswith("P ")]
                except _sp.TimeoutExpired:
                    continue
                if r_:
                    got = r_
                    log(f"  pair ({i}, {j}): the curve over a factor lifted ({v} rational on it)")
                    break
                continue
            body = [PR, f"poly p = {p}; poly q = {q}; poly f = {f};", "ideal I = std(ideal(p,q,f)); list L; int c; int k; ideal G;",
                    f'if(dim(I)==2){{ {how} for(c=1;c<=size(L);c++){{ G=std(L[c]); if(dim(G)==2){{ '
                    'for(k=1;k<=size(G);k++){ G[k]=cleardenom(G[k]); } print("P "+string(G)); } } }']
            try:
                got = [ln[2:].strip() for ln in sing("\n".join(body), timeout=120 if "GTZ" in how else 900).splitlines()
                       if ln.startswith("P ")]
                if "equidim" in how:
                    log(f"  pair ({i}, {j}): the curve over a factor taken as its radical top part (not decomposed)")
                break
            except _sp.TimeoutExpired:
                continue
        if got is None:
            return None
        comps += got
    # (each over Q with s a variable: the same reduced basis a pair decomposed whole gives)
    body = [HEAD, "ideal G; int k;"]
    for c in sorted(set(comps)):
        body.append(f"G = std(ideal({c}{EXTRA})); if(dim(G)==2){{ print(\"C {i} {j} \"+string(G)); }}")
    try:                                    # (a timeout here fails this pair only: before, it escaped the worker and
        return sing("\n".join(body), timeout=int(os.environ.get("A4_FINAL_LIMIT", "600")))   # the main loop stopped
        #                                     saving every pair after it. A4_FINAL_LIMIT: its time, in seconds)
    except _sp.TimeoutExpired:
        log(f"  pair ({i}, {j}): its curves' bases not written within ten minutes")
        return None


def curves(polys, log=print):
    """Stage 1: every pair's components, deduplicated; each curve's surfaces."""
    n = len(polys)
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import subprocess as _sp
    cache_path = PAIR_CACHE
    cache = json.load(open(cache_path)) if cache_path and os.path.exists(cache_path) else {}
    old = cache.get("polys") or []
    # (surfaces appended to the list (ixoic: the walls each sheet lacked, carried across the mirrors): every pair of
    #  the earlier ones keeps its components, and each curve's surfaces are tested against the new ones only)
    n_prev = len(old) if old and polys[:len(old)] == old else 0
    if old != polys:
        cache = {"polys": polys, "pairs": cache.get("pairs", {}) if n_prev else {}, "hard": cache.get("hard", [])}
    on_path = PAIR_CACHE.replace("_pairs.json", "_on.json") if PAIR_CACHE else None
    if on_path and os.path.exists(on_path):
        # (the surfaces its curves were tested against, written before anything else: a run stopped after the pairs'
        #  cache took the longer list must not take the cached curves' surfaces as tested against all of it)
        oc0 = json.load(open(on_path))
        if "_n" not in oc0 or (old and old != polys and not n_prev):
            oc0 = {} if (old and old != polys and not n_prev) else dict(oc0, _n=n_prev if n_prev else len(old or polys))
            json.dump(oc0, open(on_path + ".tmp", "w"))
            os.replace(on_path + ".tmp", on_path)
    HARD.update(map(tuple, cache.get("hard", [])))

    def swapped(i, j):
        """Pair (i, j)'s components as a symmetry's image of its image pair's, if that one is done (the symmetries
        are involutions: the image pair's components carried by the same permutation)."""
        for perm, of in SYMS:
            a, b = sorted((of[i], of[j]))
            src = cache["pairs"].get(f"{a},{b}")
            if src is not None and (a, b) != (i, j):
                break
        else:
            return None
        img = ",".join(f"b{perm[k] + 1}" for k in range(4)) + (",s" if NVAR == 5 else "")
        body = [HEAD, f"map w = r, {img};", "ideal G; ideal I0;"]
        for ln in src.splitlines():
            if ln.startswith("C "):
                body.append(f'I0 = ideal({ln.split(" ", 3)[3]}); G = std(w(I0)); print("C {i} {j} "+string(G));')
        log(f"  pair ({i}, {j}): the swap image of pair ({a}, {b})")
        return sing("\n".join(body), timeout=600)

    def pair(ij):
        """One pair's components: characteristic sets (minAssChar) within a minute, else Gianni-Trager-Zacharias
        (minAssGTZ) within ten, else by shadows (shadow_pair); a pair none finishes is reported, never left out."""
        i, j = ij
        if f"{i},{j}" in cache["pairs"]:
            return cache["pairs"][f"{i},{j}"], None
        # (a pair whose swap image pair is already done: its curves are those, carried by the swap, exactly)
        if SYMS:
            r = swapped(i, j)
            if r is not None:
                return r, None
        # (A4_GTZ_LIMIT: Gianni-Trager-Zacharias's time before the shadows; over Q(sqrt2, sqrt5) it seldom finishes a
        #  pair characteristic sets could not, and ten minutes a hard pair held each worker up)
        # (A4_WHOLE_PAIR=1: a pair characteristic sets cannot split within their minute is kept whole, one curve
        #  of all its pieces (its ideal with the field's equation, reduced), not split by GTZ or by its shadows: over
        #  Q(sqrt2, sqrt5) those took hours a pair (ixoic), the whole pair's basis about a minute. Later steps take
        #  such a curve as it is: a surface holding one of its pieces is marked degenerate on it, its isolated
        #  crossings with the others solved all the same (points), and each traced arc gets the surfaces it lies on
        #  (a4_arcs))
        if os.environ.get("A4_WHOLE_PAIR") in ("1", "force"):        # ("force": every pair whole, for testing)
            body = [HEAD, f"poly p = {polys[i]};", f"poly q = {polys[j]};", "list L; int c; ideal G;",
                    f'L = minAssChar(ideal(p,q{EXTRA})); for(c=1;c<=size(L);c++){{G=std(L[c]); '
                    f'if(dim(G)==2){{print("C {i} {j} "+string(G));}}}}']
            try:
                if os.environ.get("A4_WHOLE_PAIR") == "1":
                    return sing("\n".join(body), timeout=60), None
            except _sp.TimeoutExpired:
                pass
            # (written as its own equations, no basis: on a few pairs even the whole basis took over an hour. The
            #  generator 0 first marks it whole (WHOLE): the later steps add a surface or a level to it, a system of
            #  points, and never need its basis; its surfaces are the pair's own, and each arc's more (a4_arcs))
            log(f"  pair ({i}, {j}): kept whole")
            return f"C {i} {j} 0,{polys[i]},{polys[j]}{EXTRA}\n", None
        for how, limit in (("minAssChar", 60), ("minAssGTZ", int(os.environ.get("A4_GTZ_LIMIT", "600")))):
            body = [HEAD, f"poly p = {polys[i]};", f"poly q = {polys[j]};", "list L; int c; ideal G;",
                    f'L = {how}(ideal(p,q{EXTRA})); for(c=1;c<=size(L);c++){{G=std(L[c]); '
                    f'if(dim(G)==2){{print("C {i} {j} "+string(G));}}}}']
            try:
                return sing("\n".join(body), timeout=limit), None
            except _sp.TimeoutExpired:
                continue
        if EXTRA:
            r = shadow_pair(polys[i], polys[j], i, j, log)
            if r is not None:
                return r, None
        return "", (i, j)
    jobs = [(i, j) for i in range(n) for j in range(i + 1, n) if TAGS is None or TAGS[i] & TAGS[j]]
    outs, failed = [], []
    # (each pair kept as soon as it is done, in any order: a slow pair holds up no other's saving)
    with ThreadPoolExecutor(4) as ex:
        futs, res = {ex.submit(pair, ij): ij for ij in jobs}, {}
        for k, fu in enumerate(as_completed(futs)):
            (i, j) = futs[fu]
            try:                                    # (one pair's error never stops the others being kept)
                r, bad = fu.result()
            except Exception as e:                  # noqa: BLE001
                r, bad = "", (i, j)
                log(f"  pair ({i}, {j}): {type(e).__name__}: {str(e)[:200]}")
            res[(i, j)] = r
            new_ = f"{i},{j}" not in cache["pairs"]    # (a pair read from the cache is not written again: on ixoic
            if bad:                                    #  sheet 2, 290 MB rewritten per pair, a reload took an hour)
                failed.append(bad)
                log(f"  pair {bad}: no decomposition within the limits")
            else:
                cache["pairs"][f"{i},{j}"] = r
            if (k + 1) % 50 == 0:
                log(f"  pairs: {k + 1}/{len(jobs)}")
            if cache_path and not bad and new_:            # (kept at every pair: a large sheet's pairs take hours; written
                json.dump(cache, open(cache_path + ".tmp", "w"))    #  aside and moved, so a stop mid-write
                os.replace(cache_path + ".tmp", cache_path)         #  never leaves it broken)
    outs = [res[ij] for ij in jobs]                   # (in the pairs' order, as before: the curves' order is kept)
    # (a pair not decomposed is the swap image of another: its curves are that pair's, carried by the swap exactly)
    if failed and SYMS:
        still = []
        for i, j in failed:
            r = swapped(i, j)
            if r is None:
                still.append((i, j))
                continue
            cache["pairs"][f"{i},{j}"] = r
            outs.append(r)
        failed = still
    if cache_path:
        cache["hard"] = sorted(set(map(tuple, cache.get("hard", []))) | set(failed))
        json.dump(cache, open(cache_path, "w"))
    if failed:
        raise RuntimeError(f"pairs not decomposed: {failed}")
    out = "\n".join(outs)
    found, ctag = {}, {}
    for line in out.splitlines():
        if not line.startswith("C "):
            continue
        _, i, j, gens = line.split(" ", 3)
        gs_ = sorted(g.strip() for g in gens.split(","))
        if "0" in gs_:                              # (the mark of a curve kept whole stays first)
            gs_ = ["0"] + [g for g in gs_ if g != "0"]
        key = ",".join(gs_)
        found.setdefault(key, set()).update({int(i), int(j)})
        if TAGS is not None:
            ctag.setdefault(key, set()).update(TAGS[int(i)] & TAGS[int(j)])
    keys = sorted(found)
    log(f"  {len(keys)} distinct curves from {len(jobs)} pairs")
    # (each curve's surfaces, exactly: every polynomial lying in its ideal. Over a field Q(s) in the ring over the
    #  field itself (s a parameter: the ideal's s-equation becomes 0), the same membership; over Q with s a variable
    #  the bases of ixoic sheet 2's 1194 curves ran past 2 hours in one script. In batches, kept as each is done)
    head = (f"ring r=(0,s),(b1,b2,b3,b4),dp; minpoly={MINPOLY}; option(redSB);" if NVAR == 5 else HEAD)
    oc = json.load(open(on_path)) if on_path and os.path.exists(on_path) else {}
    n_on = oc.pop("_n", n)                          # (the surfaces the cached curves were tested against,
    kn = oc.pop("_k", {})                           #  and those of curves tested since)
    on = {}
    todo = []
    for c, key in enumerate(keys):
        t_ = kn.get(key, n_on)
        if whole(key):                              # (a curve kept whole: its pair's surfaces; more per arc, a4_arcs)
            on[c] = sorted(found[key])
        elif key in oc and t_ >= n:
            on[c] = oc[key]
        elif key in oc:
            todo.append((c, t_))                    # (tested against the surfaces added since only)
        else:
            todo.append((c, 0))
    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock()

    def batch(cs):
        body = [head] + [f"poly s{i} = {p};" for i, p in enumerate(polys)] + ["ideal G; int k; string on;"]
        for c, k0 in cs:
            tests = " ".join(f'if(reduce(s{k},G)==0){{on=on+" {k}";}}' for k in range(k0, n))
            body.append(f'G = std(ideal({keys[c]})); on = ""; {tests} print("O {c}"+on);')
        res = {}
        k0s = dict(cs)
        for line in sing("\n".join(body)).splitlines():
            if line.startswith("O "):
                parts = line.split()
                c = int(parts[1])
                res[c] = sorted(set(int(x) for x in parts[2:]) | (set(oc.get(keys[c], [])) if k0s[c] else set()))
        with lock:
            on.update(res)
            oc.update({keys[c]: v for c, v in res.items()})
            kn.update({keys[c]: n for c in res})
            if on_path:
                json.dump(dict(oc, _n=n_on, _k=kn), open(on_path + ".tmp", "w"))
                os.replace(on_path + ".tmp", on_path)
            log(f"  surfaces on curves: {len(on)}/{len(keys)}")
    with ThreadPoolExecutor(int(os.environ.get("A4_POINT_JOBS", "4"))) as ex:
        list(ex.map(batch, [todo[k:k + 20] for k in range(0, len(todo), 20)]))
    return [dict({"ideal": key, "on": on[c]}, **({"tags": sorted(ctag[key])} if TAGS is not None else {}))
            for c, key in enumerate(keys)]


def drop_edges(polys, C, log=print):
    """A curve not decomposed (taken as its radical's top part) can hold a chamber edge (b_i = b_j = 0) as a
    component: there L is constant (b1 = b4 = 0) or the curve's critical points are not finite. The edge is a curve of
    its own (the two faces'), so it is taken out exactly: the curve's ideal saturated by the edge's. A curve so changed
    gets its surfaces again, and one equal to another curve is merged into it."""
    n = len(polys)
    # (first which curves hold an edge at all: every generator zero on it (reduced by the edge's
    #  ideal, the field's equation with it): no basis of the curve.
    #  The bases of all of them in one script ran 6 hours and past Singular's memory on ixoic sheet 2, for 5 curves)
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    pre = [HEAD, "ideal G;"] + [f"ideal E{i}{j} = std(ideal(b{i + 1},b{j + 1}{EXTRA}));" for i, j in edges]
    for c, cur in enumerate(C):
        if whole(cur["ideal"]):
            continue
        pre.append(f"G = ideal({cur['ideal']});")
        for i, j in edges:
            pre.append(f'if(size(reduce(G, E{i}{j}))==0){{ print("H {c}"); }}')
    hit = {int(ln.split()[1]) for ln in sing("\n".join(pre)).splitlines() if ln.startswith("H ")}
    # (over a field Q(s) in the ring over the field itself (s a parameter), the curve's ideal written back with the
    #  field's equation: over Q with s a variable the 17 curves of ixoic sheet 2 holding an edge ran past half an hour)
    fld = NVAR == 5
    head = (f"ring r=(0,s),(b1,b2,b3,b4),dp; minpoly={MINPOLY}; option(redSB); short=0; LIB \"elim.lib\";"
            if fld else HEAD + 'LIB "elim.lib";')
    ext, back = ("", f'+",{MINPOLY}"') if fld else (EXTRA, "")
    body = [head] + [f"poly s{i} = {p};" for i, p in enumerate(polys)] + \
        ["ideal G; ideal E; int ch; int k; string on;"]
    for c, cur in enumerate(C):
        if whole(cur["ideal"]) or c not in hit:     # (kept whole: a chamber edge in it is traced, and kept once, as
            continue                                #  the edge's own arcs)
        body.append(f"G = std(ideal({cur['ideal']})); ch = 0;")
        for i in range(4):
            for j in range(i + 1, 4):
                body.append(f"E = std(ideal(b{i + 1},b{j + 1}{ext})); "
                            f"if(size(reduce(G,E))==0 && size(reduce(E,G))>0){{ G = std(sat(G, E)); ch = 1; }}")
        tests = " ".join(f'if(reduce(s{k},G)==0){{on=on+" {k}";}}' for k in range(n))
        body.append(f'if(ch==1){{ on = ""; {tests} print("E {c} "+string(G){back}); print("O {c}"+on); }}')
    out = sing("\n".join(body))
    new, on = {}, {}
    for line in out.splitlines():
        if line.startswith("E "):
            _, c, g = line.split(" ", 2)
            new[int(c)] = ",".join(sorted(x.strip() for x in g.split(",")))
        elif line.startswith("O "):
            parts = line.split()
            on[int(parts[1])] = sorted(int(x) for x in parts[2:])
    if not new:
        return C
    log(f"  {len(new)} curves held a chamber edge: taken out")
    if fld:
        # (a curve so changed, written over the field, is compared with the curves on the same surfaces there, and
        #  takes the key of one equal to it, so it is merged as over Q: ixoic sheet 0's 4 such curves each equal one)
        cand = [(c, d) for c in new for d, cur in enumerate(C) if d not in new and sorted(cur["on"]) == on[c]]
        if cand:
            chk = [head] + [f'ideal A = std(ideal({new[c]})); ideal B = std(ideal({C[d]["ideal"]})); '
                            f'if(size(reduce(A,B))==0 && size(reduce(B,A))==0){{ print("Q {c} {d}"); }} kill A; kill B;'
                            for c, d in cand]
            for line in sing("\n".join(chk)).splitlines():
                if line.startswith("Q "):
                    _, c, d = line.split()
                    new[int(c)] = C[int(d)]["ideal"]
    out_c, at = [], {}
    for c, cur in enumerate(C):
        cur = dict(cur, ideal=new[c], on=on[c]) if c in new else cur
        if cur["ideal"] in at:
            k = at[cur["ideal"]]
            out_c[k]["on"] = sorted(set(out_c[k]["on"]) | set(cur["on"]))
            if "tags" in cur:
                out_c[k]["tags"] = sorted(set(out_c[k].get("tags", [])) | set(cur["tags"]))
            continue
        at[cur["ideal"]] = len(out_c)
        out_c.append(cur)
    return out_c


NUM = re.compile(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?")


def parse_c(s):
    """A Singular complex number (0.5, -0.5, 0.5-i*0.5, (i*2), ...) as a Python complex."""
    s = s.strip().replace(" ", "").replace("I", "i")
    while s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    if "i" not in s:
        return complex(float(s), 0.0)
    s = s.replace("i*", "1j*").replace("*i", "*1j")
    s = re.sub(r"(?<![\w.])i(?![\w])", "1j", s)
    return complex(eval(s, {"__builtins__": {}}, {}))


def points(polys, C, log=print, digits=30):
    """Stage 2: each curve's points in the chamber (crossings with every surface not on it; critical points of L)."""
    n = len(polys)
    import threading
    lock = threading.Lock()
    pc = POINT_CACHE and os.path.exists(POINT_CACHE) and json.load(open(POINT_CACHE))
    if pc and pc.get("polys") != polys:
        # (surfaces appended to the list: a cached curve keeps its points, and is crossed with the new surfaces
        #  only (each entry's "n": the surfaces it was crossed with); a list otherwise changed is solved again)
        op = pc.get("polys") or []
        if op and polys[:len(op)] == op:
            for v in pc["curves"].values():
                v.setdefault("n", len(op))
            pc["polys"] = polys
        else:
            pc = None
    pc = pc or {"polys": polys, "curves": {}}

    def one(c_cur):
        c, cur = c_cur
        if cur.get("all_known"):
            return ({k: v for k, v in cur.items() if k != "all_known"})
        ent = pc["curves"].get(cur["ideal"]) if not cur.get("crossings_known") else None
        if ent is not None and (ent.get("n", n) >= n or not (ent["points"] or ent["degenerate"])):
            return dict(cur, points=ent["points"], degenerate=ent["degenerate"])   # (one with no point in the
        try:                                                                         #  chamber crosses nothing)
            res = one_(c, cur if ent is None else dict(cur, new_from=ent.get("n", n), cached=ent))
        except RuntimeError as e:
            log(f"  curve {c}: not solved ({str(e)[-200:].strip()})")
            FAILED.append(c)
            return None
        if POINT_CACHE and not cur.get("crossings_known"):
            with lock:
                pc["curves"][cur["ideal"]] = {"points": res["points"], "degenerate": res["degenerate"], "n": n}
                json.dump(pc, open(POINT_CACHE + ".tmp", "w"))      # (written aside and moved: a stop mid-write
                os.replace(POINT_CACHE + ".tmp", POINT_CACHE)       #  leaves the cache as it was)
        return res

    def one_(c, cur):
        body = ['LIB "solve.lib"; LIB "primdec.lib";', ring(),
                G_of(cur["ideal"])]
        body += [f"poly s{i} = {p};" for i, p in enumerate(polys)]
        body.append("ideal J; int i; int k; int ii; int jj; def R; list S;")
        FM = NVAR == 5                  # (every curve over a field Q(s): see run)
        if FM:
            # (a curve kept whole, over a field Q(s): every job's basis over the field itself (ring rx, s a parameter,
            #  b4 eliminated by the chamber's sum; phi takes r's polynomials there), its points by a4_fieldsolve)
            body.append(f"ring rx=(0,s),(b1,b2,b3),dp; minpoly={MINPOLY}; option(redSB); short=0; "
                        f"map phi = r, b1, b2, b3, 1-b1-b2-b3, s; setring r;")
        lin = all(len(re.findall(r"\^|\*b", g)) == 0 for g in cur["ideal"].split(","))
        # (with chambers: only the surfaces of the curve's own chambers cross it where it matters)
        jobs = [] if cur.get("crossings_known") else [(k, f"s{k}") for k in range(n) if k not in cur["on"] and
                                                      (TAGS is None or TAGS[k] & set(cur["tags"]))]
        n_plain = len(body)             # (the script before the critical points' set-up)
        if not lin:
            # (L's critical points on the curve: first on the two lowest surfaces through it, one determinant
            #  det(grad p, grad q, grad L, 1) on the curve (its zeros there hold the curve's critical points, and
            #  maybe a few more where p and q meet otherwise: those only cut an arc); where it vanishes on the whole
            #  curve, every 4 x 4 minor of the curve's own Jacobian)
            two = sorted(cur["on"], key=lambda k: (len(polys[k]), k))[:2]
            rows = "; ".join(f"JQ[jj,{c_ + 1}]=diff(s{k},var(jj))" for c_, k in enumerate(two))
            body.append(f"matrix JQ[4][4]; for(jj=1;jj<=4;jj++){{ {rows}; JQ[jj,3]=diff({L},var(jj)); JQ[jj,4]=1; }} "
                        f"ideal CR = det(JQ);")
            # (where it vanishes on the whole curve, again with two random combinations g1, g2 of the curve's own
            #  generators (their gradients span its normal where it is smooth); where that too vanishes, L is
            #  constant on a component of the curve (one not decomposed): then a generic L2's critical points, only to
            #  tell whether the curve enters the chamber at all ("W": L degenerate on it))
            comb = ("g1=0; g2=0; for(ii=1;ii<=size(G);ii++){ g1=g1+random(-99,99)*G[ii]; g2=g2+random(-99,99)*G[ii]; } "
                    "for(jj=1;jj<=4;jj++){ JQ[jj,1]=diff(g1,var(jj)); JQ[jj,2]=diff(g2,var(jj)); } ")
            if FM:
                # (over the field (rx): the dimension of the critical ideal there, the same as over Q)
                # (the basis of the test that finds the critical ideal 0-dimensional kept (JXD) for the critical
                #  points' own job, which took it again)
                dm = ("setring rx; ideal JX = std(phi(G) + phi(CR)); dcr = dim(JX); if(dcr==0){ ideal JXD = JX; } "
                      "kill JX; setring r;")
                body.append(f"poly g1; poly g2; int tries; int dcr; {dm} "
                            f"while(dcr>0 && tries<2){{ tries++; {comb} CR = det(JQ); {dm} }} "
                            f"if(dcr>0){{ print(\"W crit\"); for(jj=1;jj<=4;jj++){{ {rows}; JQ[jj,3]=diff({L2},var(jj)); }} "
                            f"CR = det(JQ); {dm} "
                            f"if(dcr>0){{ {comb} CR = det(JQ); }} }}")
            else:
                body.append(f"poly g1; poly g2; int tries; J = std(G + CR + ideal(b1+b2+b3+b4-1)); "
                            f"while(dim(J)>0 && tries<2){{ tries++; {comb} CR = det(JQ); "
                            f"J = std(G + CR + ideal(b1+b2+b3+b4-1)); }} "
                            f"if(dim(J)>0){{ print(\"W crit\"); for(jj=1;jj<=4;jj++){{ {rows}; JQ[jj,3]=diff({L2},var(jj)); }} "
                            f"CR = det(JQ); J = std(G + CR + ideal(b1+b2+b3+b4-1)); "
                            f"if(dim(J)>0){{ {comb} CR = det(JQ); }} }}")
            # (the generic L2's critical points first on the two lowest surfaces through the curve: a determinant
            #  of low degree; with the random combinations of the curve's own generators (degree up to 8 on the
            #  ixitic sheets) it reached degree 14 and some 300 solutions, which solve() did not finish in hours)
            jobs.append(("crit", "CR"))
        def run(jobs_, plain=False):
            body_ = list(body[:n_plain] if plain else body)
            for tag, expr in jobs_:
                ex = expr if tag in ("crit", "sing") else f"ideal({expr})"
                sol = (f'R = solve(J, {digits}, 0, "nodisplay"); setring R; '
                       f'for(i=1;i<=size(SOL);i++){{ string t="P {tag}"; for(k=1;k<={NVAR};k++){{t=t+" "+string(SOL[i][k]);}} '
                       f'print(t); }} kill R; setring r; def R;')
                # (a surface holding a piece of a curve kept whole (A4_WHOLE_PAIR) meets it in that piece and in
                #  isolated points on its other pieces: the piece taken out (the meeting saturated by its top-
                #  dimensional part), the points are solved too. For an irreducible curve there are none.
                #  Over a field Q(s) (FM), in the ring over Q(s) itself: there that saturation took 15 s where over Q
                #  with s a variable it ran past 10 minutes, and a crossing's basis 6 s where it took 644 s (ixoic
                #  sheet 0, where the points step held for hours a curve))
                if FM:
                    # (the products reduced in one call per variable: 2.3 times faster than one call each on an
                    #  ixoic sheet 9 critical-point job (96 monomials), the same normal forms)
                    # (over the field: the job's basis in rx, and what a4_fieldsolve needs to solve it: its
                    #  equations, standard monomials, the normal forms of b1..b3 and their products with them; a
                    #  surface holding a piece of the curve has that piece taken out first, as below)
                    emit = (f'print("X {tag}"); print("E {tag} " + string(EQ)); ideal KB = kbase(JX); '
                            f'print("K {tag} " + string(KB)); for(jj=1;jj<=3;jj++){{ '
                            f'print("N {tag} " + string(jj) + " " + string(reduce(var(jj), JX))); '
                            f'ideal MR = reduce(var(jj)*KB, JX); for(ii=1;ii<=size(KB);ii++){{ print("M {tag} " + string(jj) + " " + string(ii) + " " + '
                            f'string(MR[ii])); }} kill MR; }} kill KB;')
                    # (the piece taken out here by saturating the curve by the surface: the curve's other pieces,
                    #  then their crossings with it, where they meet the piece too (points of both). The meeting's
                    #  top-dimensional part (equidimMax), as over Q, ran past 10 minutes on a quartic of ixoic sheet
                    #  0 even over the field; the saturation takes a second)
                    iso_x = ("" if tag in ("crit", "sing") else
                             f' kill EQ; ideal EQ = std(sat(phi(G), phi(EX))) + phi(EX); JX = std(EQ); '
                             f'if(dim(JX)==0 && vdim(JX)>0){{ {emit} }}')
                    # (the singular points from the critical points' basis: where the curve's two gradients are
                    #  parallel every determinant with them vanishes, so they are among the critical points. The
                    #  minors alone took 209 s over the field on an ixoic sheet 0 curve for 12 points)
                    std_ = ("ideal JX; if(defined(JXC)){ JX = std(JXC + phi(EX)); kill JXC; } else { JX = std(EQ); }"
                            if tag == "sing" else
                            "ideal JX; if(defined(JXD)){ JX = JXD; kill JXD; } else { JX = std(EQ); }"
                            if tag == "crit" else "ideal JX = std(EQ);")
                    keep_ = " if(dim(JX)==0){ ideal JXC = JX; }" if tag == "crit" else ""
                    body_.append(
                        f'ideal EX = {ex}; setring rx; ideal EQ = phi(G) + phi(EX); {std_}{keep_} '
                        f'if(dim(JX)==0 && vdim(JX)>0){{ {emit} }} '
                        f'if(dim(JX)>0){{ print("D {tag}");{iso_x} }} kill JX; kill EQ; setring r; kill EX;')
                    continue
                if tag in ("crit", "sing"):
                    iso = ""
                else:
                    iso = f' J = std(sat(J, equidimMax(J))); if(dim(J)==0 && vdim(J)>0){{ {sol} }}'
                body_.append(
                    f'J = std(G + {ex} + ideal(b1+b2+b3+b4-1)); '
                    f'if(dim(J)==0 && vdim(J)>0){{ {sol} }} '
                    f'if(dim(J)>0){{ print("D {tag}");{iso} }}')
            # (A4_POINT_TIMEOUT: seconds for one curve's solve; past it the curve is reported as not solved and the
            #  others go on, each saved as it finishes. Without it a few hard curves held every worker for hours)
            lim = os.environ.get("A4_POINT_TIMEOUT")
            try:
                out = sing("\n".join(body_), timeout=float(lim) if lim else None)
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"timed out after {lim}s") from None
            pts_, deg_ = [], []
            if FM:
                # (a4_fieldsolve in its own process: the worker threads then solve in parallel)
                r_ = subprocess.run([sys.executable, os.path.join(HERE, "a4_fieldsolve.py"), str(sp.N(ROOT, 130)),
                                     str(NVAR)], input=out, capture_output=True, text=True)
                if r_.returncode != 0:
                    raise RuntimeError("a4_fieldsolve: " + r_.stderr[-1500:])
                if r_.stderr.strip():
                    log(f"  curve {c}: a4_fieldsolve: {r_.stderr.strip()[:500]}")
                out = out + "\n" + r_.stdout
            for line in out.splitlines():
                if line.startswith("P "):
                    parts = line.split()
                    z = [parse_c(v) for v in parts[2:2 + NVAR]]
                    if not keep(z):
                        continue
                    x = [v.real for v in z[:4]]
                    pts_.append({"by": parts[1], "beta": [repr(v) for v in x], "exact": parts[2:6]})
                elif line.startswith("D "):
                    deg_.append(line.split()[1])
                elif line.startswith("W "):
                    deg_.append("W")
            return pts_, deg_
        # (first the chamber's faces and L's critical points: a piece of the curve in the chamber reaches the
        #  chamber's boundary or, closed, has a critical point of L; a curve with neither there has no point in the
        #  chamber, and its crossings with the other surfaces (the costly ones) are not needed)
        # (a curve kept whole: where its pieces meet, its singular points (every 2 x 2 minor of its two surfaces'
        #  gradients zero), solved directly. The critical points hold them too, but where L's determinant vanishes on
        #  a piece (degenerate, "W") they are dropped, and the crossing with a surface holding a piece takes out the
        #  points on that piece: ixitic sheet 3, every pair whole, lost the corner where a line of the face b1 = 0
        #  meets the edge b1 = b2 = 0, and with it the line's arcs)
        if cur.get("new_from") is not None:
            # (a cached curve, crossed with the surfaces added since only: its points and critical points kept)
            new = [jb for jb in jobs if isinstance(jb[0], int) and jb[0] >= cur["new_from"]]
            p2, d2 = run(new, plain=True) if new else ([], [])
            old_ = cur["cached"]
            return dict({k: v for k, v in cur.items() if k not in ("new_from", "cached", "crossings_known")},
                        points=old_["points"] + p2, degenerate=old_["degenerate"] + [d for d in d2 if d != "W"])
        if whole(cur["ideal"]):
            a_, b_ = cur["on"][:2]
            dv = ",".join(f"diff(s{k_},b{v + 1})" for k_ in (a_, b_) for v in range(4))     # (in b only: s is the
            jobs.append(("sing", f"minor(matrix(ideal({dv}),2,4),2)"))                    #  field's root)
        first = [jb for jb in jobs if jb[0] in ("crit", "sing") or (isinstance(jb[0], int) and jb[0] < 4)]
        rest = [jb for jb in jobs if jb not in first]
        forced = False
        try:
            pts, deg = run(first)
        except RuntimeError as e:
            # (the critical points too costly (a curve along which its two surfaces touch, ixitic sheet 6): the
            #  crossings alone, the curve taken to enter the chamber (its crossings are then all solved, so nothing
            #  of it is lost but a closed piece inside the chamber crossing no surface), the critical points marked
            #  degenerate as where L is constant on the curve)
            if "timed out" not in str(e) or not any(jb[0] == "crit" for jb in first):
                raise
            log(f"  curve {c}: critical points not solved ({e}); crossings only")
            pts, deg = run([jb for jb in first if jb[0] != "crit"], plain=True)
            deg, forced = deg + ["W", "crit"], True
        if "W" in deg:
            # (L constant on a component: the generic L2's critical points only tell whether the curve enters)
            deg = [d for d in deg if d not in ("W", "crit")] + ["crit"]
            enters = bool(pts)
            pts = [p_ for p_ in pts if p_["by"] != "crit"]
        else:
            enters = bool(pts) or bool(deg)
        enters = enters or forced
        if enters or cur.get("crossings_known"):
            # (without the critical points' set-up: every critical and singular job is in the first run, and the
            #  set-up's dimension tests took 20 s of an ixoic sheet 9 curve's run for nothing)
            p2, d2 = run(rest, plain=True)
            pts, deg = pts + p2, deg + [d for d in d2 if d != "W"]
        elif "crit" in deg:
            deg = []                    # (no point of the curve in the chamber: nothing of it is drawn)
        if cur.get("crossings_known"):
            pts = [p for p in cur["points"] if p["by"] != "crit"] + pts
            deg = [d for d in cur.get("degenerate", []) if d != "crit"] + deg
        res = (dict({k: v for k, v in cur.items() if k != "crossings_known"}, points=pts, degenerate=deg))
        if c % 20 == 0:
            log(f"  curve {c}/{len(C)}: {len(pts)} points in the chamber")
        return res
    from concurrent.futures import ThreadPoolExecutor
    FAILED = []
    with ThreadPoolExecutor(int(os.environ.get('A4_POINT_JOBS', '4'))) as ex:
        out = list(ex.map(one, enumerate(C)))
    if FAILED:
        raise RuntimeError(f"curves not solved (the rest kept in {POINT_CACHE}): {sorted(FAILED)}")
    return out


def meets(C, log=print, digits=30):
    """Where two curves meet: for every two curves sharing a surface, the 0-dimensional ideal of both, solved. A
    vertex of the map is where two of its curves meet; a curve's crossing with a surface does not cover them all (two
    curves on surfaces that both contain one of them, e.g. a chamber edge lying on many surfaces, meet at a point no
    surface crosses the edge at)."""
    from concurrent.futures import ThreadPoolExecutor
    from collections import defaultdict
    live = [c for c, cur in enumerate(C) if cur["points"]]
    on = {c: set(C[c]["on"]) for c in live}
    pairs = defaultdict(list)
    for a in live:
        for b in live:
            if b > a and on[a] & on[b] and (TAGS is None or set(C[a]["tags"]) & set(C[b]["tags"])):
                pairs[a].append(b)
    # (a pair need not be solved when each curve lies on a surface the other neither lies on nor holds a piece of:
    #  every point where they meet then lies on that surface, so it is a crossing of the other curve with it, and
    #  the points step has every such crossing already (a4_oncheck). Only pairs failing that are solved, as a chamber
    #  edge on many surfaces and a curve on two of them. Checked on ixoic sheets 0, 1 and 5 and ixitic sheets 0 and
    #  3: of the 90,000 points the full solve gave for such pairs, every one was in both curves' points already; the
    #  pairs skipped were 72 to 96%. The cache is still keyed by every partner, so earlier results are kept)
    def _deg(c):
        d = C[c].get("degenerate")
        return None if d is None else {int(x) for x in d if str(x).isdigit()}

    def _skip(a, b):
        da, db = _deg(a), _deg(b)
        return da is not None and db is not None and bool(on[b] - on[a] - da) and bool(on[a] - on[b] - db)
    need = {a: [b for b in bs if not _skip(a, b)] for a, bs in pairs.items()}
    log(f"  meets: {sum(map(len, need.values()))} of {sum(map(len, pairs.values()))} pairs to solve")

    import threading
    lock = threading.Lock()
    import hashlib
    # (the cache keyed by a hash of the curve's ideal and its partners' and appended a line per curve: keyed by the
    #  ideals themselves and rewritten whole after each curve, it grew to 4 GB on ixoic sheet 5 and every curve waited
    #  minutes on its rewrite. A cache of the old form is converted once)
    mc_path = POINT_CACHE.replace("_points.json", "_meets.jsonl") if POINT_CACHE else None
    mc = {}
    old_path = mc_path[:-1] if mc_path else None
    if mc_path and not os.path.exists(mc_path) and os.path.exists(old_path):
        with open(mc_path + ".tmp", "w") as f:
            for k, v in json.load(open(old_path)).items():
                f.write(json.dumps({"k": hashlib.sha256(k.encode()).hexdigest(), "v": v}) + "\n")
        os.replace(mc_path + ".tmp", mc_path)
        os.replace(old_path, old_path.replace("_meets.json", "_meets_prehash.json"))
    if mc_path and os.path.exists(mc_path):
        for line in open(mc_path):
            try:
                d = json.loads(line)
            except ValueError:
                continue                       # (a line cut short by a stop mid-write)
            mc[d["k"]] = d["v"]
    mf = open(mc_path, "a") if mc_path else None

    ih = lambda b: hashlib.sha256(C[b]["ideal"].encode()).hexdigest()[:16]     # noqa: E731
    _cv = {}

    def _on_curve(b, p):
        """Is the point p (a cached meet) on curve b: every generator of its ideal zero there, to 1e-6 of its
        gradient (a point of another curve is off by 1e-2 to 1)."""
        import numpy as np
        if b not in _cv:
            import a4_arcs
            _cv[b] = a4_arcs.Curve(C[b]["ideal"])
        x = np.array([float(v) for v in p["beta"]])
        F, J = _cv[b].F(x), _cv[b].Jac(x)
        return bool(np.all(np.abs(F) <= 1e-6 * (np.linalg.norm(J, axis=1) + 1e-12)))

    def _cached(a, ck):
        """The cached meets of curve a with each partner named as it is now, or None to solve them again. A record
        names its partner by the hash of its ideal; one of the old form, by its index, which a sheet whose curves were
        renumbered since (surfaces added) gives to another curve: 252 of sheet 1's 1982 meet points so went to
        curves they are not on, and the arcs ran through them (a line through the chamber, curve 371, joined to two
        points off it). An old record is kept where its point is on the curve it names, else given to the one
        partner it is on; a point on none or on two sends curve a back to be solved."""
        by_h = {ih(b): b for b in pairs[a]}
        out = []
        for rec in mc[ck]:
            if len(rec) == 3:
                b = by_h.get(rec[2])
                if b is None:
                    return None
                out.append((b, rec[1]))
                continue
            b, p = rec
            if b in pairs[a] and _on_curve(b, p):
                out.append((b, p))
                continue
            cand = [c for c in pairs[a] if c != b and _on_curve(c, p)]
            if len(cand) != 1:
                return None
            out.append((cand[0], p))
        return out

    def job(a):
        ck = hashlib.sha256((C[a]["ideal"] + "|" + ";".join(C[b]["ideal"] for b in pairs[a])).encode()).hexdigest()
        if ck in mc:
            got = _cached(a, ck)
            if got is not None:
                return a, got
        body = ['LIB "solve.lib";', ring(),
                G_of(C[a]["ideal"]), "ideal J; int i; int k; int ii; int jj; def R;"]
        if NVAR == 5:
            # (over a field Q(s): in the ring over the field itself, solved by a4_fieldsolve, as the points step)
            body.append(f"ring rx=(0,s),(b1,b2,b3),dp; minpoly={MINPOLY}; option(redSB); short=0; "
                        f"map phi = r, b1, b2, b3, 1-b1-b2-b3, s; setring r;")
        for b in need[a]:
            if NVAR == 5:
                body.append(
                    f'ideal EX = ideal({C[b]["ideal"]}); setring rx; ideal EQ = phi(G) + phi(EX); ideal JX = std(EQ); '
                    f'if(dim(JX)==0 && vdim(JX)>0){{ print("X {b}"); print("E {b} " + string(EQ)); ideal KB = kbase(JX); '
                    f'print("K {b} " + string(KB)); for(jj=1;jj<=3;jj++){{ '
                    f'print("N {b} " + string(jj) + " " + string(reduce(var(jj), JX))); '
                    f'ideal MR = reduce(var(jj)*KB, JX); for(ii=1;ii<=size(KB);ii++){{ print("M {b} " + string(jj) + " " + string(ii) + " " + '
                    f'string(MR[ii])); }} kill MR; }} kill KB; }} kill JX; kill EQ; setring r; kill EX;')
                continue
            body.append(
                f'J = std(G + ideal({C[b]["ideal"]}) + ideal(b1+b2+b3+b4-1)); '
                f'if(dim(J)==0 && vdim(J)>0){{ R = solve(J, {digits}, 0, "nodisplay"); setring R; '
                f'for(i=1;i<=size(SOL);i++){{ string t="P {b}"; for(k=1;k<={NVAR};k++){{t=t+" "+string(SOL[i][k]);}} '
                f'print(t); }} kill R; setring r; def R; }}')
        out = sing("\n".join(body)) if need[a] else ""
        if NVAR == 5 and out:
            r_ = subprocess.run([sys.executable, os.path.join(HERE, "a4_fieldsolve.py"), str(sp.N(ROOT, 130)),
                                 str(NVAR)], input=out, capture_output=True, text=True)
            if r_.returncode != 0:
                raise RuntimeError("a4_fieldsolve: " + r_.stderr[-1500:])
            if r_.stderr.strip():
                log(f"  meets of curve {a}: a4_fieldsolve: {r_.stderr.strip()[:500]}")
            out = r_.stdout
        got = []
        for line in out.splitlines():
            if line.startswith("P "):
                parts = line.split()
                z = [parse_c(v) for v in parts[2:2 + NVAR]]
                if not keep(z):
                    continue
                got.append((int(parts[1]), {"by": f"curve {parts[1]}", "beta": [repr(v.real) for v in z[:4]],
                                            "exact": parts[2:6]}))
        if mc_path:
            with lock:
                mc[ck] = [(b, p, ih(b)) for b, p in got]
                mf.write("\n" + json.dumps({"k": ck, "v": mc[ck]}) + "\n")   # (on a line of its own after a cut one)
                mf.flush()
        return a, got
    n = 0
    with ThreadPoolExecutor(int(os.environ.get('A4_POINT_JOBS', '4'))) as ex:
        for a, got in ex.map(job, sorted(pairs)):
            for b, p in got:
                C[a]["points"].append(p)
                C[b]["points"].append(dict(p, by=f"curve {a}"))
            n += 1
            if n % 25 == 0:
                log(f"  meets: {n}/{len(pairs)} curves")
    return C


def main(group):
    import functools
    global print
    print = functools.partial(print, flush=True)
    import exactspec
    global PAIR_CACHE
    SP = exactspec.get(group)
    set_spec(SP)
    PAIR_CACHE = DP(f"a4_curves_{group}_pairs.json")
    global POINT_CACHE
    POINT_CACHE = DP(f"a4_curves_{group}_points.json")
    SYMS.clear()
    for perm in SP.syms:
        B_ = exactspec.B
        of = {}
        for i, e in enumerate(SP.exprs):
            g = e.subs({B_[k]: B_[perm[k]] for k in range(4)}, simultaneous=True)
            of[i] = next(k for k, f in enumerate(SP.exprs) if exactspec.same_surface(g, f))
        SYMS.append((perm, of))
    X = {"surfaces": SP.names}
    polys = [SP.poly_str(e) for e in SP.exprs]
    t = time.time()
    st1 = DP(f"a4_curves_{group}_stage1.json")
    if os.path.exists(st1) and json.load(open(st1)).get("polys") == polys:
        st = json.load(open(st1))
        C = st["curves"]
        if not st.get("edges_out"):
            C = drop_edges(polys, C, log=print)
            json.dump({"polys": polys, "curves": C, "edges_out": True}, open(st1, "w"))
    else:
        C = drop_edges(polys, curves(polys, log=print), log=print)
        json.dump({"polys": polys, "curves": C, "edges_out": True}, open(st1, "w"))
    print(f"  curves: {time.time() - t:.0f}s", flush=True)
    prev = DP(f"a4_curves_{group}.json")
    if "meets-only" in sys.argv and os.path.exists(prev):
        C = json.load(open(prev))["curves"]
        for cur in C:
            cur["points"] = [p for p in cur["points"] if not p["by"].startswith("curve ")]
        C = meets(C, log=print)
        json.dump({"surfaces": X["surfaces"], "polys": polys, "curves": C}, open(prev, "w"), indent=1)
        print(f"{sum(len(c['points']) for c in C)} points in all, with where curves meet")
        return
    if "crit-only" in sys.argv and os.path.exists(prev):
        old = {c["ideal"]: c for c in json.load(open(prev))["curves"]}
        C = [dict(old[c["ideal"]], crossings_known=True) for c in C]
    # (a curve an earlier run solved on the same surfaces, written otherwise, keeps its points: its crossings renamed
    #  by surface (matched exactly), its critical points of L as they were; where curves meet is solved again)
    if os.path.exists(prev) and "crit-only" not in sys.argv:
        P0 = json.load(open(prev))
        if P0.get("polys") != polys:
            olds = [SP.sympify(q) for q in P0["polys"]]
            rn = {}
            for k, e in enumerate(olds):
                m = [j for j, f in enumerate(SP.exprs) if exactspec.same_surface(e, f)]
                if len(m) == 1:
                    rn[str(k)] = str(m[0])
            if len(set(rn.values())) == len(polys):
                o = {c["ideal"]: c for c in P0["curves"]}
                reused = 0
                for i, cur in enumerate(C):
                    c0 = o.get(cur["ideal"])
                    if c0 is None or not all(p_["by"] in rn or p_["by"] == "crit" or p_["by"].startswith("curve ")
                                             for p_ in c0["points"]):
                        continue
                    pts = [dict(p_, by=rn.get(p_["by"], p_["by"])) for p_ in c0["points"]
                           if not p_["by"].startswith("curve ")]
                    C[i] = dict(cur, points=pts, degenerate=[rn.get(d, d) for d in c0.get("degenerate", [])],
                                all_known=True)
                    reused += 1
                print(f"  {reused} curves' points from the earlier run")
    C = points(polys, C, log=print)
    C = meets(C, log=print)
    inside = [c for c in C if c["points"]]
    json.dump({"surfaces": X["surfaces"], "polys": polys, "curves": C},
              open(DP(f"a4_curves_{group}.json"), "w"), indent=1)
    print(f"{len(C)} curves; {len(inside)} with points in the chamber; "
          f"{sum(len(c['points']) for c in C)} points in all ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    for g in [a for a in sys.argv[1:] if not a.startswith(("crit", "meets"))]:
        main(g)
