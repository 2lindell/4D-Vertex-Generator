"""The 3D shape map of ixitic 5[3+,4,3+] (assets/ixitic_shape_map.html, framed at the bottom of the H4 domain page
when ixitic is chosen; data h4_atlas/exact/ixitic_shape_map3d.json), as the swirlprism one
(src/four_d_vertex_generator/sphere_map/shape_map3d.py on the main branch): every named shape as a whole shape on S^3
with everything that touches it, each neighbour placed where it touches.

From the exact map (symmap.sphere: ixitic_exact.pkl, _arcs.json) and the sheets' exact surfaces:

  * the group and the domain: ixitic's 1440 elements and the ten sheets placed as real chambers h_i C (symmap.sheets
    embed); the chamber across mirror k of sheet i is h_i r_k C = t h_j C, t in ixitic (j the glued sheet);
  * regions: the sheets' pieces joined across faces that are no wall, inside a sheet and across the glued mirrors
    (sphere.main's gluing, done for every placement g: (piece, g) ~ (glued piece, g t)); the components over S^3,
    up to the group, are the region classes (29, one per volume of the exact map);
  * arcs: each sheet's arcs rebuilt from its faces' loops (a loop is its arcs' traced points); round every arc the
    placed chambers holding its middle, and in each the arcs along it there: the same curve seen from every side. The
    faces on those arcs are the faces round the curve, their side pieces the regions round it;
  * walls: the wall faces (a face on a glued mirror seen from both sheets is one), joined where the wall carries on
    across a curve that is no named line (two faces of one wall on one algebraic surface round it); lines: the arcs
    reading a line, joined where the line carries on through a point that is no named point, and where two sheets cut
    one stretch of it into arcs differently; points: the map's named points;
  * neighbourhoods as the swirlprism map's: round every line arc its regions, walls and end points; round every curve
    where two whole walls or more meet, all of them ('meets'); every wall face's two sides.

Region shapes are measured from samples spread evenly over S^3 through the domain, each read by its signs on the
sheet's surfaces.

    cd research && python -m symmap.shape_map3d          (--html-only: the page from the saved data)
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict

import numpy as np

from .definition import RESEARCH

R = RESEARCH
REPO = os.path.dirname(RESEARCH)
for p_ in (R, os.path.join(R, "hyic_atlas"), os.path.join(R, "a4_atlas"), os.path.join(REPO, "src")):
    if p_ not in sys.path:
        sys.path.insert(0, p_)
os.environ.setdefault("HYIC_SUB", "full")
OUT = os.path.join(R, "h4_atlas", "exact")
CACHE = os.path.join(OUT, ".cache")
START = "stotathi"

def cached(name, make):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, f'ixitic_shape_map3d_{name}.pkl')
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    v = make(); pickle.dump(v, open(p, 'wb')); return v

def group_data():
    from .symmetries.ixitic import SYMMETRY as S
    import group as H
    from .sheets import embed, Chart
    C = H.sheet_cosets(); E = np.load(R + '/hyic_atlas/.elements_ixitic.npy')
    sigma = [[S.glue[(i, k)][0] for i in range(10)] for k in range(4)]
    h, inside, big = embed(sigma, H.REFL, C, E, H.X)
    from scipy.spatial import cKDTree
    T = cKDTree(E.reshape(len(E), -1))
    n = len(E)
    mult = np.zeros((n, n), int)
    for a in range(n):
        d, j = T.query((E[a] @ E).reshape(n, -1)); assert d.max() < 1e-6; mult[a] = j
    inv = np.array([int(np.flatnonzero(mult[k] == 0)[0]) for k in range(n)])
    assert np.abs(E[0] - np.eye(4)).max() < 1e-9
    # t[i][k]: h_i r_k = t h_j  (j = sigma[k][i])
    t = np.zeros((10, 4), int)
    for i in range(10):
        for k in range(4):
            j = sigma[k][i]; M = h[i] @ H.REFL[k] @ np.linalg.inv(h[j])
            d, q = T.query(M.ravel()); assert d < 1e-6, (i, k, d); t[i, k] = q
    HX = np.array([h[i] @ H.X for i in range(10)])
    BIG = np.array([h[i] @ H.X @ np.eye(4)[k] for i, k in big])
    chart = Chart(BIG, up=next((m for m, (_i, k) in enumerate(big) if k == 0), 0))
    return dict(E=E, mult=mult, inv=inv, sigma=sigma, HX=HX, HXinv=np.linalg.inv(HX), t=t, big=big,
                chart=(chart.c, chart.F, chart.s, chart.mid))

def load_exact():
    X = pickle.load(open(R + '/h4_atlas/exact/ixitic_exact.pkl', 'rb'))
    return X

_FNS = {}
def fns(i):
    """lambdified surfaces of sheet i (vectorised over rows of b)."""
    if i not in _FNS:
        import sympy as sp, exactspec
        SP = exactspec.get(f'ixitic{i}')
        _FNS[i] = [sp.lambdify([exactspec.B], e, 'numpy') for e in SP.exprs]
    return _FNS[i]

def evals(i, B):
    B = np.atleast_2d(np.asarray(B, float))
    return np.stack([np.broadcast_to(np.asarray(f(B.T), float), (len(B),)) for f in fns(i)], 1)

def map_points(i):
    """the exact points of sheet i's curves (beta, summing to 1)."""
    d = json.load(open(R + f'/a4_atlas/a4_curves_ixitic{i}.json'))
    P = [np.array([float(v) for v in p['beta']]) for c in d['curves'] for p in c['points']]
    P = np.array(P); return P / P.sum(1, keepdims=True)

def arcs_of_sheet(S, i):
    """arc id -> ordered beta polyline, rebuilt from the face loops (loops are their arcs' traced points). Arcs that
    lie on exactly the same faces (one curve cut at a map point) are told apart at the map points."""
    from collections import defaultdict
    from scipy.spatial import cKDTree
    mp = cKDTree(map_points(i))
    faces = S['faces']
    own = defaultdict(set)
    keyed = []
    for fi, f in enumerate(faces):
        L = np.asarray(f['loop'], float)
        ks = [tuple(np.round(p, 11)) for p in L]
        keyed.append((L, ks))
        for k in ks: own[k].add(fi)
    on = defaultdict(set)
    for fi, f in enumerate(faces):
        for a, _o in f['cycle']: on[a].add(fi)
    groups = defaultdict(list)                  # face set -> arcs in it, in the order of the lowest face's cycle
    for a, Fa in on.items():
        groups[frozenset(Fa)].append(a)
    arcs = {}
    for Fa, arcs_here in groups.items():
        f0 = min(Fa); L, ks = keyed[f0]
        order = [a for a, _o in faces[f0]['cycle'] if a in arcs_here]
        m = np.array([Fa <= own[k] for k in ks])
        if not m.any(): continue
        n = len(m)
        if m.all(): idx = list(range(n))
        else:
            st = int(np.flatnonzero(~m)[0]); runs = []; cur = []
            for s_ in range(1, n + 1):
                q = (st + s_) % n
                if m[q]: cur.append(q)
                elif cur: runs.append(cur); cur = []
            if cur: runs.append(cur)
            idx = max(runs, key=len)
        P = L[idx]
        if len(order) == 1:
            arcs[order[0]] = P; continue
        Pn = P / P.sum(1, keepdims=True)
        d, _ = mp.query(Pn)
        cuts = [q for q in range(1, len(P) - 1) if d[q] < 1e-7]
        # (one cut per extra arc: the map points nearest the loop)
        if len(cuts) < len(order) - 1:
            cuts = sorted(np.argsort(d[1:-1])[:len(order) - 1] + 1)
        cuts = sorted(cuts)[:len(order) - 1]
        bounds = [0] + list(cuts) + [len(P) - 1]
        # the run may start in the middle of the group (cyclically): rotate the order to the loop's first arc
        for r_ in range(len(order)):
            arcs[order[(r_) % len(order)]] = P[bounds[r_]:bounds[r_ + 1] + 1]
    return arcs

EPS = 2e-6

def sheet_tables(X, G):
    """pieces, faces with their placed sides, mirror aliases, family keys."""
    from .sphere import in_face
    from collections import defaultdict
    SH = X['sheets']
    # family remap (sheets.py): volumes of family B take its key; walls beside them theirs
    fam = json.load(open(R + '/hyic_atlas/ixitic_families.json'))['shapes']
    region = {i: dict(SH[i]['region']) for i in range(10)}
    WALL_B = {}
    for e in fam:
        if e['kind'] == 'region':
            for v in e['volumes']:
                for i_, p_ in X['volumes'][v]['pieces']: region[i_][p_] = e['key']
            WALL_B[e['of']] = (e['key'], e['key'])
        else:
            WALL_B[e['of']] = (e['key'], e['beside'])
    pieces = [(i, p) for i in range(10) for p in range(SH[i]['npieces'])]
    pidx = {x: n for n, x in enumerate(pieces)}
    join = []                                # (piece a, piece b, shift t): (a, g) ~ (b, g t)
    walls = []                               # {'sheet','face','key','sides':[(piece, shift)]x2, 'surface'}
    mirror_host = {}                         # (i, fi) -> (j, h, t)
    for i in range(10):
        S = SH[i]
        for fi in S['pts']:
            F = S['faces'][fi]; k = F['surface']
            a = S['side_piece'].get((fi, 0)); b = S['side_piece'].get((fi, 1))
            rf = S['freads'][fi]
            if k >= 4:
                if a is None or b is None: continue
                sides = [(pidx[(i, a)], 0), (pidx[(i, b)], 0)]
            else:
                j = G['sigma'][k][i]; T = SH[j]
                y = np.asarray(S['pts'][fi], float)
                host = [hh for hh in T['pts'] if T['faces'][hh]['surface'] == k and in_face(T['faces'][hh], k, y)]
                nv = -np.ones(4) / 3.0; nv[k] = 1.0
                bj = None
                for eps in (EPS, 1e-5, 1e-4):
                    z = y + eps * nv / np.linalg.norm(nv)
                    sig = tuple(int(np.sign(v)) for v in evals(j, z)[0][4:])
                    bj = T['pid'].get(sig)
                    if bj is not None: break
                a = a if a is not None else b
                if a is None or bj is None: continue
                if len(host) == 1: mirror_host[(i, fi)] = (j, host[0], int(G['t'][i, k]))
                sides = [(pidx[(i, a)], 0), (pidx[(j, bj)], int(G['t'][i, k]))]
            (ia, pa_), (ib, pb_) = pieces[sides[0][0]], pieces[sides[1][0]]
            ra, rb = SH[ia]['region'].get(pa_), SH[ib]['region'].get(pb_)        # (the readers' keys)
            na, nb_ = region[ia].get(pa_), region[ib].get(pb_)                   # (family B renamed)
            if rf is None:
                rf = ra if ra == rb else None
            if rf is None: continue
            if rf == ra == rb:
                join.append((sides[0][0], sides[1][0], sides[1][1]))
            else:
                key = rf
                if rf in WALL_B and WALL_B[rf][1] in (na, nb_): key = WALL_B[rf][0]
                walls.append({'sheet': i, 'face': fi, 'key': key, 'read': rf, 'sides': sides, 'surface': k,
                              'regions': (na, nb_)})
    return dict(pieces=pieces, pidx=pidx, join=join, walls=walls, mirror_host=mirror_host, region=region)

def components(n_items, edges, G):
    """union over (item, g) for edges (a, b, t): (a, g) ~ (b, g t) for every g. -> table [item, g] -> component."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ng = len(G['E']); gs = np.arange(ng)
    rows, cols = [], []
    for a, b, t in edges:
        rows.append(a * ng + gs); cols.append(b * ng + G['mult'][gs, t])
    N = n_items * ng
    if rows:
        r, c = np.concatenate(rows), np.concatenate(cols)
    else:
        r = c = np.zeros(0, int)
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(N, N)), directed=False)
    return lab.reshape(n_items, ng)

def whole_classes(T, mult):
    """swirlprism's whole_classes: classes of components under the group."""
    n_g = T.shape[1]
    out, of_item = [], {}
    for c in range(len(T)):
        if c in of_item: continue
        s0 = T[c, 0]
        mem = [(int(x), int(y)) for x, y in np.argwhere(T == s0)]
        c1, g1 = mem[0]
        stab = int(sum(T[c1, mult[h, g1]] == s0 for h in range(n_g)))
        cid = len(out)
        # every item whose orbit meets this class
        orbit = set(np.unique(T[c1, mult[np.arange(n_g), g1]]).tolist())
        for x in range(len(T)):
            if T[x, 0] in orbit: of_item[x] = cid
        out.append({'id': cid, 'members': mem, 'stab': stab, 'rep': int(s0), 'orbit': orbit})
    at = {}
    for w in out:
        c1, g1 = w['members'][0]
        for h in range(n_g):
            at.setdefault(int(T[c1, mult[h, g1]]), (w['id'], h))
    return out, at

def unit_rows(P):
    P = np.atleast_2d(P); return P / np.linalg.norm(P, axis=1)[:, None]

def chambers_at(x, G, tol=1e-9):
    """[(sheet j, g)] of the placed chambers g h_j C holding the real point x."""
    Y = np.einsum('gba,b->ga', G['E'], x)                 # g^-1 x (g orthogonal)
    B = np.einsum('jab,gb->gja', G['HXinv'], Y)
    B = B / np.abs(B).sum(2, keepdims=True)
    ok = (B >= -tol).all(2)
    return [(int(j), int(g)) for g, j in zip(*np.nonzero(ok))], B

def seg_dist(P, x):
    """distance from x to the polyline P (rows)."""
    if len(P) == 1: return float(np.linalg.norm(P[0] - x))
    A, Bq = P[:-1], P[1:]; d = Bq - A
    t = np.clip(((x - A) * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0, 1)
    return float(np.linalg.norm(A + t[:, None] * d - x, axis=1).min())

def mid_of(P, f=0.5):
    """the point a share f of the way along a polyline."""
    if len(P) == 1: return P[0]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    h = s[-1] * f; q = min(int(np.searchsorted(s, h)), len(P) - 1); q = max(q, 1)
    t = (h - s[q - 1]) / max(s[q] - s[q - 1], 1e-300)
    return P[q - 1] + t * (P[q] - P[q - 1])

def onto_surface(i, k, Y, steps=6):
    """points of sheet i's slice (sum b = 1) moved onto its surface k (Newton along the gradient); those that leave
    the chamber or do not reach the surface are dropped."""
    Y = np.asarray(Y, float).copy()
    one = np.ones(4) / 4
    for _ in range(steps):
        f = evals(i, Y)[:, k]
        gr = np.stack([(evals(i, Y + 1e-7 * e)[:, k] - evals(i, Y - 1e-7 * e)[:, k]) / 2e-7 for e in np.eye(4)], 1)
        gr -= (gr @ one)[:, None]
        Y = Y - (f / np.maximum((gr * gr).sum(1), 1e-300))[:, None] * gr
    f = evals(i, Y)[:, k]
    ok = (Y >= -1e-9).all(1) & (np.abs(f) < 1e-9) & np.isfinite(Y).all(1)
    return Y[ok]


def rings(X, G, T):
    """every arc of every sheet: the class of placed arcs it is (the same arc seen from every chamber round it) and
    the faces round it."""
    from scipy.spatial import cKDTree
    SH = X['sheets']
    ARC = {i: arcs_of_sheet(SH[i], i) for i in range(10)}
    faces_on = {i: {} for i in range(10)}
    for i in range(10):
        for fi, f in enumerate(SH[i]['faces']):
            for a, _o in f['cycle']: faces_on[i].setdefault(a, []).append(fi)
    trees = {}
    for i in range(10):
        ids, pts = [], []
        for a, P in ARC[i].items():
            Pn = P / P.sum(1, keepdims=True); ARC[i][a] = Pn
            ids += [a] * len(Pn); pts.append(Pn)
        trees[i] = (cKDTree(np.vstack(pts)), np.array(ids))
    out = {}
    for i in range(10):
        for a, P in ARC[i].items():
            m_b = mid_of(P)
            x = G['HX'][i] @ m_b; x /= np.linalg.norm(x)
            ch, B = chambers_at(x, G)
            ends = [G['HX'][i] @ P[0], G['HX'][i] @ P[-1]]
            tg = G['HX'][i] @ (mid_of(P, 0.51) - mid_of(P, 0.49))
            mem, same = [], []
            for j, g in ch:
                b = B[g, j]; b = b / b.sum()
                tr, ids = trees[j]
                near = set(ids[tr.query_ball_point(b, 2e-2)].tolist())
                Mj = G['HXinv'][j] @ G['E'][g].T
                eb = [Mj @ y for y in ends]; eb = [y / y.sum() for y in eb]
                tb = Mj @ tg
                for a2 in near:
                    Q = ARC[j][a2]
                    if seg_dist(Q, b) > 2e-5: continue
                    # (along the same curve there, not crossing it: its direction at the point)
                    A_, D_ = Q[:-1], np.diff(Q, axis=0)
                    t_ = np.clip(((b - A_) * D_).sum(1) / np.maximum((D_ * D_).sum(1), 1e-300), 0, 1)
                    d = D_[int(np.argmin(np.linalg.norm(A_ + t_[:, None] * D_ - b, axis=1)))]
                    tbn = tb - tb.sum() * np.ones(4) / 4; dn = d - d.sum() * np.ones(4) / 4
                    if abs(tbn @ dn) < 0.9 * np.linalg.norm(tbn) * np.linalg.norm(dn): continue
                    mem.append((j, a2, g))
                    E2 = [Q[0], Q[-1]]
                    if all(min(np.linalg.norm(e - f) for f in E2) < 1e-6 for e in eb):
                        same.append((j, a2, g))
            out[(i, a)] = {'x': x, 'members': mem, 'same': same}
    return ARC, faces_on, out

RANK = {"side": 0, "boundary": 0, "round": 1, "end": 1, "corner": 1, "touches": 2, "meets": 2,
        "crosses": 2, "ends on": 1, "ends on it": 1, "across a line": 3}
SHOWN = {"region": {"boundary", "corner"}, "face": {"side", "boundary", "corner", "meets"},
         "line": {"round", "end", "ends on", "ends on it"}, "point": {"boundary", "touches"}}
THIN = 0.05


def build():
    t0 = time.time()

    def log(*a):
        print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)
    G = cached('group', group_data); X = load_exact(); T = cached('tables', lambda: sheet_tables(X, G))
    ARC, faces_on, RING = cached('rings', lambda: rings(X, G, T))
    E_, mult, inv = G['E'], G['mult'], G['inv']; NG = len(E_)
    SH = X['sheets']
    VIEW = json.load(open(R + '/h4_atlas/exact/ixitic_map.json'))
    name_of = {t['key']: t['id'] for t in VIEW['types']}
    kind_of = {t['key']: t['dim'] for t in VIEW['types']}
    full_of = {t['id']: t['name'] for t in VIEW['types']}
    areads = json.load(open(R + '/h4_atlas/exact/ixitic_arcs.json'))

    def real(i, b, g=0):
        x = E_[g] @ G['HX'][i] @ np.asarray(b, float); return x / np.linalg.norm(x)
    def reals(i, B, g=0):
        return unit_rows(np.asarray(B, float) @ (E_[g] @ G['HX'][i]).T)

    # ---------------------------------------------------------------- regions
    RC = components(len(T['pieces']), T['join'], G)
    rcls, r_at = whole_classes(RC, mult)
    region_key = [Counter(T['region'][T['pieces'][p][0]].get(T['pieces'][p][1]) for p, g in c['members']).most_common(1)[0][0]
                  for c in rcls]
    def region_place(p, g):
        return r_at[int(RC[p, g])]
    log('regions', len(rcls))

    # ---------------------------------------------------------------- wall faces (classes: a face on a glued mirror once)
    wall_e = [w for w in T['walls'] if kind_of.get(w['read']) != 'region']
    widx = {(w['sheet'], w['face']): n for n, w in enumerate(wall_e)}
    canon = {n: (n, 0) for n in range(len(wall_e))}
    for (i, fi), (j, h, t) in T['mirror_host'].items():
        a, b = widx.get((i, fi)), widx.get((j, h))
        if a is None or b is None: continue
        back = T['mirror_host'].get((j, h))
        if b < a and back is not None and back[:2] == (i, fi):   # (the same face seen from both sheets)
            canon[a] = (b, int(t))                 # (i,fi,g) = (j,h,g t)
    fcls = sorted({c for c, s in canon.values()})
    fid = {c: n for n, c in enumerate(fcls)}
    def face_place(j, f, g):
        """placed wall face (class, g) for sheet j's face f in chamber g, or None."""
        w = widx.get((j, f))
        if w is None: return None
        c, s = canon[w]
        return (fid[c], int(mult[g, s]))
    NF = len(fcls)
    log('wall face classes', NF, 'of', len(wall_e))

    # ---------------------------------------------------------------- arcs: classes of placed curves
    arcs = sorted(RING)
    aidx = {a: n for n, a in enumerate(arcs)}
    edges = []
    for a, r in RING.items():
        for (j, a2, g) in r['same']:
            if (j, a2) in aidx and (j, a2, g) != (a[0], a[1], 0):
                edges.append((aidx[a], aidx[(j, a2)], g))
    AC = components(len(arcs), edges, G)
    acls, a_at = whole_classes(AC, mult)
    log('arc classes', len(acls))
    def arc_key(i, a):
        return areads[str(i)].get(str(a))

    # ---------------------------------------------------------------- surfaces: is face B on face A's surface?
    def grad_eval(j, s, b):
        f = fns(j)[s]
        v = float(f(b)); gr = []
        for q in range(4):
            e = np.zeros(4); e[q] = 1e-7
            gr.append((float(f(b + e)) - float(f(b - e))) / 2e-7)
        gr = np.array(gr); gr -= gr.mean()
        return v, np.linalg.norm(gr)
    def same_surface(A, B, near):
        (j1, f1, g1), (j2, f2, g2) = A, B
        s1 = SH[j1]['faces'][f1]['surface']; s2 = SH[j2]['faces'][f2]['surface']
        if (j1, g1) == (j2, g2): return s1 == s2
        F2 = SH[j2]['faces'][f2]
        cand = [np.asarray(p, float) for p in list(F2.get('inner pts', []))] + [np.asarray(SH[j2]['pts'][f2], float)]
        xs = unit_rows(np.array([real(j2, p, g2) for p in cand]))
        x = xs[np.argmin(np.linalg.norm(xs - near, axis=1))]
        b = G['HXinv'][j1] @ (E_[g1].T @ x)
        if b.sum() <= 1e-6: return False
        b = b / b.sum()
        v, gn = grad_eval(j1, s1, b)
        return abs(v) < 1e-7 * max(gn, 1e-12)

    # ---------------------------------------------------------------- named points
    from scipy.spatial import cKDTree
    mps = {i: map_points(i) for i in range(10)}
    def snap(x):
        ch, B = chambers_at(x, G, 1e-5)
        best = None
        for j, g in ch:
            b = B[g, j] / B[g, j].sum()
            d = np.linalg.norm(mps[j] - b, axis=1); q = int(np.argmin(d))
            if best is None or d[q] < best[0]: best = (d[q], real(j, mps[j][q], g))
        return best[1]
    def chart_R4(q):
        c_, F_, s_, mid_ = G['chart']
        x = c_ + F_.T @ (np.asarray(q, float) / s_ + mid_); return x / np.linalg.norm(x)
    pt_pos, pt_name = [], []
    for p in VIEW['points']:
        x = snap(chart_R4(p['q']))
        if not any(np.abs(E_ @ y - x).max(1).min() < 1e-6 for y in pt_pos):
            pt_pos.append(x); pt_name.append(p['id'])
    pt_stab = [[int(h) for h in np.flatnonzero(np.abs(E_ @ x - x).max(1) < 1e-6)] for x in pt_pos]
    pimg = np.einsum('gij,nj->gni', E_, np.array(pt_pos)); ptree = cKDTree(pimg.reshape(-1, 4))
    def point_at(x):
        d, q = ptree.query(x)
        if d > 1e-6: return None
        gi, ni = divmod(int(q), len(pt_pos)); return (ni, gi)
    log('named points', list(zip(pt_name, [len(s) for s in pt_stab])))

    # ---------------------------------------------------------------- the ring round every arc class's representative
    def ring_of(cl):
        item = cl['members'][0][0]                  # (the class representative: this arc at e)
        i, a = arcs[item]
        # (the rep component is the item's at g = 0 only if that is the class rep)
        r = RING[(i, a)]
        faces, regs, chfaces = {}, {}, []
        for (j, a2, g) in r['members']:
            for f in faces_on[j].get(a2, []):
                chfaces.append((j, f, g))
                fp = face_place(j, f, g)
                if fp: faces.setdefault(fp, (j, f, g))
                for sd in (0, 1):
                    p = SH[j]['side_piece'].get((f, sd))
                    if p is not None:
                        regs[region_place(T['pidx'][(j, p)], g)] = 1
        return r['x'], faces, list(regs)
    # check the class rep item is at identity
    for cl in acls:
        c1, g1 = cl['members'][0]; assert AC[c1, 0] == cl['rep']

    # ---------------------------------------------------------------- rings of every arc class
    RINGS = []
    for cl in acls:
        i, a = arcs[cl['members'][0][0]]
        x, faces, regs = ring_of(cl)
        k = arc_key(i, a)
        RINGS.append({'x': x, 'faces': faces, 'regs': regs, 'key': k, 'kind': kind_of.get(k), 'item': (i, a)})
    log('rings', Counter(r['kind'] for r in RINGS))

    # continuation: wall faces of one key on one surface round a curve
    def through_pairs(r):
        fs = list(r['faces'].items())
        out = []
        for n1 in range(len(fs)):
            for n2 in range(n1 + 1, len(fs)):
                (p1, A), (p2, B) = fs[n1], fs[n2]
                if wall_e[fcls[p1[0]]]['key'] != wall_e[fcls[p2[0]]]['key']: continue
                if same_surface(A, B, r['x']): out.append((p1, p2))
        return out
    for r in RINGS:
        r['through'] = through_pairs(r) if len(r['faces']) > 1 else []
    log('continuations', sum(len(r['through']) for r in RINGS))

    # ---------------------------------------------------------------- wall nodes: faces joined where the wall carries on
    # across a curve that is no named line
    wedges = []
    for r in RINGS:
        if r['kind'] == 'line': continue
        for (c1, g1), (c2, g2) in r['through']:
            wedges.append((c1, c2, int(mult[inv[g1], g2])))
    WS = components(NF, wedges, G)
    wcls, w_at = whole_classes(WS, mult)
    face_key = [wall_e[fcls[c]]['key'] for c in range(NF)]
    log('wall nodes', len(wcls), Counter(name_of[face_key[w['members'][0][0]]] for w in wcls))
    # a wall's whole smooth sheet (through named lines too): for 'crosses'
    sedges = list(wedges) + [(c1, c2, int(mult[inv[g1], g2])) for r in RINGS if r['kind'] == 'line'
                             for (c1, g1), (c2, g2) in r['through']]
    S0 = components(NF, sedges, G)

    # ---------------------------------------------------------------- line pieces: the arc classes reading a line
    line_cls = [n for n, r in enumerate(RINGS) if r['kind'] == 'line']
    lid = {n: q for q, n in enumerate(line_cls)}
    def arc_real(n, g=0):
        i, a = RINGS[n]['item']; return reals(i, ARC[i][a], g)
    line_geo = [arc_real(n) for n in line_cls]
    line_name = [name_of[RINGS[n]['key']] for n in line_cls]
    NL = len(line_cls)
    # placed line pieces: (line class q, g) -> component of the placed arc
    LA = np.array([[int(AC[aidx[RINGS[n]['item']], g]) for g in range(NG)] for n in line_cls])
    # ends of every placed line piece, with the direction leaving it
    ends_img, ends_dir, owner = [], [], []
    for q, P in enumerate(line_geo):
        for A_, B_ in ((P[0], P[1]), (P[-1], P[-2])):
            t_ = B_ - A_ - (B_ - A_) @ A_ * A_; t_ /= np.linalg.norm(t_)
            ends_img.append(np.einsum('gij,j->gi', E_, A_)); ends_dir.append(np.einsum('gij,j->gi', E_, t_))
            owner += [(q, g) for g in range(NG)]
    ends_img, ends_dir = np.concatenate(ends_img), np.concatenate(ends_dir)
    # union over placed arcs (by their component) joined where one line carries on through a point that is no shape
    comp_ids = {}
    for q in range(NL):
        for g in range(NG): comp_ids.setdefault(int(LA[q, g]), len(comp_ids))
    lpar = list(range(len(comp_ids)))
    def lfind(x):
        while lpar[x] != x:
            lpar[x] = lpar[lpar[x]]; x = lpar[x]
        return x
    etree = cKDTree(ends_img)
    for a_, b_ in etree.query_pairs(1e-6):
        (qa, ga), (qb, gb) = owner[a_], owner[b_]
        if line_name[qa] == line_name[qb] and ends_dir[a_] @ ends_dir[b_] < -0.99 and point_at(ends_img[a_]) is None:
            lpar[lfind(comp_ids[int(LA[qb, gb])])] = lfind(comp_ids[int(LA[qa, ga])])
    # the same stretch of line cut into arcs differently in two sheets: overlapping pieces are one line
    allp, ownp = [], []
    for q, P in enumerate(line_geo):
        for g in range(NG):
            allp.append(P @ E_[g].T); ownp += [(q, g)] * len(P)
    ptr = cKDTree(np.vstack(allp)); allp = None
    for q, P in enumerate(line_geo):
        for f in (0.3, 0.5, 0.7):
            m = arc_real(line_cls[q])
            s_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(m, axis=0), axis=1))])
            k_ = int(np.searchsorted(s_, f * s_[-1])); x_ = m[min(k_, len(m) - 1)]
            for q2, g in {ownp[k] for k in ptr.query_ball_point(x_, 0.03)}:
                if (q2, g) == (q, 0) or line_name[q2] != line_name[q]: continue
                if seg_dist(line_geo[q2] @ E_[g].T, x_) < 1e-4:
                    for h in range(NG):
                        lpar[lfind(comp_ids[int(LA[q2, mult[h, g]])])] = lfind(comp_ids[int(LA[q, h])])
    L = np.array([[lfind(comp_ids[int(LA[q, g])]) for g in range(NG)] for q in range(NL)])
    lcls, l_at = whole_classes(L, mult)
    log('line pieces', NL, 'whole lines', len(lcls), Counter(line_name[w['members'][0][0]] for w in lcls))

    # ---------------------------------------------------------------- incidences seen from every piece
    nb = defaultdict(dict)
    def add(focus, other, rel):
        (fk, fc, fg), (ok, oc, og) = focus, other
        if (fk, fc) == (ok, oc) and fg == og: return
        key = (ok, oc, int(mult[inv[fg], og]))
        cur = nb[(fk, fc)].get(key)
        if cur is None or RANK[rel] < RANK[cur]: nb[(fk, fc)][key] = rel

    def end_points(n):
        P = arc_real(n); out = []
        for x in (P[0], P[-1]):
            at = point_at(x)
            if at: out.append(('point', at[0], at[1]))
        return out

    def sheet_of(m):                                 # (a wall piece's whole smooth sheet)
        return int(S0[m[1], m[2]])

    for n, r in enumerate(RINGS):
        ends = end_points(n)
        walls_here = [('face', c, g) for (c, g) in r['faces']]
        regs_here = [('region', K, h) for (K, h) in r['regs']]
        if r['kind'] == 'line':
            me = ('line', lid[n], 0)
            members = regs_here + walls_here + ends
            for m in members:
                add(me, m, 'round' if m[0] != 'point' else 'end')
                add(m, me, 'boundary')
            for m in members:
                if m[0] == 'point': continue
                for e in ends:
                    add(m, e, 'corner'); add(e, m, 'touches')
            sh = [sheet_of(m) for m in walls_here]
            through = {x for x in sh if sh.count(x) > 1}
            for a_ in members:
                for b_ in members:
                    if a_ == b_: continue
                    if a_[0] == b_[0] == 'face' and (sheet_of(a_) in through or sheet_of(b_) in through) \
                            and sheet_of(a_) != sheet_of(b_):
                        add(a_, b_, 'crosses')
                    else:
                        add(a_, b_, 'across a line')
        else:
            # a curve where walls meet (two whole walls or more round it)
            nodes = {int(WS[c, g]) for (_k, c, g) in walls_here}
            if len(nodes) < 2: continue
            members = regs_here + walls_here
            for a_ in members:
                for b_ in members:
                    if a_ != b_: add(a_, b_, 'meets')
            for e in ends:
                for m in members:
                    add(m, e, 'corner'); add(e, m, 'touches')
    for c in range(NF):
        w = wall_e[fcls[c]]
        for p, s in w['sides']:
            K, h = region_place(p, s)
            add(('face', c, 0), ('region', K, h), 'side'); add(('region', K, h), ('face', c, 0), 'boundary')
    log('incidences', sum(len(v) for v in nb.values()))

    # ---------------------------------------------------------------- whole shapes round every whole shape
    face_regions = []
    for c in range(NF):
        w = wall_e[fcls[c]]
        face_regions.append([name_of.get(k, k) for k in w['regions']])
    def touching_filter(focus):
        items = [(k, r) for k, r in nb[focus].items() if r in SHOWN[focus[0]]]
        if focus[0] == 'face':
            items = [(k, r) for k, r in items if not (k[0] == 'face' and r == 'across a line')]
            items = [(k, r) for k, r in items if not (k[0] == 'region' and r != 'side')
                     and not (k[0] == 'point' and r == 'across a line')]
        return items
    def whole_key(kind, c, gg):
        if kind == 'face':
            comp = int(WS[c, gg]); return ('wall', comp), ('wall',) + w_at[comp]
        if kind == 'line':
            comp = int(L[c, gg]); return ('line', comp), ('line',) + l_at[comp]
        if kind == 'point':
            x = E_[gg] @ pt_pos[c]; return ('point', (c, tuple(np.round(x, 6)))), ('point', c, gg)
        return ('region', c, gg), ('region', c, gg)
    def node_nb(kind, members, own):
        out = {}
        for pc, pg in members:
            for (k2, c2, g2), rel in touching_filter((kind, pc)):
                G2 = int(mult[pg, g2])
                key, node = whole_key(k2, c2, G2)
                if key == own: continue
                e = out.setdefault(key, {'kind': node[0], 'node': node[1], 'at': node[2], 'touch': [], 'rel': rel})
                if [c2, G2] not in e['touch']: e['touch'].append([c2, G2])
                if RANK[rel] < RANK[e['rel']]: e['rel'] = rel
        return sorted(out.values(), key=lambda e: (RANK[e['rel']], e['kind'], e['node']))
    def line_end_links(members, own):
        out = {}
        for q, gg in members:
            for side in (0, 1):
                i_ = q * 2 * NG + side * NG + gg
                x = ends_img[i_]
                if point_at(x) is not None: continue
                near = [owner[j] for j in etree.query_ball_point(x, 1e-6)]
                carries_on = sum(int(L[lj, gj]) == own for lj, gj in near) > 1
                rel = 'ends on it' if carries_on else 'ends on'
                for lj, gj in near:
                    comp = int(L[lj, gj])
                    if comp == own: continue
                    key = ('line', comp, rel)
                    e = out.setdefault(key, {'kind': 'line', 'node': l_at[comp][0], 'at': l_at[comp][1], 'touch': [], 'rel': rel})
                    if [lj, gj] not in e['touch']: e['touch'].append([lj, gj])
        return list(out.values())

    # ---------------------------------------------------------------- region shapes: samples over S^3 through the domain
    log('sampling regions')
    rng = np.random.default_rng(0)
    Xs_, Ws_, Ks_ = [], [], []
    piece_mean = {}
    for i in range(10):
        B = rng.dirichlet(np.ones(4), 400_000)
        V = evals(i, B)[:, 4:]
        S_ = np.sign(V).astype(np.int8)
        pid = SH[i]['pid']
        lab = np.array([pid.get(tuple(row.tolist()), -1) for row in S_])
        P = B @ G['HX'][i].T
        rad = np.linalg.norm(P, axis=1); P = P / rad[:, None]; W = rad ** -4.0
        for p in np.unique(lab):
            if p < 0: continue
            m = lab == p
            piece_mean[(i, int(p))] = unit_rows((P[m] * W[m, None]).sum(0))[0]
            K, h = region_place(T['pidx'][(i, int(p))], 0)
            Xs_.append(P[m] @ E_[h]); Ws_.append(W[m]); Ks_.append(np.full(m.sum(), K))   # (carried to K's representative)
    Xs_, Ws_, Ks_ = np.vstack(Xs_), np.concatenate(Ws_), np.concatenate(Ks_)
    region_pos, region_shape, region_vol = [], [], []
    for K in range(len(rcls)):
        m = Ks_ == K
        P, w = Xs_[m], Ws_[m]
        c = unit_rows((P * w[:, None]).sum(0))[0]
        Tn = P / (P @ c)[:, None] - c
        ev, Vv = np.linalg.eigh(np.cov(Tn.T, aweights=w))
        o = np.argsort(ev)[1:]
        sp_ = np.sqrt(np.clip(ev[o], 0, None))
        region_pos.append(c); region_vol.append(float(w.sum()))
        region_shape.append({'axes': Vv[:, o].T.round(5).tolist(), 'spread': (sp_ / sp_.max()).tolist()})
    by_name = defaultdict(list)
    for K in range(len(rcls)): by_name[name_of[region_key[K]]].append(K)
    for ids in by_name.values():
        vols = [region_vol[q] for q in ids]
        pool = ids if len(ids) > 1 and max(vols) < 1.1 * min(vols) else []
        sp_pool = np.average([region_shape[q]['spread'] for q in pool], axis=0, weights=[region_vol[q] for q in pool]) if pool else None
        for q in ids:
            sp_ = np.asarray(sp_pool if pool else region_shape[q]['spread'])
            region_shape[q]['spread'] = sp_.round(3).tolist(); region_shape[q]['thin'] = bool(sp_[0] < THIN)
    log('region samples', len(Xs_), 'volumes', np.round(np.array(region_vol) / sum(region_vol) * 1440, 4).tolist())

    # ---------------------------------------------------------------- wall face geometry
    face_geo = []
    for c in range(NF):
        w = wall_e[fcls[c]]; i, fi = w['sheet'], w['face']; F = SH[i]['faces'][fi]
        # (points inside the face, not on its rim: a neighbour's tile sits at the drawn point nearest its middle,
        #  and the rim runs along the curve it shares with the shape in focus)
        p0 = np.asarray(SH[i]['pts'][fi], float)
        Lp = np.asarray(F['loop'], float)
        Lp = Lp[np.linspace(0, len(Lp) - 1, 16).astype(int)]
        Y = np.vstack([p0 + t_ * (Lp - p0) for t_ in (0.3, 0.55, 0.8, 0.93)])
        Y = onto_surface(i, F['surface'], Y)
        pts = [p0[None]] + [np.asarray(p, float)[None] for p in F.get('inner pts', [])] + [Y]
        P = reals(i, np.vstack(pts))
        cen = unit_rows(P.mean(0))[0]
        side = []
        for p, s in w['sides']:
            ip, pp = T['pieces'][p]
            x = piece_mean.get((ip, pp))
            x = cen if x is None else E_[s] @ x
            side.append(x)
        face_geo.append({'c': cen, 'cloud': P, 'side': side})

    # ---------------------------------------------------------------- the data
    def rnd(a, n): return np.round(np.asarray(a, float), n).tolist()
    data = {
        '_about': 'Ixitic shape map 3D: every named shape of ixitic 5[3+,4,3+] on S^3 with the shapes round it.',
        'symmetry': 'ixitic', 'order': NG,
        'group': np.round(E_.reshape(NG, 16), 9).tolist(),
        'face_geo': [{'c': rnd(f['c'], 6), 'cloud': rnd(f['cloud'][:: max(1, len(f['cloud']) // 40)], 5),
                      'side': [rnd(x, 6) for x in f['side']], 'regions': face_regions[c]} for c, f in enumerate(face_geo)],
        'line_geo': [[rnd(P[:: max(1, len(P) // 30)], 5) + [rnd(P[-1], 5)]] for P in line_geo],
        'walls': [{'id': w['id'], 'name': name_of[face_key[w['members'][0][0]]], 'stab': w['stab'],
                   'members': w['members'],
                   'regions': sorted({r for c, _ in w['members'] for r in face_regions[c]}),
                   'nb': node_nb('face', w['members'], ('wall', w['rep']))} for w in wcls],
        'lines': [{'id': w['id'], 'name': line_name[w['members'][0][0]], 'stab': w['stab'], 'members': w['members'],
                   'nb': node_nb('line', w['members'], ('line', w['rep'])) + line_end_links(w['members'], w['rep'])}
                  for w in lcls],
        'regions': [{'id': K, 'name': name_of[region_key[K]], 'stab': rcls[K]['stab'], 'c': rnd(region_pos[K], 6),
                     'shape': region_shape[K], 'nb': node_nb('region', [(K, 0)], ('region', K, 0))}
                    for K in range(len(rcls))],
        'points': [{'id': q, 'name': pt_name[q], 'stab': len(pt_stab[q]), 'c': rnd(pt_pos[q], 6),
                    'nb': node_nb('point', [(q, h) for h in pt_stab[q]], ('point', (q, tuple(np.round(pt_pos[q], 6)))))}
                   for q in range(len(pt_pos))],
        'full_names': full_of,
    }
    data['start'] = START
    json.dump(data, open(os.path.join(OUT, 'ixitic_shape_map3d.json'), 'w'), separators=(',', ':'))
    log('data', {k: len(data[k]) for k in ('regions', 'walls', 'lines', 'points')},
        os.path.getsize(os.path.join(OUT, 'ixitic_shape_map3d.json')) // 1000, 'kB')
    return data


def write_html():
    """ixitic_shape_map3d.html: the swirlprism map's viewer (shape_map3d_template.html) with this data inside it."""
    data = open(os.path.join(OUT, "ixitic_shape_map3d.json")).read()
    tpl = open(os.path.join(os.path.dirname(__file__), "shape_map3d_template.html")).read()
    for a, b in (("__TITLE__", "Ixitic Shape Map 3D"), ("__HEADING__", "Ixitic shape map"),
                 ("__SYMMETRY__", "ixitic symmetry 5[3+,4,3+] (order 1440)"),
                 ("__EXAMPLES__", "stotathi, asbethi, tatehi, tehi…")):
        tpl = tpl.replace(a, b)
    page = tpl.replace("__DATA__", data.replace("</", "<\\/"))
    html = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            '<style>body{margin:0;font-size:14px}[hidden]{display:none!important}</style>\n</head>\n<body>\n'
            + page + "\n</body>\n</html>\n")
    # (framed at the bottom of the H4 domain page when ixitic is chosen, as the swirlprism one is in its page)
    sys.path.insert(0, os.path.join(R, "swirlprism_atlas"))
    from domain_view import frame_shape_map
    out = os.path.join(REPO, "assets", "ixitic_shape_map.html")       # (tools/build_pages.py serves it)
    open(out, "w").write(frame_shape_map(html))
    return out


if __name__ == "__main__":
    if "--html-only" not in sys.argv:
        build()
    print(write_html())
