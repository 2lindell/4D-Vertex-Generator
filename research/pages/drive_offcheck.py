# Cross-check the formal names list against the Drive .off files and our viewer shapes, combinatorially.
# For each viewer shape with a formal name: the list entries it could be (its own entry, or every variant of a
# 'variant x or y' stem), their codes (= kideca-120-19 ...), the Drive file of each code; a frame-free fingerprint of
# each (cell types, face sizes, edge classes, and a Weisfeiler-Lehman hash of the vertex/edge/face/cell incidence
# graph), and of our shape (orbit of its seed under the symmetry, convex hull). Same WL hash = same face lattice.
# usage: offcheck.py <drive 4D symmetries dir> <out.json> [symmetry ...]
import sys, os, re, json, glob, collections
sys.path.insert(0, '/home/user/4D-Vertex-Generator/research/pages'); sys.path.insert(0, '/home/user/4D-Vertex-Generator/src')
import numpy as np, networkx as nx
import formal_names as F
from four_d_vertex_generator.library import named_symmetry
from four_d_vertex_generator.generation import generate_vertices_from_seed
from four_d_vertex_generator.off import compute_convex_hull
DRIVE, OUT = sys.argv[1], sys.argv[2]
SYMS = sys.argv[3:] or ['kidecaic', 'kicontic', 'oxitic', 'ixitic']
CODE = re.compile(r'= ([a-z0-9,]+-\d+-\d+)')
def read_off(path):
    toks = [l.split('#')[0].split() for l in open(path)]
    toks = [t for t in toks if t]
    assert toks[0][0] == '4OFF', path
    nv, nf, ne, nc = map(int, toks[1]); r = 2
    V = np.array([list(map(float, t)) for t in toks[r:r + nv]]); r += nv
    faces = [list(map(int, t[1:])) for t in toks[r:r + nf]]; r += nf
    cells = [list(map(int, t[1:])) for t in toks[r:r + nc]]
    return V, faces, cells
def fingerprint(faces, cells):
    edges = {}
    for fi, f in enumerate(faces):
        for a, b in zip(f, f[1:] + f[:1]):
            edges.setdefault((min(a, b), max(a, b)), []).append(fi)
    G = nx.Graph()
    for fi, f in enumerate(faces):
        G.add_node(('f', fi), t='f')
        for a, b in zip(f, f[1:] + f[:1]):
            e = (min(a, b), max(a, b)); G.add_node(('e', e), t='e'); G.add_edge(('f', fi), ('e', e))
            for v in e: G.add_node(('v', v), t='v'); G.add_edge(('e', e), ('v', v))
    ctype = collections.Counter(); ecells = collections.Counter()
    for ci, c in enumerate(cells):
        G.add_node(('c', ci), t='c')
        for fi in c: G.add_edge(('c', ci), ('f', fi))
        vs = {v for fi in c for v in faces[fi]}
        ctype[f'{len(vs)}v{len(c)}f'] += 1
    for e in edges:
        ecells[len({ci for ci in G.neighbors(('e', e)) if ci[0] == 'c'} | {n for fi in edges[e] for n in G.neighbors(('f', fi)) if n[0] == 'c'})] += 1
    return {'V': len({v for f in faces for v in f}), 'F': len(faces), 'E': len(edges), 'C': len(cells),
            'cells': dict(sorted(ctype.items())), 'faces': dict(sorted(collections.Counter(map(len, faces)).items())),
            'edge classes': dict(sorted(ecells.items(), reverse=True)),
            'wl': nx.weisfeiler_lehman_graph_hash(G, node_attr='t', iterations=6)}
def ours(sym, shape):
    seed = np.array([float(x) for x in shape['seed'].split(',')])
    V = generate_vertices_from_seed(seed, named_symmetry(sym))
    faces, cells = compute_convex_hull(V)
    return fingerprint(faces, cells)
drive = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(DRIVE, '**', '*.off'), recursive=True)}
L = F.parse_list(); M = F.viewer_maps()
cache = {}
def dfp(code):
    if code not in cache: cache[code] = fingerprint(*read_off(drive[code])[1:]) if code in drive else None
    return cache[code]
out = json.load(open(OUT)) if os.path.exists(OUT) else {}
for sym in SYMS:
    res = out.setdefault(sym, {})
    for sh in M[sym]:
        formal = sh.get('formal')
        if not formal or sh['id'] in res or not sh.get('seed'): continue
        stem = re.sub(r' variant [\d or]+$', '', formal)
        cands = [e for e in L.get(sym, []) if e.get('name') and (e['name'] == formal or (formal != stem and re.sub(r' variant \d+$', '', e['name']) == stem))]
        try: mine = ours(sym, sh)
        except Exception as ex: res[sh['id']] = {'formal': formal, 'error': f'our hull: {ex}'}; continue
        rows = []
        for e in cands:
            m = CODE.search(e.get('rest', '')); code = m.group(1) if m else None
            d = dfp(code) if code else None
            rows.append({'entry': e['name'], 'code': code, 'in drive': d is not None,
                         'same lattice': d is not None and d['wl'] == mine['wl'],
                         'same counts': d is not None and all(d[k] == mine[k] for k in ('V', 'F', 'E', 'C', 'cells', 'faces', 'edge classes'))})
        hit = [r['entry'] for r in rows if r['same lattice']]
        res[sh['id']] = {'formal': formal, 'ours': {k: v for k, v in mine.items() if k != 'wl'}, 'candidates': rows,
                         'resolved': hit[0] if len(hit) == 1 else None}
        print(sym, sh['id'], '|', formal, '->', hit or [(r['code'], r['in drive']) for r in rows], flush=True)
        json.dump(out, open(OUT, 'w'), indent=1)
