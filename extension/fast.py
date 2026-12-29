"""Array based graph build for router.py. Same nodes, edges, order and weights."""
import functools
import os
import sys
import numpy as np
import rustworkx as rx
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import router as R

f32 = np.float32


def topo(L, H, W, dirs):
    return (small if H * W <= 1200 else mk)(L, H, W, dirs)


def mk(L, H, W, dirs):
    idx = np.arange(L * H * W).reshape(L, H, W)
    a, b = [], []
    for z in range(1, L):
        if dirs[z] == 0:
            a.append(idx[z, :, :-1].ravel()); b.append(idx[z, :, 1:].ravel())
        elif dirs[z] == 1:
            a.append(idx[z, :-1, :].ravel()); b.append(idx[z, 1:, :].ravel())
    a = np.concatenate(a); b = np.concatenate(b)
    va, vb = idx[:-1].ravel(), idx[1:].ravel()
    return a, b, a.tolist() + va.tolist(), b.tolist() + vb.tolist(), len(va)


small = functools.lru_cache(maxsize=256)(mk)


def supp(pol, sub, hs, a, b):
    s = hs[a] + hs[b]
    m = np.maximum(0.0, -sub.astype(np.float64))
    return s.astype(np.float64) + pol.present_factor * (m[a] + m[b]) + 0.0


def build(sub, hs, dirs, base, clip, pol, via):
    L, H, W = sub.shape
    a, b, ea, eb, nv = topo(L, H, W, dirs)
    c = f32(11.0) - sub.ravel()
    if clip:
        c = np.maximum(f32(0), c)
    w = f32(base) + c[a] + c[b]
    if pol is not None:
        w = w + supp(pol, sub.ravel(), hs.ravel(), a, b).astype(f32)
    G = rx.PyGraph()
    G.add_nodes_from(range(L * H * W))
    G.add_edges_from(list(zip(ea, eb, w.tolist() + [via] * nv)))
    return G


def plain(pol):
    return pol is None or not (pol._partition_boost or pol._keepout_boxes
                               or pol._max_layer_allowed is not None)


def steiner(net, M, dc, dn, pol, bb, terms):
    x0, y0, x1, y1, w, h = bb
    s = np.s_[:, y0:y1 + 1, x0:x1 + 1]
    sub = M[s]
    L, H, W = sub.shape
    sl = R._net_min_slack(dn[net])
    cr = min(1.0, max(0.0, -sl / 1e-8)) if sl < 0 else 0.0
    via = (pol.via_cost_base if pol is not None else 40.0) * (1.0 - 0.3 * cr)
    G = build(sub, None if pol is None else pol.history[s], tuple(dc['layerDirections']),
              10.0 - cr * 3.0, False, pol, via)
    t = list(dict.fromkeys(z * H * W + y * W + x for z, y, x in terms))
    if len(t) < 2:
        return [], terms
    T = rx.steiner_tree(G, t, weight_fn=float)
    q = lambda i: (i // (H * W), i % (H * W) // W, i % W)
    return [(q(u), q(v)) for u, v in T.edge_list()], terms


_mst_cache = {}


def prim(t):
    k = (len(t), hash(tuple(t)))
    if len(t) < 60:
        return _prim0(t)
    if k not in _mst_cache:
        _mst_cache[k] = _prim0(t)
    return _mst_cache[k]


def _prim0(t):
    n = len(t)
    P = np.array(t)
    done, cost, par, out = np.zeros(n, bool), np.full(n, np.inf), np.full(n, -1), []
    cost[0] = 0
    for _ in range(n):
        u = int(np.argmin(np.where(done, np.inf, cost)))
        done[u] = True
        if par[u] >= 0:
            out.append((int(par[u]), u))
        d = np.abs(P - P[u]) @ np.array([40, 1, 1])
        m = ~done & (d < cost)
        cost[m], par[m] = d[m], u
    return out


def maze(net, M, dc, dn, pol, bb, terms, margin=8):
    x0, y0, x1, y1, w, h = bb
    if len(terms) < 2:
        return [], terms
    L, FH, FW = M.shape
    xl, xh = max(0, x0 - margin), min(FW - 1, x1 + margin)
    yl, yh = max(0, y0 - margin), min(FH - 1, y1 + margin)
    s = np.s_[:, yl:yh + 1, xl:xh + 1]
    sub = M[s]
    _, H, W = sub.shape
    G = build(sub, None if pol is None else pol.history[s], tuple(dc['layerDirections']),
              10.0, True, pol, pol.via_cost_base if pol else 40.0)
    nid = lambda t: t[0] * H * W + (y0 + t[1] - yl) * W + x0 + t[2] - xl
    q = lambda i: (i // (H * W), yl + i % (H * W) // W - y0, xl + i % W - x0)
    E = set()
    for a, b in prim(terms):
        p = rx.dijkstra_shortest_paths(G, nid(terms[a]), target=nid(terms[b]), weight_fn=float)
        p = [q(i) for i in p[nid(terms[b])]]
        E.update((min(u, v), max(u, v)) for u, v in zip(p, p[1:]))
    return [tuple(e) for e in E], terms


slow = R.find_solution_with_rustworkx


def solve(net, M, dc, dn, policy=None, force_maze=False):
    bb = R._get_ranges(dn[net])
    area = bb[4] * bb[5]
    if not plain(policy):
        return slow(net, M, dc, dn, policy, force_maze)
    t = R._collect_terminals(net, dn, bb[0], bb[1])
    if force_maze and area <= R.MAZE_MAX_AREA:
        return maze(net, M, dc, dn, policy, bb, t)
    if area > R.MAX_STEINER_AREA:
        return slow(net, M, dc, dn, policy, force_maze)
    return steiner(net, M, dc, dn, policy, bb, t)


def _full_mst():
    # _mst_l_route without the 1,000 pin skip, with the array Prim (same tree)
    import inspect
    src = inspect.getsource(R._mst_l_route)
    a, b = src.index("    in_mst = [False] * n"), src.index("    edge_set = set()")
    src = src[:a] + "    mst_edges_idx = _prim(terminals)\n\n" + src[b:]
    src = src.replace("    if len(terminals) > 1000: return set()\n", "")
    ns = R.__dict__
    ns['_prim'] = prim
    old = ns['_mst_l_route']
    exec(src, ns)
    new = ns['_mst_l_route']
    ns['_mst_l_route'] = old
    return new


FULL, SKIP = _full_mst(), R._mst_l_route


def on(all_nets=True):
    R.find_solution_with_rustworkx = solve
    R._mst_l_route = FULL if all_nets else SKIP


def off():
    R.find_solution_with_rustworkx = slow


import ctypes
_c = None


def cmaze(net, M, dc, dn, pol, bb, terms, margin=8):
    """Same window, weights and pin order as maze, with a compiled search."""
    global _c
    if _c is None:
        _c = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'grid.so'))
    x0, y0, x1, y1, w, h = bb
    if len(terms) < 2:
        return [], terms
    L, FH, FW = M.shape
    xl, xh = max(0, x0 - margin), min(FW - 1, x1 + margin)
    yl, yh = max(0, y0 - margin), min(FH - 1, y1 + margin)
    H, W = yh - yl + 1, xh - xl + 1
    dirs = np.array(dc['layerDirections'], dtype=np.int32)
    nid = lambda t: t[0] * H * W + (y0 + t[1] - yl) * W + x0 + t[2] - xl
    q = lambda i: (i // (H * W), yl + i % (H * W) // W - y0, xl + i % W - x0)
    fp, ip = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
    mx = 400000
    out = np.empty(mx, dtype=np.int32)
    assert M.dtype == np.float32 and M.flags.c_contiguous
    hs = None if pol is None else pol.history.ctypes.data_as(fp)
    E = set()
    for a, b in prim(terms):
        k = _c.path(M.ctypes.data_as(fp), hs, L, FH, FW, dirs.ctypes.data_as(ip), xl, xh, yl, yh, ctypes.c_double(pol.present_factor if pol else 0.0),
                    ctypes.c_double(pol.via_cost_base if pol else 40.0), nid(terms[a]), nid(terms[b]), out.ctypes.data_as(ip), mx)
        assert k < mx
        p = [q(int(i)) for i in out[:k]]
        E.update((min(u, v), max(u, v)) for u, v in zip(p, p[1:]))
    return [tuple(e) for e in E], terms
