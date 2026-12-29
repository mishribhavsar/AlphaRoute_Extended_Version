"""Connection level rip-up with the Elmore slack guard (A12). Usage timed.py N iters circuits modes [pct]
modes are tg (guard on, window margin 8). TOL is the extra delay in ps allowed for sinks that already fail."""
import sys, os, json, time, ctypes, pickle, numpy as np
import fast, real, run, router as R
lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tconnlib.so'))
import glob, elmore as EL
from paths import BENCH, TECH
CLK = {'ARIANE': 8000.0, 'mempool_tile': 6000.0, 'NVDLA': 70000.0, 'BSG': 52000.0}
DEF = {'ARIANE': 'ariane', 'mempool_tile': 'mempool_tile_wrap', 'NVDLA': 'NV_NVDLA_partition_c', 'BSG': 'bsg_chip'}
fp, ip, bp = (ctypes.POINTER(t) for t in (ctypes.c_float, ctypes.c_int, ctypes.c_ubyte))
MX = 1 << 20
buf = np.empty(MX, np.int32)


class Net:
    __slots__ = ('t', 'e', 'p', 'm', 'u')


def build(name, net, shape):
    L, H, W = shape
    q = Net()
    t = R._collect_terminals(name, net, 0, 0)
    q.t = t
    q.e = fast.prim(t) if len(t) > 1 else []
    q.p, q.m, q.u = [None] * len(q.e), [8] * len(q.e), None
    return q


def edges(q, HW):
    """unique planar and via edges of a net"""
    if not q.p: return 0, 1
    a = np.concatenate([p[:-1] for p in q.p]); b = np.concatenate([p[1:] for p in q.p])
    lo, hi = np.minimum(a, b).astype(np.int64), np.maximum(a, b)
    k = np.unique(lo << 32 | hi)
    v = int(((k & 0xffffffff) - (k >> 32) == HW).sum())
    return len(k) - v, v


def timing(c, data, net, cells, shape):
    """root, sinks, loads, slack (ps), delay budget (ps) and criticality of every timed net"""
    L, H, W = shape
    lib = EL.lib_pins([f'{TECH}/lib/NangateOpenCellLibrary_typical.lib'] + sorted(glob.glob(f'{TECH}/lib/fakeram45_*.lib')))
    lib['fakeram45_256x64'] = lib['fakeram45_512x64']
    insts = {p[0].rsplit('/', 1)[0] for n in cells for p in net[n] if '/' in p[0]}
    d = DEF[c]
    M = EL.masters(f'{BENCH}/{d}/{d}.def', insts)
    G = EL.Net(shape, np.array(data['horizontal_GCell_edge_lengths']) / 2000, np.array(data['vertical_GCell_edge_lengths']) / 2000, data['layerDirections'], EL.via_r())
    def pin(nm):
        if '/' not in nm: return None
        i, p = nm.rsplit('/', 1); m = lib.get(M.get(i), {})
        return m.get(p) or m.get(p.split('[')[0])
    T = {}
    for n in cells:
        ps = net[n]; inf = [pin(p[0]) for p in ps]
        out = [i for i, d in enumerate(inf) if d and d[0] == 'output'] or [i for i, p in enumerate(ps) if '/' not in p[0]]
        if not out: continue
        dv = out[0]; cl = lambda i: (lambda z, x, y: (z * H + y) * W + x)(*ps[i][2][0])
        sk = [i for i in range(len(ps)) if i != dv]
        sl = np.array([ps[i][1] * 1e12 for i in sk])
        if not len(sk) or not (sl < 1e15).any(): continue
        caps = [inf[i][1] if inf[i] else 0.0 for i in sk]; sc = [cl(i) for i in sk]
        d0 = np.array(G.delays(cells[n], cl(dv), sc, caps)[0], float)
        tol = float(os.environ.get('TOL', '0'))
        bud = np.where(sl < 1e15, d0 + np.where(sl < 0, tol, sl) + 1.0, np.inf)
        T[n] = dict(root=cl(dv), sinks=sc, caps=caps, bud=bud, crit=float(min(0.99, max(0.0, 1 - sl[sl < 1e15].min() / CLK[c]))))
    return G, T


def main(N, I, c, mode, pct, pre=None):
    tag = f'{c}_{N}_{mode}_{pct}'
    out = f'{real.OUT}/{os.environ.get("PFX", "cn")}_{tag}.json'
    if os.path.exists(out) and len(json.load(open(out))['trace']) > I: return
    if pre: data, net, st = pre
    else: data, net, st = real.data_of(c, N)[0], real.data_of(c, N)[1], real.start_of(c, N)
    cap = np.ascontiguousarray(st['cap'].copy(), dtype=np.float32)
    L, H, W = cap.shape; HW = H * W
    flat = cap.ravel()
    cells = {n: s if isinstance(s, np.ndarray) else np.array([(z * H + y) * W + x for z, y, x in s], np.int64) for n, s in st['cells'].items()}
    wl = dict(st['wl'])
    an = R.OverflowAnalyzer(); pol = real.Policy(cap.shape)
    f = an.analyze(data['cap'], cap, data['layerDirections'])
    dirs = np.array(data['layerDirections'], np.int32)
    own = np.zeros(flat.size, np.uint8)
    C = {}
    zero = np.zeros(flat.size, np.uint8); Z_ = zero.ctypes.data_as(bp)
    M_, O_, D_ = cap.ctypes.data_as(fp), own.ctypes.data_as(bp), dirs.ctypes.data_as(ip)
    tr, ts, nm, wv = [run.stats(cap)], [], [], [[sum(v[0] for v in wl.values()), sum(v[1] for v in wl.values())]]
    t1 = time.time(); G, TM = timing(c, data, net, cells, cap.shape); tsetup = time.time() - t1; nrev = []; RL = []
    for it in range(I):
        t0 = time.time()
        pol.adapt(f); pol.update_history(cap)
        h = pol.history
        assert h.dtype == np.float32 and h.flags.c_contiguous
        H_ = h.ctypes.data_as(fp)
        o = np.maximum(-flat, 0)
        s = {n: float(o[u].sum()) for n, u in cells.items()}
        s = {n: v for n, v in s.items() if v > 0}
        k = max(1, len(s) * pct // 100)
        sel = [n for n, _ in sorted(s.items(), key=lambda x: (-x[1], x[0]))[:k]]
        cnt = [len(s), k, 0, 0]; rv = 0
        for n in sel:
            q = C.get(n)
            if q is None:
                q = C[n] = build(n, net, cap.shape)
            if not q.e: continue
            old = cells[n]; prev = list(q.p); wold = wl.get(n)
            tm = TM.get(n); wb = 1.0 - tm['crit'] if (tm and mode == 'tgw') else 1.0
            if q.p[0] is None or mode in ('net', 'net8'):
                rip = list(range(len(q.e)))
                first = q.p[0] is None
                if not first and mode == 'net':
                    q.m = [min(2 * m, 4096) for m in q.m]
                keep = old[:0]
            else:
                rip = [i for i, p in enumerate(q.p) if (flat[p] < 0).any()]
                if not rip: continue
                if mode == 'conn':
                    for i in rip: q.m[i] = min(2 * q.m[i], 4096)
                rs = set(rip)
                left = [p for i, p in enumerate(q.p) if i not in rs]
                keep = np.unique(np.concatenate(left)).astype(np.int64) if left else old[:0]
            flat[old] += 1
            flat[keep] -= 1
            own[keep] = 1
            new = [keep]
            cnt[2] += len(rip); cnt[3] += len(q.e)
            for i in rip:
                a, b = q.t[q.e[i][0]], q.t[q.e[i][1]]
                m = q.m[i]
                xl, xh = max(0, min(a[2], b[2]) - m), min(W - 1, max(a[2], b[2]) + m)
                yl, yh = max(0, min(a[1], b[1]) - m), min(H - 1, max(a[1], b[1]) + m)
                w, hh = xh - xl + 1, yh - yl + 1
                idx = lambda t: (t[0] * hh + t[1] - yl) * w + t[2] - xl
                g = lib.path2(M_, H_, Z_ if mode == 'noown' else O_, L, H, W, D_, xl, xh, yl, yh, ctypes.c_double(pol.present_factor), ctypes.c_double(pol.via_cost_base), idx(a), idx(b), buf.ctypes.data_as(ip), MX, ctypes.c_double(1.0), ctypes.c_double(wb))
                assert 0 < g < MX
                p = buf[:g].copy(); q.p[i] = p
                z = p[own[p] == 0].astype(np.int64)
                flat[z] -= 1; own[z] = 1; new.append(z)
            u = np.concatenate(new); own[u] = 0
            cells[n] = u
            wl[n] = edges(q, HW)
            if tm and mode in ('tg', 'tgw'):
                d = np.array([np.inf if x is None else x for x in G.delays(u, tm['root'], tm['sinks'], tm['caps'])[0]])
                if (d > tm['bud']).any():
                    flat[u] += 1; flat[old] -= 1; cells[n] = old; q.p = prev; wl[n] = wold; rv += 1; RL.append((it, n, float((d - tm['bud']).max()), float(np.min(np.where(np.isfinite(tm['bud']), d - tm['bud'], np.inf))), int((d > tm['bud']).sum()), len(d)))
        f = an.analyze(data['cap'], cap, data['layerDirections'])
        tr.append(run.stats(cap)); ts.append(time.time() - t0); nm.append(cnt); nrev.append(rv)
        wv.append([sum(v[0] for v in wl.values()), sum(v[1] for v in wl.values())])
        json.dump(dict(circuit=c, N=N, mode=mode, pct=pct, trace=tr, wv=wv, time=ts, count=nm, reverted=nrev, tsetup=tsetup, timed_nets=len(TM), revlog=RL), open(out, 'w'))
    used = np.zeros(flat.size)
    for u in cells.values(): used[u] += 1
    ok = bool(np.allclose(data['cap'].ravel() - used, flat, atol=1e-2))
    bad = 0  # every rerouted net must join all its pins
    for n, q in C.items():
        if not q.e or q.p[0] is None: continue
        for (a, b), p in zip(q.e, q.p):
            A_, B_ = [(t[0] * H + t[1]) * W + t[2] for t in (q.t[a], q.t[b])]
            d = np.abs(np.diff(p))
            if {int(p[0]), int(p[-1])} != {A_, B_} or not np.isin(d, (1, W, HW)).all(): bad += 1
        if len(np.setxor1d(np.unique(np.concatenate(q.p)), cells[n])): bad += 1
    d = json.load(open(out)); d.update(ok=ok, bad=bad); json.dump(d, open(out, 'w'))
    if os.environ.get('KEEPCELLS'): pickle.dump({n: u.astype(np.int64) for n, u in cells.items()}, open(out[:-5] + '_cells.pkl', 'wb'))
    if N > 0: np.save(f'{real.OUT}/map_{c}_{N}_tm_{mode}.npy', np.maximum(-cap, 0).sum(0))
    print(tag, 'reverted', nrev, [round(x[1]) for x in tr], 'ok', ok, 'bad', bad, 'time', round(sum(ts)), nm[0], nm[-1], wv[0], wv[-1], flush=True)


if __name__ == '__main__':
    for c in sys.argv[3].split(','):
        for mode in sys.argv[4].split(','):
            main(int(sys.argv[1]), int(sys.argv[2]), c, mode, int(sys.argv[5]) if len(sys.argv) > 5 else 20)
