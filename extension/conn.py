"""Connection level rip-up. Usage conn.py N iters circuits modes [pct]
modes are conn (connection score, growing window), fix8 (window margin stays 8), net (whole net ripped, growing window)"""
import sys, os, json, time, ctypes, pickle, numpy as np
import fast, real, run, router as R
lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'connlib.so'))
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
        cnt = [len(s), k, 0, 0]
        for n in sel:
            q = C.get(n)
            if q is None:
                q = C[n] = build(n, net, cap.shape)
            if not q.e: continue
            old = cells[n]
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
                g = lib.path2(M_, H_, Z_ if mode == 'noown' else O_, L, H, W, D_, xl, xh, yl, yh, ctypes.c_double(pol.present_factor), ctypes.c_double(pol.via_cost_base), idx(a), idx(b), buf.ctypes.data_as(ip), MX)
                assert 0 < g < MX
                p = buf[:g].copy(); q.p[i] = p
                z = p[own[p] == 0].astype(np.int64)
                flat[z] -= 1; own[z] = 1; new.append(z)
            u = np.concatenate(new); own[u] = 0
            cells[n] = u
            wl[n] = edges(q, HW)
        f = an.analyze(data['cap'], cap, data['layerDirections'])
        tr.append(run.stats(cap)); ts.append(time.time() - t0); nm.append(cnt)
        wv.append([sum(v[0] for v in wl.values()), sum(v[1] for v in wl.values())])
        json.dump(dict(circuit=c, N=N, mode=mode, pct=pct, trace=tr, wv=wv, time=ts, count=nm), open(out, 'w'))
    used = np.zeros(flat.size)
    for u in cells.values(): used[u] += 1
    ok = bool(np.allclose(data['cap'].ravel() - used, flat, atol=1e-2))
    bad = 0  # every rerouted net must join all its pins
    for n, q in C.items():
        if not q.e: continue
        for (a, b), p in zip(q.e, q.p):
            A_, B_ = [(t[0] * H + t[1]) * W + t[2] for t in (q.t[a], q.t[b])]
            d = np.abs(np.diff(p))
            if {int(p[0]), int(p[-1])} != {A_, B_} or not np.isin(d, (1, W, HW)).all(): bad += 1
        if len(np.setxor1d(np.unique(np.concatenate(q.p)), cells[n])): bad += 1
    d = json.load(open(out)); d.update(ok=ok, bad=bad); json.dump(d, open(out, 'w'))
    if os.environ.get('KEEPCELLS'): pickle.dump({n: u.astype(np.int64) for n, u in cells.items()}, open(out[:-5] + '_cells.pkl', 'wb'))
    if N > 0: np.save(f'{real.OUT}/map_{c}_{N}_cn_{mode}.npy', np.maximum(-cap, 0).sum(0))
    print(tag, [round(x[1]) for x in tr], 'ok', ok, 'bad', bad, 'time', round(sum(ts)), nm[0], nm[-1], wv[0], wv[-1], flush=True)


if __name__ == '__main__':
    for c in sys.argv[3].split(','):
        for mode in sys.argv[4].split(','):
            main(int(sys.argv[1]), int(sys.argv[2]), c, mode, int(sys.argv[5]) if len(sys.argv) > 5 else 20)
