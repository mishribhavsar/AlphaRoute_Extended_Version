"""Complete netlist of one circuit in one process, with cells kept as flat arrays. Usage: full.py circuit iters"""
import sys, os, json, time, pickle, io, contextlib, numpy as np
import fast
fast.maze = fast.cmaze
import real, run, conn, router as R
from utils import read_cap, read_net
c, I = sys.argv[1], int(sys.argv[2])
t0 = time.time()
with contextlib.redirect_stderr(io.StringIO()):
    data, net = read_cap(f'{real.D}/{c}.cap'), read_net(f'{real.D}/{c}.net')
order = R.order_nets(net, data, max_nets=None)
print(c, len(order), 'read', round(time.time() - t0), flush=True)
L, H, W = data['cap'].shape
fl = lambda s: np.array([(z * H + y) * W + x for z, y, x in s], np.int32)
p = f'{real.OUT}/fst_{c}.pkl'
if os.path.exists(p): st = pickle.load(open(p, 'rb'))
else:
    cap, cells, wl, m, t0 = data['cap'].copy(), {}, {}, R.RoutingMetrics(), time.time()
    for i, n in enumerate(order):
        a, b = m.total_wirelength, m.total_vias
        _, s = R.find_solution_for_net(n, cap, data, net, m); cells[n] = fl(s)
        wl[n] = (m.total_wirelength - a, m.total_vias - b)
        if i % 100000 == 0: print(i, round(time.time() - t0), flush=True)
    st = dict(cap=cap, cells=cells, wl=wl, t=time.time() - t0); pickle.dump(st, open(p, 'wb'))
print('start', run.stats(st['cap']), flush=True)
conn.main(-1, I, c, 'fix8', 20, (data, net, dict(cap=st['cap'], cells=dict(st['cells']), wl=st['wl'])))
# the published rule, whole nets with an area limit of 15,000
out = f'{real.OUT}/s2_{c}_-1_15000_base.json'
if not os.path.exists(out):
    R.MAZE_MAX_AREA = 15000
    cap, cells, wl = st['cap'].copy(), dict(st['cells']), dict(st['wl']); flat = cap.ravel(); m, an = R.RoutingMetrics(), R.OverflowAnalyzer(); pol = real.Policy(cap.shape)
    f = an.analyze(data['cap'], cap, data['layerDirections']); tr, ts = [run.stats(cap)], []
    wv = [[sum(v[0] for v in wl.values()), sum(v[1] for v in wl.values())]]
    for _ in range(5):
        t0 = time.time(); pol.adapt(f); pol.update_history(cap); o = np.maximum(-flat, 0)
        s = {n: float(o[u].sum()) for n, u in cells.items()}; s = {n: v for n, v in s.items() if v > 0}
        for n, _v in sorted(s.items(), key=lambda x: (-x[1], x[0]))[:max(1, len(s) // 5)]:
            flat[cells[n]] += 1; a, b = m.total_wirelength, m.total_vias
            _, q = R.find_solution_for_net(n, cap, data, net, m, policy=pol, force_maze=True); cells[n] = fl(q); wl[n] = (m.total_wirelength - a, m.total_vias - b)
        f = an.analyze(data['cap'], cap, data['layerDirections']); tr.append(run.stats(cap)); ts.append(time.time() - t0)
        wv.append([sum(v[0] for v in wl.values()), sum(v[1] for v in wl.values())])
        json.dump(dict(circuit=c, N=-1, lim=15000, cfg='base', trace=tr, wv=wv, time=ts, maze=[[len(s)]]), open(out, 'w')); print('old', [round(x[1]) for x in tr], flush=True)
