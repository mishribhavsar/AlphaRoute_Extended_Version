"""Rip-up and reroute studies on the ISPD 2025 circuits."""
import os, sys, time, json, pickle, contextlib, io
import numpy as np
from multiprocessing import Pool
import fast, run, floor as F, attribution as A
import router as R
from utils import read_cap, read_net

from paths import DATA as D, OUT
os.makedirs(OUT, exist_ok=True)
fast.on()


class Policy(run.Policy):
    """History is multiplied by g before the new overflow is added."""
    def __init__(self, shape, drop=None, g=1.0):
        super().__init__(shape, drop)
        self.g = g

    def update_history(self, cap):
        if self.g != 1.0:
            self.history *= self.g
        super().update_history(cap)


# name = (selection, rip-up pct, dropped part, maze, decay)
CFG = {'base': ('psi', 20, None, True, 1.0)}
CFG.update({f'g{g}': ('psi', 20, None, True, g) for g in (0.95, 0.9, 0.8, 0.7, 0.5, 0.3, 0.0)})
CFG.update({s: (s, 20, None, True, 1.0) for s in ('phi', 'cover', 'switch')})
CFG.update({'no_' + d: ('psi', 20, d, True, 1.0) for d in ('history', 'present', 'rule_via', 'rule_alpha', 'rule_pf', 'growth')})
CFG.update({f'rho{p}': ('psi', p, None, True, 1.0) for p in (10, 30, 40)})


def data_of(c, N):
    p = f'{OUT}/in_{c}_{N}.pkl'
    if os.path.exists(p):
        return pickle.load(open(p, 'rb'))
    with contextlib.redirect_stderr(io.StringIO()):
        data, net = read_cap(f'{D}/{c}.cap'), read_net(f'{D}/{c}.net')
    order = R.order_nets(net, data, max_nets=None if N < 0 else N)
    net = {n: net[n] for n in order}
    pickle.dump((data, net, order), open(p, 'wb'))
    return data, net, order


def start_of(c, N):
    p = f'{OUT}/st_{c}_{N}.pkl'
    if os.path.exists(p):
        return pickle.load(open(p, 'rb'))
    data, net, order = data_of(c, N)
    cap, cells, wl, m, t = data['cap'].copy(), {}, {}, R.RoutingMetrics(), time.time()
    for n in order:
        a, b = m.total_wirelength, m.total_vias
        _, cells[n] = R.find_solution_for_net(n, cap, data, net, m)
        wl[n] = (m.total_wirelength - a, m.total_vias - b)
    t = time.time() - t
    f = R.OverflowAnalyzer().analyze(data['cap'], cap, data['layerDirections'])
    om = run.stats(cap)
    ps, ph = A.psi(cells, cap), A.phi(cells, cap)
    info = dict(circuit=c, N=N, nets=len(order), grid=list(cap.shape), t=t, om=om, wl=m.total_wirelength, vias=m.total_vias,
                sum_psi=sum(ps.values()), sum_phi=sum(ph.values()), ov_nets=len(ps), finger=run.finger(data['cap'], cap, f, sum(ps.values()), om[0]),
                layers=[float(v) for v in A.overflow_map(cap).sum((1, 2))], floor=F.bound(data, net))
    json.dump(info, open(f'{OUT}/info_{c}_{N}.json', 'w'))
    np.save(f'{OUT}/map_{c}_{N}_start.npy', A.overflow_map(cap).sum(0))
    s = dict(cap=cap, cells=cells, wl=wl)
    pickle.dump(s, open(p, 'wb'))
    return s


def go(job):
    c, N, name, iters = job
    out, ck = f'{OUT}/r_{c}_{N}_{name}.json', f'{OUT}/ck_{c}_{N}_{name}.pkl'
    if os.path.exists(out) and len(json.load(open(out))['trace']) > iters:
        return c, N, name, 'done before'
    data, net, _ = data_of(c, N)
    sel, pct, drop, mz, g = CFG[name]
    an, dirs, m = R.OverflowAnalyzer(), data['layerDirections'], R.RoutingMetrics()
    if os.path.exists(ck):
        s = pickle.load(open(ck, 'rb'))
    else:
        st = start_of(c, N)
        cap = st['cap'].copy()
        s = dict(cap=cap, cells=st['cells'], wl=st['wl'], pol=Policy(cap.shape, drop, g), f=an.analyze(data['cap'], cap, dirs),
                 tr=[run.stats(cap)], rules=[], nr=[], t=[], par=[], wv=[(sum(v[0] for v in st['wl'].values()), sum(v[1] for v in st['wl'].values()))], lay=[], kap=[])
    cap, cells, wl, pol = s['cap'], s['cells'], s['wl'], s['pol']
    while len(s['nr']) < iters:
        t0 = time.time()
        pol.adapt(s['f'])
        pol.update_history(cap)
        sc = A.psi(cells, cap)
        s['kap'].append(sum(sc.values()) / max(s['tr'][-1][0], 1e-9))
        if not sc:
            break
        k = max(1, len(sc) * pct // 100)
        rule, pick = run.pick(sel, cells, cap, data['cap'], sc, k)
        for n in pick:
            for q in cells[n]:
                cap[q] += 1
            a, b = m.total_wirelength, m.total_vias
            _, cells[n] = R.find_solution_for_net(n, cap, data, net, m, policy=pol, force_maze=mz)
            wl[n] = (m.total_wirelength - a, m.total_vias - b)
        s['f'] = an.analyze(data['cap'], cap, dirs)
        s['tr'].append(run.stats(cap)); s['rules'].append(rule); s['nr'].append(len(pick)); s['t'].append(time.time() - t0); s['par'].append(pol.params_dict())
        s['wv'].append((sum(v[0] for v in wl.values()), sum(v[1] for v in wl.values())))
        s['lay'].append([float(v) for v in A.overflow_map(cap).sum((1, 2))])
        if N < 0:
            pickle.dump(s, open(ck + '.tmp', 'wb')); os.replace(ck + '.tmp', ck)
        json.dump(dict(circuit=c, N=N, cfg=name, trace=s['tr'], rules=s['rules'], ripped=s['nr'], time=s['t'], params=s['par'], wv=s['wv'], layers=s['lay'], kappa=s['kap'], feats=s['f'].get('congested_pct')), open(out, 'w'))
    used = np.zeros_like(cap)
    for cs in cells.values():
        for q in cs:
            used[q] += 1
    ok = bool(np.allclose(data['cap'] - used, cap, atol=1e-2))
    np.save(f'{OUT}/map_{c}_{N}_{name}.npy', A.overflow_map(cap).sum(0))
    r = json.load(open(out)); r['consistent'] = ok; json.dump(r, open(out, 'w'))
    return c, N, name, [round(t[1]) for t in s['tr']], ok, round(sum(s['t']))


if __name__ == '__main__':
    N, iters, procs = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    jobs = [(c, N, n, iters) for n in sys.argv[5].split(',') for c in sys.argv[4].split(',')]
    for c in sys.argv[4].split(','):
        start_of(c, N); print('start', c, N, flush=True)
    with Pool(procs, maxtasksperchild=1) as p:
        for r in p.imap_unordered(go, jobs, chunksize=1):
            print(*r, flush=True)
