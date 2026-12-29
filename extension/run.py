import os, sys, time, json, random
import numpy as np
from multiprocessing import Pool
import fast, gen, floor as F, attribution as A
import router as R

ITERS = int(os.environ.get('ITERS', 5))


class Policy(R.AdaptivePolicy):
    """AdaptivePolicy with one part switched off."""
    def __init__(self, shape, drop=None):
        super().__init__(shape)
        self.drop = drop
        if drop in ('growth', 'alpha_fixed'):
            self.alpha_growth = 1.0
        if drop == 'present':
            self.present_factor = 0.0

    def adapt(self, f):
        a, p, v = self.alpha, self.present_factor, self.via_cost_base
        super().adapt(f)
        if self.drop in ('rule_pf', 'rules'): self.present_factor = p
        if self.drop in ('rule_alpha', 'rules', 'alpha_fixed'): self.alpha = a
        if self.drop in ('rule_via', 'rules'): self.via_cost_base = v
        if self.drop == 'via_always': self.via_cost_base = max(20.0, v * 0.92)
        return self.params_dict()

    def update_history(self, cap):
        if self.drop != 'history':
            super().update_history(cap)


RULE = {'localized': 'cover', 'structured': 'phi', 'diffuse': 'phi'}


def kind_of(g, b):
    return 'structured' if b > 0.1 else 'localized' if g > 0.6 else 'diffuse'


def tiles(o, b=8):
    H, W = o.shape[1:]
    return o.sum(0)[:H // b * b, :W // b * b].reshape(H // b, b, W // b, b).sum((1, 3))


def pick(sel, cells, cap, orig, s, k):
    """Rule used in this iteration and the nets it selects."""
    if sel == 'switch':
        c = A.cover(cells, cap, k)
        return ('cover', c) if len(c) == k else ('phi', A.top(A.phi(cells, cap), k))
    if sel == 'dyn':
        b = float((orig[1:] < np.median(orig[1:]) / 2).mean())
        sel = RULE[kind_of(gini(tiles(A.overflow_map(cap))), b)]
    f = {'psi': lambda: A.top(s, k), 'phi': lambda: A.top(A.phi(cells, cap), k),
         'cover': lambda: A.cover(cells, cap, k), 'fill': lambda: A.fill(cells, cap, k)}
    return sel, f[sel]()


# name = (selection, rip-up pct, dropped part, maze)
CFG = {f'{s}_{p}': (s, p, None, True) for s in ('random', 'psi', 'phi', 'cover', 'fill', 'switch', 'dyn') for p in (20,)}
CFG.update({f'{s}_{p}': (s, p, None, True) for s in ('psi', 'cover') for p in (10, 30)})
CFG.update({'no_' + d: ('psi', 20, d, True) for d in
            ('history', 'present', 'growth', 'rule_pf', 'rule_alpha', 'rule_via', 'rules')})
CFG.update({d: ('psi', 20, d, True) for d in ('alpha_fixed', 'via_always')})
CFG['switch_fixed'] = ('switch', 20, 'alpha_fixed', True)
CFG['no_maze'] = ('psi', 20, None, False)
CFG['sized_maze'] = ('psi', 20, None, 'sized')  # maze only above the Steiner area limit


def stats(cap):
    o = A.overflow_map(cap)
    return float(o.sum()), float((o ** 2).sum()), int((o > 0).sum())


def gini(v):
    v = np.sort(v.ravel())
    n = len(v)
    return float(2 * (np.arange(1, n + 1) * v).sum() / (n * v.sum()) - (n + 1) / n) if v.sum() else 0.0


def finger(orig, cap, f, sps, om):
    o = A.overflow_map(cap)
    H, W = o.shape[1:]
    b = 8
    t = o.sum(0)[:H // b * b, :W // b * b].reshape(H // b, b, W // b, b).sum((1, 3))
    return dict(gini=gini(t), blocked=float((orig[1:] < np.median(orig[1:]) / 2).mean()), fc=f['congested_pct'],
                corr=f['util_overflow_corr'], kappa=sps / max(om, 1e-9), top=f['top_layers'][0][1]['pct'])


def initial(data, net):
    cap, m = data['cap'].copy(), R.RoutingMetrics()
    cells, wl = {}, {}
    for n in R.order_nets(net, data):
        a, b = m.total_wirelength, m.total_vias
        _, cells[n] = R.find_solution_for_net(n, cap, data, net, m)
        wl[n] = (m.total_wirelength - a, m.total_vias - b)
    return cap, cells, wl


def reroute(data, net, start, cfg, seed):
    sel, pct, drop, mz = cfg
    cap, cells, wl = start[0].copy(), dict(start[1]), dict(start[2])
    an, m, rnd = R.OverflowAnalyzer(), R.RoutingMetrics(), random.Random(seed)
    pol, dirs = Policy(cap.shape, drop), data['layerDirections']
    f = an.analyze(data['cap'], cap, dirs)
    tr, rel, nr, st, t0, rules = [stats(cap)], [], [], 0.0, time.time(), []
    for _ in range(ITERS):
        pol.adapt(f)
        pol.update_history(cap)
        t = time.time()
        s = A.psi(cells, cap)
        if not s:
            break
        k = max(1, len(s) * pct // 100)
        used_rule, c = (sel, rnd.sample(sorted(s), k)) if sel == 'random' else pick(sel, cells, cap, data['cap'], s, k)
        rules.append(used_rule)
        st += time.time() - t
        rel.append(A.released(cells, cap, c) / tr[-1][0])
        nr.append(len(c))
        for n in c:
            for q in cells[n]:
                cap[q] += 1
            bb = R._get_ranges(net[n])
            fm = bb[4] * bb[5] > R.MAX_STEINER_AREA if mz == 'sized' else mz
            a, b = m.total_wirelength, m.total_vias
            _, cells[n] = R.find_solution_for_net(n, cap, data, net, m, policy=pol, force_maze=fm)
            wl[n] = (m.total_wirelength - a, m.total_vias - b)
        f = an.analyze(data['cap'], cap, dirs)
        tr.append(stats(cap))
    used = np.zeros_like(cap)
    for cs in cells.values():
        for q in cs:
            used[q] += 1
    return dict(trace=tr, rules=rules, released=rel, ripped=nr, sel_t=st, time=time.time() - t0,
                wl=sum(v[0] for v in wl.values()), vias=sum(v[1] for v in wl.values()),
                consistent=bool(np.allclose(data['cap'] - used, cap)), params=pol.params_dict(),
                layers=[float(v) for v in A.overflow_map(cap).sum((1, 2))])


def one(job):
    kind, seed, names = job
    fast.on()
    data, net = gen.make(kind, seed)
    start = initial(data, net)
    cap, cells, _ = start
    f = R.OverflowAnalyzer().analyze(data['cap'], cap, data['layerDirections'])
    om, sps, sph = stats(cap)[0], sum(A.psi(cells, cap).values()), sum(A.phi(cells, cap).values())
    head = dict(kind=kind, seed=seed, omega0=om, sum_psi=sps, sum_phi=sph,
                floor=F.bound(data, net), finger=finger(data['cap'], cap, f, sps, om))
    return [dict(head, cfg=n, **reroute(data, net, start, CFG[n], seed)) for n in names]


if __name__ == '__main__':
    lo, hi, dst = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    names = sys.argv[4].split(',') if len(sys.argv) > 4 else list(CFG)
    res = json.load(open(dst)) if os.path.exists(dst) else []
    done = {(r['kind'], r['seed']) for r in res}
    kinds = os.environ.get('KINDS', ','.join(gen.KINDS)).split(',')
    only = [int(x) for x in os.environ.get('SEEDS', '').split(',') if x]
    jobs = [(k, s, names) for s in (only or range(lo, hi)) for k in kinds if (k, s) not in done]
    with Pool(2, maxtasksperchild=1) as p:
        for r in p.imap_unordered(one, jobs):
            res += r
            json.dump(res, open(dst, 'w'))
            print(len(res), r[0]['kind'], r[0]['seed'], {x['cfg']: int(x['trace'][-1][0]) for x in r},
                  'O0', r[0]['omega0'], r[0]['floor'], {k: round(v, 2) for k, v in r[0]['finger'].items()},
                  [''.join(q[0] for q in x['rules']) for x in r], 't', round(sum(x['time'] for x in r)), flush=True)
