"""Policy studies with the compiled search. Usage: study2.py N iters circuits limits configs (limit 0 = no limit)"""
import sys, os, json, time, numpy as np
import fast
fast.maze = fast.cmaze
import real, run, attribution as A, router as R
N, I = int(sys.argv[1]), int(sys.argv[2])
for c in sys.argv[3].split(','):
    for lim in map(int, sys.argv[4].split(',')):
        for name in sys.argv[5].split(','):
            tag = f'{c}_{N}_{lim}_{name}'
            out = f'{real.OUT}/{os.environ.get("PFX", "s2")}_{tag}.json'
            if os.path.exists(out) and len(json.load(open(out))['trace']) > I: continue
            R.MAZE_MAX_AREA = lim or 10 ** 12
            sel, pct, drop, mz, g = real.CFG[name]
            data, net, _ = real.data_of(c, N)
            st = real.start_of(c, N)
            cap, cells, m, an = st['cap'].copy(), st['cells'], R.RoutingMetrics(), R.OverflowAnalyzer()
            pol = real.Policy(cap.shape, drop, g)
            f = an.analyze(data['cap'], cap, data['layerDirections'])
            wl, tr, wv, t, nm, par = st['wl'], [run.stats(cap)], [], [], [], []
            wv.append([sum(v[0] for v in wl.values()), sum(v[1] for v in wl.values())])
            for _ in range(I):
                t0 = time.time()
                pol.adapt(f); pol.update_history(cap)
                sc = A.psi(cells, cap); k = max(1, len(sc) * pct // 100)
                p = run.pick(sel, cells, cap, data['cap'], sc, k)[1]
                ar = [(lambda b: b[4] * b[5])(R._get_ranges(net[n])) for n in p]
                nm.append([len(sc), len(p), sum(a <= R.MAZE_MAX_AREA for a in ar)])
                for n in p:
                    for q in cells[n]: cap[q] += 1
                    a, b = m.total_wirelength, m.total_vias
                    _, cells[n] = R.find_solution_for_net(n, cap, data, net, m, policy=pol, force_maze=True)
                    wl[n] = (m.total_wirelength - a, m.total_vias - b)
                f = an.analyze(data['cap'], cap, data['layerDirections'])
                tr.append(run.stats(cap)); t.append(time.time() - t0); par.append(pol.params_dict())
                wv.append([sum(v[0] for v in wl.values()), sum(v[1] for v in wl.values())])
                json.dump(dict(circuit=c, N=N, lim=lim, cfg=name, trace=tr, wv=wv, time=t, maze=nm, par=par), open(out, 'w'))
            used = np.zeros_like(cap)
            for cs in cells.values():
                for q in cs: used[q] += 1
            ok = bool(np.allclose(data['cap'] - used, cap, atol=1e-2))
            d = json.load(open(out)); d['ok'] = ok; json.dump(d, open(out, 'w'))
            if os.environ.get('KEEPCELLS'):
                import pickle; L_, H_, W_ = cap.shape
                pickle.dump({n: np.array(sorted((z * H_ + y) * W_ + x for z, y, x in cs), np.int64) for n, cs in cells.items()}, open(out[:-5] + '_cells.pkl', 'wb'))
            if name in ('base', 'g0.5'):
                np.savez_compressed(f'{real.OUT}/{os.environ.get("PFX", "s2")}_{tag}.npz', cap=cap, hist=pol.history)
            print(tag, [round(x[1]) for x in tr], ok, round(sum(t)), nm[0], wv[-1], flush=True)
            del data, net, st, cap, cells
