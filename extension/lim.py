"""Maze area limit study at 2,000 nets with the compiled search. Usage: lim.py circuits limits iters"""
import sys, os, json, time, numpy as np
import fast
fast.maze = fast.cmaze
import real, run, attribution as A, router as R
I = int(sys.argv[3])
for c in sys.argv[1].split(','):
    for lim in map(int, sys.argv[2].split(',')):
        out = f'{real.OUT}/lim_{c}_{lim}.json'
        if os.path.exists(out) and len(json.load(open(out))['trace']) > I: continue
        R.MAZE_MAX_AREA = lim
        data, net, _ = real.data_of(c, 2000)
        st = real.start_of(c, 2000)
        cap, cells, m, an = st['cap'].copy(), st['cells'], R.RoutingMetrics(), R.OverflowAnalyzer()
        pol = real.Policy(cap.shape)
        f = an.analyze(data['cap'], cap, data['layerDirections'])
        wl, tr, wv, t, nm = st['wl'], [run.stats(cap)], [], [], []
        ar = {n: (lambda b: b[4] * b[5])(R._get_ranges(net[n])) for n in cells}
        wv.append([sum(v[0] for v in wl.values()), sum(v[1] for v in wl.values())])
        for _ in range(I):
            t0 = time.time()
            pol.adapt(f); pol.update_history(cap)
            sc = A.psi(cells, cap); k = max(1, len(sc) * 20 // 100)
            p = run.pick('psi', cells, cap, data['cap'], sc, k)[1]
            nm.append([len(p), sum(ar[n] <= lim for n in p)])
            for n in p:
                for q in cells[n]: cap[q] += 1
                a, b = m.total_wirelength, m.total_vias
                _, cells[n] = R.find_solution_for_net(n, cap, data, net, m, policy=pol, force_maze=True)
                wl[n] = (m.total_wirelength - a, m.total_vias - b)
            f = an.analyze(data['cap'], cap, data['layerDirections'])
            tr.append(run.stats(cap)); t.append(time.time() - t0)
            wv.append([sum(v[0] for v in wl.values()), sum(v[1] for v in wl.values())])
            json.dump(dict(circuit=c, lim=lim, trace=tr, wv=wv, time=t, maze=nm), open(out, 'w'))
        used = np.zeros_like(cap)
        for cs in cells.values():
            for q in cs: used[q] += 1
        ok = bool(np.allclose(data['cap'] - used, cap, atol=1e-2))
        np.save(f'{real.OUT}/map_{c}_2000_lim{lim}.npy', A.overflow_map(cap).sum(0))
        print(c, lim, [round(x[1]) for x in tr], ok, round(sum(t)), nm[0], wv[0], wv[-1], flush=True)
