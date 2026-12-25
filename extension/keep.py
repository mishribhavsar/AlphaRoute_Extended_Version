"""Same runs as real.py at 2,000 nets, keeping the final capacity and history arrays."""
import sys, numpy as np
import real, run, attribution as A, router as R
for c in ('mempool_tile', 'ARIANE', 'BSG', 'NVDLA'):
    for name in ('base', 'g0.5'):
        data, net, _ = real.data_of(c, 2000)
        sel, pct, drop, mz, g = real.CFG[name]
        st = real.start_of(c, 2000)
        cap, cells, m, an = st['cap'].copy(), st['cells'], R.RoutingMetrics(), R.OverflowAnalyzer()
        pol = real.Policy(cap.shape, drop, g)
        f = an.analyze(data['cap'], cap, data['layerDirections'])
        tr, hs = [run.stats(cap)[1]], []
        for _ in range(10):
            pol.adapt(f); pol.update_history(cap); hs.append(float(pol.history.sum()))
            sc = A.psi(cells, cap); k = max(1, len(sc) * pct // 100)
            for n in run.pick(sel, cells, cap, data['cap'], sc, k)[1]:
                for q in cells[n]: cap[q] += 1
                _, cells[n] = R.find_solution_for_net(n, cap, data, net, m, policy=pol, force_maze=mz)
            f = an.analyze(data['cap'], cap, data['layerDirections']); tr.append(run.stats(cap)[1])
        np.savez_compressed(f'{real.OUT}/keep_{c}_{name}.npz', cap=cap, hist=pol.history, hs=hs, tr=tr)
        print(c, name, [round(t) for t in tr], [round(h) for h in hs], flush=True)
