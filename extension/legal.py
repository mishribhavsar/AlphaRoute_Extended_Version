"""Checks that rerouted nets stay connected and follow layer directions."""
import numpy as np, fast
fast.maze = fast.cmaze
import real, run, attribution as A, router as R
for c in ('ARIANE', 'BSG'):
    data, net, _ = real.data_of(c, 2000); st = real.start_of(c, 2000); d = data['layerDirections']
    R.MAZE_MAX_AREA = 100000; cap, cells = st['cap'].copy(), st['cells']; pol = real.Policy(cap.shape); pol.adapt(R.OverflowAnalyzer().analyze(data['cap'], cap, d)); pol.update_history(cap)
    p = run.pick('psi', cells, cap, data['cap'], A.psi(cells, cap), 60)[1]; bad = n2 = 0
    for n in p:
        bb = R._get_ranges(net[n])
        for q in cells[n]: cap[q] += 1
        E, T = R.find_solution_with_rustworkx(n, cap, data, net, policy=pol, force_maze=True)
        _, cells[n] = R.find_solution_for_net(n, cap, data, net, R.RoutingMetrics(), policy=pol, force_maze=True)
        par = {}
        def f(x):
            par.setdefault(x, x)
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        for u, v in E:
            s = [abs(a - b) for a, b in zip(u, v)]
            if sum(s) != 1 or (s[1] and (d[u[0]] != 1 or u[0] == 0)) or (s[2] and (d[u[0]] != 0 or u[0] == 0)): bad += 1
            par[f(u)] = f(v)
        if len({f(t) for t in T}) != 1: bad += 1
        n2 += bb[4] * bb[5] <= 100000
    print(c, len(p), 'nets,', n2, 'by maze, illegal or open:', bad, 'directions', list(d))
