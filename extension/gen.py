"""Synthetic designs with a controlled congestion topology."""
import numpy as np

KINDS = ('localized', 'structured', 'diffuse')
ALL = KINDS + ('mixed',)


def make(kind, seed, S=96, L=10, nets=6000, base=5):
    r = np.random.default_rng([ALL.index(kind), seed])
    mix = kind == 'mixed'
    cap = np.full((L, S, S), float(base), np.float32)
    cap[0] = 10
    share, spread, nh = 0.3, 4, 3
    if mix:
        share, spread, nh = r.uniform(0.05, 0.3), r.uniform(3, 8), int(r.integers(1, 4))
        nets = int(r.integers(5000, 7001))
        keep = set(r.permutation(4)[:r.integers(1, 4)].tolist())
    if mix or kind == 'structured':
        # macros block the lower six layers, pins stay in the channels
        q = S // 2
        for i, x0 in enumerate((6, q + 4)):
            for j, y0 in enumerate((6, q + 4)):
                if mix and 2 * i + j not in keep:
                    continue
                w, h = r.integers(S // 4 + 2, S // 4 + 8, 2)
                cap[1:7, y0:y0 + h, x0:x0 + w] = 0
    hot = r.integers(S // 5, S - S // 5, (nh, 2))
    out = {}
    for i in range(nets):
        if (mix or kind == 'localized') and r.random() < share:
            c = hot[r.integers(nh)] + r.normal(0, spread, 2)
        else:
            c = r.uniform(0, S, 2)
        sp = min(S * 0.45, r.lognormal(1.4, 0.75))
        if r.random() < 0.02:
            sp = r.uniform(0.3, 0.5) * S  # long nets, L routed at first
        m = int(r.choice([2, 3, 4, 5], p=[.6, .2, .12, .08]))
        P = []
        while len(P) < m:
            x, y = np.clip(np.rint(c + r.uniform(-sp, sp, 2)), 0, S - 1).astype(int)
            if cap[1, y, x] == 0:
                c = c + r.uniform(-2, 2, 2)
                c = np.clip(c, 0, S - 1)
                continue
            P.append((x, y))
        sl = float(r.normal(2e-10, 3e-10))
        out[f'n{i}'] = tuple((f'p{j}', sl, [(0, int(x), int(y))]) for j, (x, y) in enumerate(P))
    data = dict(cap=cap, nLayers=L, xSize=S, ySize=S,
                layerDirections=[0] + [(z + 1) % 2 for z in range(1, L)])
    return data, out


def save(data, net, stem):
    """Write ISPD style .cap and .net files that utils.py can read."""
    L, S = data['nLayers'], data['xSize']
    with open(stem + '.cap', 'w') as f:
        f.write(f'{L} {S} {S}\n1 1 ' + ' '.join(['1'] * L) + '\n')
        f.write((' '.join(['4200'] * (S - 1)) + '\n') * 2)
        for z in range(L):
            f.write(f'metal{z + 1} {data["layerDirections"][z]} 0\n')
            for row in data['cap'][z]:
                f.write(' '.join(f'{v:g}' for v in row) + '\n')
    with open(stem + '.net', 'w') as f:
        for n, pins in net.items():
            f.write(n + '\n(\n' + ''.join(f'{p}, {s}, {c}\n' for p, s, c in pins) + ')\n')
