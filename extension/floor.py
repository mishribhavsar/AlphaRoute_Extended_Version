"""Lower bound on total overflow that holds for every possible routing."""
import numpy as np


def prep(data, net):
    cap, dirs = data['cap'], data['layerDirections']
    L, H, W = cap.shape
    hl = [z for z in range(1, L) if dirs[z] == 0]
    vl = [z for z in range(1, L) if dirs[z] == 1]
    pins = []
    for v in net.values():
        p = {(c[2], c[1]) for q in v for c in (q[2][:1] if len(q) == 3 else q[:1])}
        pins.append(p)
    ch, cv = np.maximum(cap[hl], 0).sum(0), np.maximum(cap[vl], 0).sum(0)
    return pins, ch, cv


def lines(pins, ch, cv):
    H, W = ch.shape
    dx, dy = np.zeros(W + 1), np.zeros(H + 1)
    for p in pins:
        ys, xs = [a for a, _ in p], [b for _, b in p]
        if max(xs) > min(xs):
            dx[min(xs)] += 1; dx[max(xs) + 1] -= 1
        if max(ys) > min(ys):
            dy[min(ys)] += 1; dy[max(ys) + 1] -= 1
    c = np.maximum(0, dx.cumsum()[:-1] - ch.sum(0)).sum()
    r = np.maximum(0, dy.cumsum()[:-1] - cv.sum(1)).sum()
    return float(c + r)


def access(data, net):
    # a pin on layer 0 can only leave through layer 1 of the same cell
    cap = data['cap']
    L, H, W = cap.shape
    d = np.zeros((H, W))
    for v in net.values():
        for y, x in {(c[2], c[1]) for q in v for c in (q[2][:1] if len(q) == 3 else q[:1]) if c[0] == 0}:
            d[y, x] += 1
    return np.maximum(0, d - cap[0]) + np.maximum(0, d - cap[1])


def bound(data, net):
    pins, ch, cv = prep(data, net)
    H, W = ch.shape
    leaf = access(data, net)
    stat = dict(line=lines(pins, ch, cv), access=float(leaf.sum()))

    def rec(y0, y1, x0, x1, loc):
        # loc = nets with a pin in the tile, flag = also has a pin outside
        if not loc:
            return 0.0
        if y1 - y0 == 1 and x1 - x0 == 1:
            return float(leaf[y0, x0])
        cr = sum(o for _, o in loc)
        q = 0.0
        if x0 > 0: q += ch[y0:y1, x0].sum()
        if x1 < W: q += ch[y0:y1, x1 - 1].sum() if x1 - x0 > 1 or x0 == 0 else 0
        if y0 > 0: q += cv[y0, x0:x1].sum()
        if y1 < H: q += cv[y1 - 1, x0:x1].sum() if y1 - y0 > 1 or y0 == 0 else 0
        own = max(0.0, cr - q)
        s = 0.0
        ym, xm = (y0 + y1 + 1) // 2, (x0 + x1 + 1) // 2
        for a, b in ((y0, ym), (ym, y1)):
            for c, d in ((x0, xm), (xm, x1)):
                if b > a and d > c:
                    sub = []
                    for p, o in loc:
                        q_ = [t for t in p if a <= t[0] < b and c <= t[1] < d]
                        if q_:
                            sub.append((q_, o or len(q_) < len(p)))
                    s += rec(a, b, c, d, sub)
        return max(own, s)

    stat['tile'] = rec(0, H, 0, W, [(p, False) for p in pins])
    stat['floor'] = max(stat.values())
    return stat
