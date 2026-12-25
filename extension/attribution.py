"""Overflow attribution and rip-up selection."""
import heapq
import numpy as np


def overflow_map(cap):
    return np.maximum(-cap, 0)


def users(net_cells):
    by = {}
    for n, cs in net_cells.items():
        for c in cs:
            by.setdefault(c, []).append(n)
    return by


def psi(net_cells, cap):
    o = overflow_map(cap)
    s = {n: float(sum(o[c] for c in cs)) for n, cs in net_cells.items()}
    return {n: v for n, v in s.items() if v > 0}


def phi(net_cells, cap):
    # exact Shapley value: overflow split equally among the users of a cell
    o = overflow_map(cap)
    d = {}
    for cs in net_cells.values():
        for c in cs:
            if o[c] > 0:
                d[c] = d.get(c, 0) + 1
    s = {n: float(sum(o[c] / d[c] for c in cs if o[c] > 0))
         for n, cs in net_cells.items()}
    return {n: v for n, v in s.items() if v > 0}


def top(scores, k):
    return [n for n, _ in sorted(scores.items(), key=lambda t: (-t[1], t[0]))[:k]]


def cover(net_cells, cap, k):
    # lazy greedy on F(R) = sum_c min(o_c, users of c in R)
    o = overflow_map(cap)
    hot = {n: [c for c in cs if o[c] > 0] for n, cs in net_cells.items()}
    res = {}
    for cs in hot.values():
        for c in cs:
            res[c] = float(o[c])
    gain = lambda n: sum(min(1.0, res[c]) for c in hot[n])
    h = [(-gain(n), n) for n in hot if hot[n]]
    heapq.heapify(h)
    out = []
    while h and len(out) < k:
        g, n = heapq.heappop(h)
        cur = gain(n)
        if cur <= 0:
            continue
        if h and cur < -h[0][0] - 1e-9:
            heapq.heappush(h, (-cur, n))
            continue
        out.append(n)
        for c in hot[n]:
            res[c] = max(0.0, res[c] - 1)
    return out


def released(net_cells, cap, sel):
    """Overflow that disappears when the nets in sel are lifted."""
    o, u = overflow_map(cap), {}
    for n in sel:
        for c in net_cells[n]:
            u[c] = u.get(c, 0) + 1
    return sum(min(float(o[c]), v) for c, v in u.items())


def fill(net_cells, cap, k):
    """Coverage first, then the Shapley ranking for the unused budget."""
    out = cover(net_cells, cap, k)
    if len(out) < k:
        have = set(out)
        out += [n for n in top(phi(net_cells, cap), k + len(out)) if n not in have][:k - len(out)]
    return out
