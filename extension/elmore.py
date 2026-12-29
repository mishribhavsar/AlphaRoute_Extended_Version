"""Elmore delay of routed nets with the public NanGate45 parasitics."""
import re, io, gzip, collections
from collections import deque
import numpy as np

from paths import TECH
# set_layer_rc of OpenROAD's nangate45 platform, kohm/um and fF/um (liberty units)
RW = {k: (float(v[0]), float(v[1])) for k, v in
      ((l.split()[2], (l.split()[4], l.split()[6])) for l in open(f'{TECH}/setRC.tcl') if l.startswith('set_layer_rc -layer'))}


def via_r():
    """single cut via resistance from the tech LEF, in kohm"""
    out, lay = {}, None
    for l in open(f'{TECH}/lef/NangateOpenCellLibrary.tech.lef'):
        t = l.split()
        if t[:1] == ['LAYER']: lay = t[1]
        elif lay and lay.startswith('via') and t[:1] == ['RESISTANCE']: out[lay] = float(t[1]) / 1000
    return out


def lib_pins(paths):
    """direction and capacitance (fF) of each pin or bus of each cell"""
    out = {}
    for p in paths:
        cell = pin = None; dirn = cap = None; depth = 0; pdepth = None
        for l in open(p, errors='replace'):
            s = l.strip()
            m = re.match(r'cell\s*\(\s*"?([\w]+)"?\s*\)', s)
            if m: cell = m.group(1); out.setdefault(cell, {})
            m = re.match(r'(pin|bus)\s*\(\s*"?([\w\[\]]+)"?\s*\)', s)
            if m and cell and pin is None:
                pin, pdepth, dirn, cap = m.group(2), depth, None, None
            if pin is not None:
                m = re.match(r'direction\s*:\s*"?(\w+)', s)
                if m and dirn is None: dirn = m.group(1)
                m = re.match(r'capacitance\s*:\s*([\d.eE+-]+)', s)
                if m and cap is None: cap = float(m.group(1))
            depth += l.count('{') - l.count('}')
            if pin is not None and depth <= pdepth:
                out[cell][pin] = (dirn, cap or 0.0); pin = None
    return out


def masters(path, insts):
    """master of each instance from the DEF components"""
    out = {}
    with (gzip.open(path, 'rt', errors='replace') if path.endswith('.gz') else open(path, errors='replace')) as f:
        on = False
        for l in f:
            if l.startswith('COMPONENTS'): on = True; continue
            if l.startswith('END COMPONENTS'): break
            if on and l.startswith('- '):
                t = l.split()
                if t[1] in insts: out[t[1]] = t[2]
    return out


class Net:
    def __init__(self, shape, hl, vl, dirs, vr):
        self.L, self.H, self.W = shape
        self.hl, self.vl, self.dirs = hl, vl, dirs
        names = [f'metal{z + 1}' for z in range(self.L)]
        self.r = np.array([RW[n][0] for n in names]); self.c = np.array([RW[n][1] for n in names])
        self.rv = np.array([vr[f'via{z + 1}'] for z in range(self.L - 1)])

    def delays(self, cells, root, sinks, caps):
        """Elmore delay (ps) at each sink, total wire cap (fF), wirelength (um). None for an unreached sink."""
        L, H, W = self.L, self.H, self.W
        S = set(int(c) for c in cells)
        HW = H * W
        par, order, ed = {root: -1}, [root], {}
        q = deque([root])
        while q:
            u = q.popleft(); z, r = divmod(u, HW); y, x = divmod(r, W)
            nb = []
            if z > 0:
                if self.dirs[z] == 0:
                    if x > 0: nb.append((u - 1, self.r[z], self.c[z], self.hl[x - 1]))
                    if x < W - 1: nb.append((u + 1, self.r[z], self.c[z], self.hl[x]))
                else:
                    if y > 0: nb.append((u - W, self.r[z], self.c[z], self.vl[y - 1]))
                    if y < H - 1: nb.append((u + W, self.r[z], self.c[z], self.vl[y]))
            if z > 0: nb.append((u - HW, self.rv[z - 1], 0.0, 0.0))
            if z < L - 1: nb.append((u + HW, self.rv[z], 0.0, 0.0))
            for v, rr, cc, ln in nb:
                if v in S and v not in par:
                    par[v] = u; order.append(v); q.append(v)
                    ed[v] = (rr * ln if ln else rr, cc * ln, ln)
        sub = collections.defaultdict(float)
        for p, cp in zip(sinks, caps): sub[p] += cp
        for v in reversed(order):
            if v != root:
                R_, C_, _ = ed[v]
                sub[par[v]] += sub[v] + C_
        t = {root: 0.0}
        for v in order[1:]:
            R_, C_, _ = ed[v]
            t[v] = t[par[v]] + R_ * (C_ / 2 + sub[v])
        wc = sum(e[1] for e in ed.values()); wl = sum(e[2] for e in ed.values())
        return [t.get(p) for p in sinks], wc, wl, len(S) - len(order)
