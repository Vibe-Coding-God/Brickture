"""Choose which plate goes where.

The model
---------
For every plate size, color, rotation and position there is a yes/no variable x.

    minimize   total color error of the picture
    such that  every stud is covered by at most one plate
               every (size, color) is used at most as often as you own it

A stud that stays bare shows the baseplate under it and pays that baseplate's own
color error plus `bare_penalty`, so a solution always exists, even with few bricks.
Which baseplate lies where is chosen in boards.py, using the prices from step 1.

How it is solved
----------------
1. Solve the linear relaxation (x may be fractional) by column generation: start
   with a small set of placements and keep adding those that could still help.
   Its value is a proven lower bound: no arrangement can do better.
2. Keep the placements the relaxation is sure about; solve the rest exactly.
3. Until time runs out, lift the plates out of a small area (or two) and refill
   it optimally, with the leftover pile available too.
"""
from collections import Counter
from dataclasses import dataclass, field
import time

import highspy
import numpy as np
import scipy.sparse as sp

from .lang import tr

INF = highspy.kHighsInf
CROSS = 60.0       # cost of a plate across a join that plates should stay off: less than a bare stud
MISS = 2000.0      # cost of each plate missing from a connection rule (see links.py)


@dataclass(frozen=True)
class Plate:
    """One placed plate. row/col = top-left stud; h x w = studs covered."""
    row: int
    col: int
    h: int
    w: int
    size: tuple      # (short, long)
    color: int       # index into Problem.colors

    def with_color(self, color):
        return Plate(self.row, self.col, self.h, self.w, self.size, color)

    @property
    def studs(self):
        return [(self.row + a, self.col + b) for a in range(self.h) for b in range(self.w)]


@dataclass
class Problem:
    target_lab: np.ndarray        # (R, C, 3)
    colors: list                  # color names
    color_lab: np.ndarray         # (n_colors, 3)
    inventory: dict               # {(size, color index): count}
    base_lab: np.ndarray          # baseplate color: one (3,) for all, or (R, C, 3) per stud
    bare_penalty: float = 30.0
    loud: float = 0.0             # extra cost for bricks more vivid than the photo at that spot
    region: np.ndarray | None = None   # (R, C) ints: a plate must lie within one region
    mask: np.ndarray | None = None     # (R, C) bools: studs that are part of the picture
    locked: list = field(default_factory=list)   # plates that must stay where they are
    apart: np.ndarray | None = None    # (R, C) ints: a plate should lie within one of these, if it can


@dataclass
class Solution:
    plates: list
    cost: float
    bound: float | None           # proven lower bound, None if not available
    seconds: float
    shape: tuple
    ended: str = "time"           # time, best (proven), settled (no longer improving) or stopped

    @property
    def gap(self):
        """How far from the best possible, at most (0.01 = 1%)."""
        if self.bound is None:
            return None
        return max(0.0, (self.cost - self.bound) / max(self.cost, 1.0))


class _Model:
    """Vectorized placement costs. A placement is (orientation o, position p, color c)."""

    def __init__(self, pb: Problem):
        self.pb = pb
        self.R, self.C = R, C = pb.target_lab.shape[:2]
        self.N = R * C
        t = pb.target_lab.reshape(-1, 3)
        self.err = ((t[:, None] - pb.color_lab[None]) ** 2).sum(2) / 100.0      # (N, K)
        vivid = np.hypot(pb.color_lab[:, 1], pb.color_lab[:, 2]) - np.hypot(t[:, 1], t[:, 2])[:, None]
        self.err += pb.loud * np.maximum(vivid, 0) ** 2 / 100.0
        base = np.broadcast_to(pb.base_lab, (R, C, 3)).reshape(-1, 3)
        self.bare = ((t - base) ** 2).sum(1) / 100.0 + pb.bare_penalty
        self.K = len(pb.colors)
        self.sizes = sorted({s for (s, c), n in pb.inventory.items() if n > 0})
        self.stock = np.zeros((len(self.sizes), self.K))
        for (s, c), n in pb.inventory.items():
            if n > 0:
                self.stock[self.sizes.index(s), c] = n
        # locked plates use up stock and studs; plates locked but no longer owned are fine
        self.picture = np.ones(self.N, bool) if pb.mask is None else pb.mask.ravel().copy()
        self.free = self.picture.copy()
        for pl in pb.locked:
            for r, c in pl.studs:
                self.free[r * C + c] = False
            if pl.size in self.sizes:
                k = self.sizes.index(pl.size)
                self.stock[k, pl.color] = max(0, self.stock[k, pl.color] - 1)
        self.orient = []      # (size index, h, w, top-left rows, top-left cols)
        for k, (a, b) in enumerate(self.sizes):
            for h, w in dict.fromkeys([(a, b), (b, a)]):
                if h > R or w > C:
                    continue
                r, c = np.mgrid[0:R - h + 1, 0:C - w + 1].reshape(2, -1)
                if pb.region is not None:     # all studs in one region: their variance is zero
                    g = pb.region.reshape(-1, 1).astype(float)
                    one = self.box(g, h, w, r, c)[:, 0]
                    two = self.box(g * g, h, w, r, c)[:, 0]
                    ok = np.abs(two * (h * w) - one * one) < 0.5
                    r, c = r[ok], c[ok]
                ok = self.box(self.free.astype(float)[:, None], h, w, r, c)[:, 0] > h * w - 0.5
                r, c = r[ok], c[ok]
                if len(r):
                    self.orient.append((k, h, w, r, c))
        gain = self.err - self.bare[:, None]
        self.cost = [self.box(gain, h, w, r, c) for _, h, w, r, c in self.orient]
        if pb.apart is not None:
            g = pb.apart.reshape(-1, 1).astype(float)
            for (_, h, w, r, c), cost in zip(self.orient, self.cost):
                one, two = (self.box(v, h, w, r, c)[:, 0] for v in (g, g * g))
                cost[np.abs(two * (h * w) - one * one) > 0.5] += CROSS
        self.offset = np.array([0] + list(np.cumsum([m.size for m in self.cost])))

    def box(self, v, h, w, r, c):
        """Sum of per-stud values v (N, m) over every h x w rectangle at (r, c)."""
        g = np.zeros((self.R + 1, self.C + 1, v.shape[1]))
        g[1:, 1:] = v.reshape(self.R, self.C, -1).cumsum(0).cumsum(1)
        return g[r + h, c + w] - g[r, c + w] - g[r + h, c] + g[r, c]

    def reduced(self, pi, mu):
        """Reduced cost of every placement, given stud prices pi and stock prices mu."""
        out = []
        for (k, h, w, r, c), cost in zip(self.orient, self.cost):
            out.append(cost - self.box(pi[:, None], h, w, r, c) - mu[k][None])
        return out

    def decode(self, ids):
        o = np.searchsorted(self.offset, ids, "right") - 1
        rest = ids - self.offset[o]
        return o, rest // self.K, rest % self.K

    def columns(self, ids):
        """Sparse constraint matrix and costs for the given placement ids."""
        o, p, c = self.decode(ids)
        rows, cols, obj = [], [], np.empty(len(ids))
        for oi in np.unique(o):
            k, h, w, r0, c0 = self.orient[oi]
            j = np.where(o == oi)[0]
            obj[j] = self.cost[oi][p[j], c[j]]
            a, b = np.mgrid[0:h, 0:w].reshape(2, -1)
            st = (r0[p[j]][:, None] + a) * self.C + c0[p[j]][:, None] + b
            rows += [st.ravel(), self.N + k * self.K + c[j]]
            cols += [np.repeat(j, h * w), j]
        rows, cols = (np.concatenate(v) if v else np.empty(0, int) for v in (rows, cols))
        A = sp.csc_matrix((np.ones(len(rows)), (rows, cols)),
                          shape=(self.N + self.stock.size, len(ids)))
        return A, obj

    def rhs(self):
        return np.concatenate([self.free.astype(float), self.stock.ravel()])

    def plates(self, ids):
        out = []
        for o, p, c in zip(*self.decode(np.asarray(ids, int))):
            k, h, w, r0, c0 = self.orient[o]
            out.append(Plate(int(r0[p]), int(c0[p]), h, w, self.sizes[k], int(c)))
        return out

    def ids_of(self, plates):
        """Inverse of plates(); plates that are not legal placements are dropped."""
        look = {(k, h, w): (i, {(int(a), int(b)): n for n, (a, b) in enumerate(zip(r, c))})
                for i, (k, h, w, r, c) in enumerate(self.orient)}
        out = []
        for pl in plates:
            if pl.size not in self.sizes:
                continue
            hit = look.get((self.sizes.index(pl.size), pl.h, pl.w))
            if hit and (pl.row, pl.col) in hit[1]:
                out.append(self.offset[hit[0]] + hit[1][pl.row, pl.col] * self.K + pl.color)
        return np.array(out, int)


def _highs(A, obj, ub, integer=False, interior=False, vertex=True, limit=10.0, top=None):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(max(limit, 0.05)))
    if integer:
        h.setOptionValue("mip_rel_gap", 1e-4)
    if interior:
        h.setOptionValue("solver", "ipm")
        h.setOptionValue("run_crossover", "on" if vertex else "off")
        if not vertex:
            h.setOptionValue("ipm_optimality_tolerance", 1e-4)
    lp = highspy.HighsLp()
    lp.num_row_, lp.num_col_ = A.shape
    if top is None:
        top = np.ones(len(obj)) if integer else np.full(len(obj), INF)
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = obj, np.zeros(len(obj)), top
    lp.row_lower_, lp.row_upper_ = np.full(A.shape[0], -INF), ub
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    if integer:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * len(obj)
    h.passModel(lp)
    h.run()
    return h


def _pick_greedy(m, order, ids=(), room=None):
    """Take placements in the given order whenever they still fit."""
    used_stud = ~m.free if room is None else room[0].copy()
    stock = m.stock.copy() if room is None else room[1].copy()
    taken = list(ids)
    o, p, c = m.decode(order)
    for i, oi, pi, ci in zip(order, o, p, c):
        k, h, w, r0, c0 = m.orient[oi]
        if stock[k, ci] < 1:
            continue
        r, q = r0[pi], c0[pi]
        idx = ((r + np.arange(h))[:, None] * m.C + q + np.arange(w)).ravel()
        if used_stud[idx].any():
            continue
        used_stud[idx] = True
        stock[k, ci] -= 1
        taken.append(i)
    return np.array(taken, int)


def _color_prices(m, rounds=300):
    """A price per stud for each color, high when the color is scarce.

    Comes from a simpler problem that ignores plate shapes. It only guides which
    placements the relaxation starts with, so it does not need to be exact.
    """
    cap = (m.stock * np.array([a * b for a, b in m.sizes])[:, None]).sum(0)
    gain = (m.err - m.bare[:, None])[m.free]
    n = len(gain)
    step = 0.5 * np.median(m.err - m.err.min(1, keepdims=True)) + 1e-9
    price, best, best_price = np.zeros(m.K), -np.inf, np.zeros(m.K)
    for k in range(rounds):
        r = gain + price
        c = r.argmin(1)
        v = r[np.arange(n), c]
        used = np.bincount(c[v < 0], minlength=m.K)
        value = np.minimum(v, 0).sum() - price @ cap
        if value > best:
            best, best_price = value, price.copy()
        price = np.maximum(0, price + step / (1 + k / 30) * (used - cap)
                           / np.maximum(cap, n / m.K / 4))
    return best_price


def _lower_bound(m, pi, mu):
    """Turn any stud/stock prices into a valid lower bound; also return all reduced costs."""
    rc = m.reduced(pi, mu)
    fix = np.zeros(m.N)
    for i, (k, h, w, r, c) in enumerate(m.orient):
        rc[i][:, m.stock[k] < 0.5] = 1e6      # not owned
        over = np.maximum(0, -rc[i].min(1)) / (h * w)
        for a in range(h):
            for b in range(w):
                np.maximum.at(fix, (r + a) * m.C + c + b, over)
    value = (pi - fix)[m.free].sum() + (mu * m.stock).sum() + m.bare[m.free].sum()
    return float(value), rc, m.bare + pi - fix


@dataclass
class Relaxation:
    ids: np.ndarray        # placements in the final small problem
    x: np.ndarray          # their (possibly fractional) values
    rc: np.ndarray         # reduced cost of every placement
    bound: float | None    # no arrangement can cost less than this
    price: np.ndarray      # what covering each stud is worth, in the same units as the cost


def relax(pb, limit, log=lambda s: None):
    """Relaxation only: how good could this set-up possibly be?"""
    m = _Model(pb)
    return _relax(m, limit, log) if m.orient else None


def _relax(m, limit, log):
    """Linear relaxation by column generation."""
    t0 = time.time()
    price = _color_prices(m)
    start = []
    for oi, (k, h, w, _, _) in enumerate(m.orient):
        v = np.where(m.stock[k] > 0, m.cost[oi] + price * (h * w), np.inf)
        top = min(2, m.K)
        best = np.argpartition(v, top - 1, axis=1)[:, :top]
        p = np.arange(len(v))[:, None]
        start.append((m.offset[oi] + p * m.K + best)[np.isfinite(v[p, best])])
    ids = np.unique(np.concatenate(start))
    have = np.zeros(m.offset[-1], bool)
    have[ids] = True
    bound, rc, stud_price = -np.inf, None, m.bare
    for rnd in range(5):
        A, obj = m.columns(ids)
        h = _highs(A, obj, m.rhs(), interior=True, vertex=False, limit=max(5, limit - (time.time() - t0)))
        dual = np.minimum(np.array(h.getSolution().row_dual), 0)
        if len(dual) != m.N + m.stock.size:
            break
        value, r, worth = _lower_bound(m, dual[:m.N], dual[m.N:].reshape(m.stock.shape))
        flat = np.concatenate([q.ravel() for q in r])
        if rc is None or value > bound:
            bound, rc, stud_price = max(bound, value), flat, worth
        new = np.where((flat < -1e-3) & ~have)[0]
        log(f"relaxation round {rnd + 1}: {len(ids)} placements, bound {value:.1f}, "
            f"{len(new)} more could help, {time.time() - t0:.1f}s")
        if len(new) < max(20, 0.005 * len(ids)) or time.time() - t0 > limit * 0.5:
            break
        new = new[np.argsort(flat[new])[:30000]]
        have[new] = True
        ids = np.concatenate([ids, new])
    if rc is None:
        _, r, _ = _lower_bound(m, np.zeros(m.N), np.zeros(m.stock.shape))
        rc = np.concatenate([q.ravel() for q in r])
        bound = None
    # a clean corner solution over the placements that can matter
    ids = np.argsort(rc, kind="stable")[:min(len(rc), 8 * m.N)]
    ids = np.sort(ids[rc[ids] < 1e5])
    A, obj = m.columns(ids)
    h = _highs(A, obj, m.rhs(), interior=True, limit=max(5, limit - (time.time() - t0)))
    x = np.array(h.getSolution().col_value)
    if len(x) != len(ids):
        x = np.zeros(len(ids))
    return Relaxation(ids, x, rc, bound, stud_price)


def _relax_linked(m, links, ids, rc):
    """The relaxation again, now with the connection rules, over the placements that matter.
    Returns (ids, values, reduced costs corrected for what the rules make a placement worth)."""
    A, obj = m.columns(ids)
    M = links.matrix(A[:m.N])
    need = links.needs
    if m.pb.locked:
        need = need - np.asarray(links.of_plates(m.pb.locked).sum(1)).ravel()
    R = len(need)
    B = sp.vstack([sp.hstack([A, sp.csc_matrix((A.shape[0], R))]),
                   sp.hstack([-M, -sp.identity(R)])]).tocsc()
    h = _highs(B, np.concatenate([obj, np.full(R, MISS)]), np.concatenate([m.rhs(), -need]),
               interior=True, limit=30)
    sol = h.getSolution()
    x, dual = np.array(sol.col_value), np.array(sol.row_dual)
    if len(x) != len(ids) + R or len(dual) != B.shape[0]:
        return ids, np.zeros(len(ids)), rc
    rc = rc.copy()
    rc[ids] = np.maximum(0, obj - B[:, :len(ids)].T @ np.minimum(dual, 0))
    return ids, x[:len(ids)], rc


class _State:
    """Current plates, kept as placement ids, with what is covered and what is left."""

    def __init__(self, m, ids):
        self.m, self.ids = m, np.asarray(ids, int)
        self.A, self.obj = m.columns(self.ids)
        self.left = m.rhs() - np.asarray(self.A.sum(1)).ravel()
        self.cost = float(m.bare[m.free].sum() + self.obj.sum())

    @property
    def room(self):
        n = self.m.N
        return self.left[:n] < 0.5, self.left[n:].reshape(self.m.stock.shape)


class _Pool:
    """The placements worth considering, indexed so that those inside an area are quick to find."""

    def __init__(self, m, ids):
        self.ids = np.sort(ids)
        self.A, self.obj = m.columns(self.ids)
        self.by_stud = self.A[:m.N].tocsr()
        self.studs = np.asarray(self.A[:m.N].sum(0)).ravel()
        self.stock_row = self.A[m.N:].tocsc().indices + m.N     # one stock row per placement


class _Net:
    """The connection rules, next to a pool of placements."""

    def __init__(self, m, links, pool):
        self.m, self.links, self.pool = m, links, pool
        self.refresh()

    def refresh(self):
        links = self.links
        self.M = links.matrix(self.pool.A[:self.m.N])
        locked = self.m.pb.locked
        self.have = np.asarray(links.of_plates(locked).sum(1)).ravel() if locked else 0.0
        self.need = links.needs - self.have

    def at(self, ids):
        return np.searchsorted(self.pool.ids, ids)

    def got(self, ids):
        return np.asarray(self.M[:, self.at(ids)].sum(1)).ravel()

    def short(self, ids):
        return np.maximum(0, self.need - self.got(ids))


def _refill(m, st, pool, area, limit, net=None, rc=None):
    """Lift every plate that lies fully inside `area` and refill it optimally. True if better."""
    in_area = np.asarray(st.A[:m.N].T @ area.astype(float)).ravel()
    size = np.asarray(st.A[:m.N].sum(0)).ravel()
    inside = in_area > size - 0.5
    left = st.left + np.asarray(st.A[:, np.where(inside)[0]].sum(1)).ravel()
    room = (left[:m.N] > 0.5) & area
    hit = np.asarray(pool.by_stud[np.where(room)[0]].sum(0)).ravel()
    cand = np.where((hit > pool.studs - 0.5) & (left[pool.stock_row] > 0.5))[0]
    if rc is not None and len(cand):        # fine tuning: only placements that could pay off
        own = np.isin(pool.ids[cand], st.ids[inside])
        cand = cand[own | (rc[pool.ids[cand]] < 25)]
    if len(cand) == 0 or len(cand) > 80000:
        return False
    A, obj = pool.A[:, cand], pool.obj[cand]
    rows = np.unique(A.indices)
    if net is None:
        h = _highs(A[rows].tocsc(), obj, left[rows], integer=True, limit=limit)
        n_x, miss_now = len(cand), lambda chosen: 0.0
        was = st.obj[inside].sum()
    else:                                   # also count what is missing from the connection rules
        still = net.need - net.got(st.ids[~inside])
        L = net.M[:, cand].tocsr()
        use = np.where((still > 0.5) & (np.diff(L.indptr) > 0))[0]
        L, still = L[use], still[use]
        old_at = np.searchsorted(cand, net.at(st.ids[inside]))
        broken = np.where(still - np.asarray(L[:, old_at].sum(1)).ravel() > 0.5)[0]
        k = len(broken)                     # rules that hold now must go on holding; others may slip
        slip = sp.csc_matrix((np.ones(k), (broken, np.arange(k))), shape=(len(use), k))
        B = sp.vstack([sp.hstack([A[rows], sp.csc_matrix((len(rows), k))]),
                       sp.hstack([-L, -slip])]).tocsc() if len(use) else A[rows].tocsc()
        h = _highs(B, np.concatenate([obj, np.full(k, MISS)]), np.concatenate([left[rows], -still]),
                   integer=True, limit=limit, top=np.concatenate([np.ones(len(cand)), np.ceil(still[broken])]))
        n_x = len(cand) + k

        def miss_now(chosen):
            return MISS * np.maximum(0, still - np.asarray(L[:, chosen].sum(1)).ravel()).sum() if len(use) else 0.0
        was = st.obj[inside].sum() + miss_now(old_at)
    x = np.array(h.getSolution().col_value)
    if len(x) != n_x:
        return False
    pick = np.where(x[:len(cand)] > 0.5)[0]
    if obj[pick].sum() + miss_now(pick) >= was - 1e-6:
        return False
    if (np.asarray(A[:, pick].sum(1)).ravel() > left + 1e-6).any():
        return False
    st.__init__(m, np.concatenate([st.ids[~inside], pool.ids[cand[pick]]]))
    return True


def solve(pb: Problem, seconds=60.0, seed=0, progress=None, start=None, log=lambda s: None,
          stop=lambda: False, settle=False, relaxed=None, links=None, quick=False, give_up=None):
    """Solve `pb`. progress(fraction, message, plates) is called along the way.

    start    plates to begin from (used when re-solving)
    stop     called often; return True to finish now with the best so far
    settle   also finish once the picture has stopped improving
    relaxed  a Relaxation of this very problem, if there already is one
    links    a links.Links: rules for holding the baseplates together
    quick    only repair `start` until it obeys `links`, then finish
    give_up  finish after this many seconds if the baseplates are not connected by then
    """
    t0 = time.time()
    say = progress or (lambda f, msg, plates: None)
    m = _Model(pb)
    if not m.orient:
        cost = float(_total(pb, m, pb.locked))
        return Solution(list(pb.locked), cost, None, time.time() - t0, (m.R, m.C), "best")
    say(0.02, tr("Working out the best use of your bricks", "正在计算怎样用好你的积木"), None)
    lp = relaxed or _relax(m, max(seconds * 0.6, 10), log)
    ids, x, rc, bound = lp.ids, lp.x, lp.rc, lp.bound
    cost_all = np.concatenate([c.ravel() for c in m.cost])
    area_of = np.concatenate([np.full(c.size, o[1] * o[2]) for o, c in zip(m.orient, m.cost)])

    # 1. take the placements the relaxation is sure about, 2. fill the holes optimally
    crossing = np.empty(0, int)
    if links:
        stacked = _stacked(m, links)            # would sit on one baseplate and cover it exactly
        rc = np.where(stacked, 1e6, rc)
        x, ids = x[~stacked[ids]], ids[~stacked[ids]]
        crossing = np.where((rc < 400) & (cost_all < 0) & _crosses(m, links.ix))[0]
        crossing = crossing[np.argsort(rc[crossing], kind="stable")[:60000]]
    if quick:
        x = np.zeros(len(ids))
    elif links:
        ids, x, rc = _relax_linked(m, links, np.union1d(ids, crossing[:8 * m.N]), rc)
        log(f"relaxation with connections, {time.time() - t0:.1f}s")
    by_x = np.argsort(-x, kind="stable")
    taken = _pick_greedy(m, ids[by_x[x[by_x] > 0.5]])
    st = _State(m, taken)
    near = np.argsort(rc, kind="stable")[:min(len(rc), 40 * m.N, 150000)]
    near = near[(rc[near] < 40) & (cost_all[near] < 0)]
    pool = _Pool(m, np.union1d(near, st.ids))
    holes = st.left[:m.N] > 0.5
    if holes.any() and not quick:
        _refill(m, st, pool, holes, max(3.0, min(15.0, seconds * 0.2)))

    # 3. anything still bare: every placement that fits, best value per stud first
    if (st.left[:m.N] > 0.5).any():
        ok = (st.left[:m.N] > 0.5).astype(float)[:, None]
        fits = np.concatenate([np.repeat(m.box(ok, h, w, r, c)[:, 0] > h * w - 0.5, m.K)
                               for _, h, w, r, c in m.orient])
        rest = np.where(fits & (cost_all < 0) & (rc < 1e5))[0]
        rest = rest[np.argsort(cost_all[rest] / area_of[rest])]
        st = _State(m, _pick_greedy(m, rest, st.ids, st.room))
        pool = _Pool(m, np.union1d(pool.ids, st.ids))
    other = None
    if start:
        mine = m.ids_of(start)
        if links:
            mine = mine[~stacked[mine]]
        other = _State(m, _pick_greedy(m, mine))
        pool = _Pool(m, np.union1d(pool.ids, other.ids))
    net, linked, safe, next_check = None, links is None, None, 0.0
    if links:
        pool = _Pool(m, np.union1d(pool.ids, crossing))
        net = _Net(m, links, pool)
    if other is not None:
        def worth(s):
            return s.cost + (MISS * net.short(s.ids).sum() if net else 0.0)
        if quick or worth(other) < worth(st):
            st = other
    log(f"first full layout: cost {st.cost:.1f}, bound {bound}, {time.time() - t0:.1f}s")

    # 4. improve: refill areas, aiming at plates that look overpriced and at bare studs
    rng = np.random.default_rng(seed)
    rr, cc = np.divmod(np.arange(m.N), m.C)
    free = np.where(m.free)[0]
    tries = wins = 0
    last = -9.0
    ended = "time"
    mark_cost, mark_time = np.inf, time.time() - t0
    fails = Counter()
    while time.time() - t0 < seconds:
        now = time.time() - t0
        short = net.short(st.ids) if net else np.zeros(0)
        if net and (short.sum() < 0.5 and (now >= next_check or not linked)
                    or now >= next_check and now - mark_time > 1.5):
            t1 = time.time()                 # the listed rules hold: are there others?
            if links.tighten(list(pb.locked) + m.plates(st.ids)):
                net.refresh()
                linked = False
                short = net.short(st.ids)
            elif short.sum() < 0.5:
                if not linked and safe is None:
                    log(f"baseplates connected after {time.time() - t0:.1f}s")
                linked = True
                if safe is None or st.cost < safe.cost:
                    safe = _State(m, st.ids)
            next_check = time.time() - t0 + max(2.0, 6 * (time.time() - t1))
        elif net and short.sum() > 0.5:
            linked = False
        if quick and linked:
            break
        if give_up is not None and now > give_up and not linked and safe is None:
            break
        if linked and bound is not None and st.cost - bound <= 1e-4 * max(1.0, st.cost):
            ended = "best"
            break
        if stop():
            ended = "stopped"
            break
        value = st.cost + MISS * short.sum()
        if value < mark_cost * (1 - 2e-4):
            mark_cost, mark_time = value, now
        elif settle and now - mark_time > max(15.0, 0.25 * now):
            ended = "settled"
            break
        if now - last > 1.0:
            last = now
            say(min(0.99, now / seconds), tr("Improving the picture", "正在改进画面"), list(pb.locked) + m.plates(st.ids))
        loss = np.asarray(st.A[:m.N] @ np.clip(rc[st.ids], 0, 1e3)).ravel()
        loss += (st.left[:m.N] > 0.5) * 20
        weight = np.where(m.free, loss + 0.3 * loss[m.free].mean() + 1e-3, 0)
        weight /= weight.sum()
        n_win = 1 if rng.random() < 0.4 else 2
        size = int(rng.integers(7, 13)) if n_win == 1 else int(rng.integers(5, 9))
        if net:                              # the rules make areas slower to solve
            size = max(5, size - 2)
        area = np.zeros(m.N, bool)
        for q in range(n_win):
            s = rng.choice(m.N, p=weight) if q == 0 or rng.random() < 0.5 else rng.choice(free)
            r0 = int(np.clip(rr[s] - rng.integers(size), 0, max(0, m.R - size)))
            c0 = int(np.clip(cc[s] - rng.integers(size), 0, max(0, m.C - size)))
            area |= (rr >= r0) & (rr < r0 + size) & (cc >= c0) & (cc < c0 + size)
        tries += 1
        target = None
        if short.sum() > 0.5 and rng.random() < 0.85:      # work on a join that is too weak
            target = int(rng.choice(np.where(short > 0.5)[0]))
            if target < len(links.stretches):
                pairs = links.stretches[target]
            else:
                cut = links.cuts[target - len(links.stretches)][0]
                pairs = [q for (a, b), p in links.joins.items() if (a in cut) != (b in cut) for q in p]
            s = pairs[rng.integers(len(pairs))][0]
            size = int(rng.integers(5, 9)) + min(9, fails[target])        # small first, then wider
            r0 = int(np.clip(rr[s] - size // 2 + rng.integers(-2, 3), 0, max(0, m.R - size)))
            c0 = int(np.clip(cc[s] - size // 2 + rng.integers(-2, 3), 0, max(0, m.C - size)))
            area = (rr >= r0) & (rr < r0 + size) & (cc >= c0) & (cc < c0 + size)
        won = _refill(m, st, pool, area & m.free, min(3.0 if target is None else 1.0 + 0.5 * fails[target], 4.0,
                                                      max(0.1, seconds - now)), net,
                      rc if target is None else None)
        wins += won
        if target is not None and not won:
            fails[target] += 1
    if net and not (net.short(st.ids).sum() < 0.5 and
                    not links.tighten(list(pb.locked) + m.plates(st.ids))) and safe is not None:
        st = safe                            # later changes broke a rule: go back
    log(f"finished: cost {st.cost:.1f}, bound {bound}, tries {tries}, improved {wins}, {time.time() - t0:.1f}s")
    plates = list(pb.locked) + m.plates(st.ids)
    locked_cost = _total(pb, m, pb.locked) - float(m.bare[m.free].sum())
    say(1.0, tr("Done", "完成"), plates)
    return Solution(plates, st.cost + locked_cost,
                    None if bound is None else bound + locked_cost,
                    time.time() - t0, (m.R, m.C), ended)


def _crosses(m, ix):
    """For every placement: does it lie on more than one baseplate?"""
    g = ix.reshape(-1, 1).astype(float)
    out = []
    for _, h, w, r, c in m.orient:
        one, two = (m.box(v, h, w, r, c)[:, 0] for v in (g, g * g))
        out.append(np.repeat(np.abs(two * (h * w) - one * one) > 0.5, m.K))
    return np.concatenate(out)


def _stacked(m, links):
    """For every placement: does it cover one baseplate exactly, with nothing left over? Then the two
    would hold on to each other and to nothing else."""
    out = []
    for (_, h, w, r, c), cross in zip(m.orient, np.split(_crosses(m, links.ix), m.offset[1:-1])):
        exact = links.area[links.ix[r * m.C + c]] == h * w
        out.append(np.repeat(exact, m.K) & ~cross)
    return np.concatenate(out)


def prove_impossible(pb, links, limit=5.0):
    """True if no arrangement of these plates can obey the connection rules.

    Colors don't matter here, so each size is one kind of plate. Solves an integer program with
    rules that any answer must obey, and looks at the proven least number of plates missing.
    """
    m = _Model(pb)
    if not m.orient:
        return True
    every = np.where(_crosses(m, links.ix))[0]
    o, p, c = m.decode(every)
    ids = every[c == 0]
    if len(ids) == 0:
        return True
    A, _ = m.columns(ids)
    o, _, _ = m.decode(ids)
    k = np.array([m.orient[i][0] for i in o])
    kinds = sp.csc_matrix((np.ones(len(ids)), (k, np.arange(len(ids)))), shape=(len(m.sizes), len(ids)))
    M = links.matrix(A[:m.N])
    need = links.needs
    if pb.locked:
        need = need - np.asarray(links.of_plates(pb.locked).sum(1)).ravel()
    else:                                    # joining B baseplates takes B - 1 links in all
        own = sp.csr_matrix((np.ones(m.N), (links.ix, np.arange(m.N))), shape=(links.B, m.N))
        touch = np.asarray(((own @ A[:m.N]) > 0.5).sum(0)).ravel() - 1.0
        M = sp.vstack([M, sp.csc_matrix(touch[None])]).tocsc()
        need = np.append(need, links.B - 1.0)
    R = M.shape[0]
    B = sp.vstack([sp.hstack([A[:m.N], sp.csc_matrix((m.N, R))]),
                   sp.hstack([kinds, sp.csc_matrix((len(m.sizes), R))]),
                   sp.hstack([-M, -sp.identity(R)])]).tocsc()
    h = _highs(B, np.concatenate([np.zeros(len(ids)), np.ones(R)]),
               np.concatenate([m.free.astype(float), m.stock.sum(1), -need]), integer=True, limit=limit,
               top=np.concatenate([np.ones(len(ids)), np.maximum(0, np.ceil(need))]))
    info = h.getInfo()
    return bool(np.isfinite(info.mip_dual_bound) and info.mip_dual_bound > 0.01
                and h.getModelStatus() != highspy.HighsModelStatus.kInfeasible)


def _total(pb, m, plates):
    """Color error of a layout, from scratch."""
    val = m.bare.copy()
    for pl in plates:
        for r, c in pl.studs:
            val[r * m.C + c] = m.err[r * m.C + c, pl.color]
    return val[m.picture].sum()


def total_cost(pb, plates):
    return float(_total(pb, _Model(pb), plates))
