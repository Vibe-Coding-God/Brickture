"""Choose which plate goes where.

The model
---------
For every plate size, color, rotation and position there is a yes/no variable x.

    minimize   total color error of the picture
    such that  every stud is covered by at most one plate
               every (size, color) is used at most as often as you own it

A stud that stays bare shows the baseplate and pays the baseplate's own color
error plus `bare_penalty`, so a solution always exists, even with few bricks.

How it is solved
----------------
1. Solve the linear relaxation (x may be fractional) by column generation: start
   with a small set of placements and keep adding those that could still help.
   Its value is a proven lower bound: no arrangement can do better.
2. Keep the placements the relaxation is sure about; solve the rest exactly.
3. Until time runs out, lift the plates out of a small area (or two) and refill
   it optimally, with the leftover pile available too.
"""
from dataclasses import dataclass, field
import time

import highspy
import numpy as np
import scipy.sparse as sp

INF = highspy.kHighsInf


@dataclass(frozen=True)
class Plate:
    """One placed plate. row/col = top-left stud; h x w = studs covered."""
    row: int
    col: int
    h: int
    w: int
    size: tuple      # (short, long)
    color: int       # index into Problem.colors

    @property
    def studs(self):
        return [(self.row + a, self.col + b) for a in range(self.h) for b in range(self.w)]


@dataclass
class Problem:
    target_lab: np.ndarray        # (R, C, 3)
    colors: list                  # color names
    color_lab: np.ndarray         # (n_colors, 3)
    inventory: dict               # {(size, color index): count}
    base_lab: np.ndarray          # baseplate color
    bare_penalty: float = 30.0
    loud: float = 0.0             # extra cost for bricks more vivid than the photo at that spot
    section: int | None = 16      # no plate may cross a section edge; None = allowed
    locked: list = field(default_factory=list)   # plates that must stay where they are


@dataclass
class Solution:
    plates: list
    cost: float
    bound: float | None           # proven lower bound, None if not available
    seconds: float
    shape: tuple

    @property
    def gap(self):
        """How far from the best possible, at most (0.01 = 1%)."""
        if self.bound is None:
            return None
        return max(0.0, (self.cost - self.bound) / max(self.cost, 1e-9))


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
        self.bare = ((t - pb.base_lab) ** 2).sum(1) / 100.0 + pb.bare_penalty
        self.K = len(pb.colors)
        self.sizes = sorted({s for (s, c), n in pb.inventory.items() if n > 0})
        self.stock = np.zeros((len(self.sizes), self.K))
        for (s, c), n in pb.inventory.items():
            if n > 0:
                self.stock[self.sizes.index(s), c] = n
        # locked plates use up stock and studs; plates locked but no longer owned are fine
        self.free = np.ones(self.N, bool)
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
                if pb.section:
                    s = pb.section
                    ok = (r // s == (r + h - 1) // s) & (c // s == (c + w - 1) // s)
                    r, c = r[ok], c[ok]
                ok = self.box(self.free.astype(float)[:, None], h, w, r, c)[:, 0] > h * w - 0.5
                r, c = r[ok], c[ok]
                if len(r):
                    self.orient.append((k, h, w, r, c))
        gain = self.err - self.bare[:, None]
        self.cost = [self.box(gain, h, w, r, c) for _, h, w, r, c in self.orient]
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


def _highs(A, obj, ub, integer=False, interior=False, vertex=True, limit=10.0):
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
    return float(value), rc


def _relax(m, limit, log):
    """Linear relaxation by column generation.

    Returns (placement ids, fractional values, reduced costs of all placements, bound).
    """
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
    bound, rc = -np.inf, None
    for rnd in range(5):
        A, obj = m.columns(ids)
        h = _highs(A, obj, m.rhs(), interior=True, vertex=False, limit=max(5, limit - (time.time() - t0)))
        dual = np.minimum(np.array(h.getSolution().row_dual), 0)
        if len(dual) != m.N + m.stock.size:
            break
        value, r = _lower_bound(m, dual[:m.N], dual[m.N:].reshape(m.stock.shape))
        flat = np.concatenate([q.ravel() for q in r])
        if rc is None or value > bound:
            bound, rc = max(bound, value), flat
        new = np.where((flat < -1e-3) & ~have)[0]
        log(f"relaxation round {rnd + 1}: {len(ids)} placements, bound {value:.1f}, "
            f"{len(new)} more could help, {time.time() - t0:.1f}s")
        if len(new) < max(20, 0.005 * len(ids)) or time.time() - t0 > limit * 0.5:
            break
        new = new[np.argsort(flat[new])[:30000]]
        have[new] = True
        ids = np.concatenate([ids, new])
    if rc is None:
        _, r = _lower_bound(m, np.zeros(m.N), np.zeros(m.stock.shape))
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
    return ids, x, rc, bound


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


def _refill(m, st, pool, area, limit):
    """Lift every plate that lies fully inside `area` and refill it optimally. True if better."""
    in_area = np.asarray(st.A[:m.N].T @ area.astype(float)).ravel()
    size = np.asarray(st.A[:m.N].sum(0)).ravel()
    inside = in_area > size - 0.5
    left = st.left + np.asarray(st.A[:, np.where(inside)[0]].sum(1)).ravel()
    room = (left[:m.N] > 0.5) & area
    hit = np.asarray(pool.by_stud[np.where(room)[0]].sum(0)).ravel()
    cand = np.where((hit > pool.studs - 0.5) & (left[pool.stock_row] > 0.5))[0]
    if len(cand) == 0 or len(cand) > 80000:
        return False
    A, obj = pool.A[:, cand], pool.obj[cand]
    rows = np.unique(A.indices)
    h = _highs(A[rows].tocsc(), obj, left[rows], integer=True, limit=limit)
    x = np.array(h.getSolution().col_value)
    if len(x) != len(cand):
        return False
    pick = np.where(x > 0.5)[0]
    if obj[pick].sum() >= st.obj[inside].sum() - 1e-6:
        return False
    if (np.asarray(A[:, pick].sum(1)).ravel() > left + 1e-6).any():
        return False
    st.__init__(m, np.concatenate([st.ids[~inside], pool.ids[cand[pick]]]))
    return True


def solve(pb: Problem, seconds=60.0, seed=0, progress=None, start=None, log=lambda s: None):
    """Solve `pb`. progress(fraction, message, plates) is called along the way.

    `start` is an optional list of plates to begin from (used when re-solving).
    """
    t0 = time.time()
    say = progress or (lambda f, msg, plates: None)
    m = _Model(pb)
    if not m.orient:
        cost = float(_total(pb, m, pb.locked))
        return Solution(list(pb.locked), cost, None, time.time() - t0, (m.R, m.C))
    say(0.02, "Working out the best use of your bricks", None)
    ids, x, rc, bound = _relax(m, max(seconds * 0.6, 10), log)
    cost_all = np.concatenate([c.ravel() for c in m.cost])
    area_of = np.concatenate([np.full(c.size, o[1] * o[2]) for o, c in zip(m.orient, m.cost)])

    # 1. take the placements the relaxation is sure about, 2. fill the holes optimally
    by_x = np.argsort(-x, kind="stable")
    taken = _pick_greedy(m, ids[by_x[x[by_x] > 0.5]])
    st = _State(m, taken)
    near = np.argsort(rc, kind="stable")[:min(len(rc), 40 * m.N, 150000)]
    near = near[(rc[near] < 40) & (cost_all[near] < 0)]
    pool = _Pool(m, np.union1d(near, st.ids))
    holes = st.left[:m.N] > 0.5
    if holes.any():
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
    if start:
        other = _State(m, _pick_greedy(m, m.ids_of(start)))
        if other.cost < st.cost:
            st = other
            pool = _Pool(m, np.union1d(pool.ids, st.ids))
    log(f"first full layout: cost {st.cost:.1f}, bound {bound}, {time.time() - t0:.1f}s")

    # 4. improve: refill areas, aiming at plates that look overpriced and at bare studs
    rng = np.random.default_rng(seed)
    rr, cc = np.divmod(np.arange(m.N), m.C)
    free = np.where(m.free)[0]
    tries = wins = 0
    last = -9.0
    while time.time() - t0 < seconds:
        if bound is not None and st.cost - bound <= 1e-4 * max(1.0, st.cost):
            break
        now = time.time() - t0
        if now - last > 1.0:
            last = now
            say(min(0.99, now / seconds), "Improving the picture", list(pb.locked) + m.plates(st.ids))
        loss = np.asarray(st.A[:m.N] @ np.clip(rc[st.ids], 0, 1e3)).ravel()
        loss += (st.left[:m.N] > 0.5) * 20
        weight = np.where(m.free, loss + 0.3 * loss[m.free].mean() + 1e-3, 0)
        weight /= weight.sum()
        n_win = 1 if rng.random() < 0.4 else 2
        size = int(rng.integers(7, 13)) if n_win == 1 else int(rng.integers(5, 9))
        area = np.zeros(m.N, bool)
        for q in range(n_win):
            s = rng.choice(m.N, p=weight) if q == 0 or rng.random() < 0.5 else rng.choice(free)
            r0 = int(np.clip(rr[s] - rng.integers(size), 0, max(0, m.R - size)))
            c0 = int(np.clip(cc[s] - rng.integers(size), 0, max(0, m.C - size)))
            area |= (rr >= r0) & (rr < r0 + size) & (cc >= c0) & (cc < c0 + size)
        tries += 1
        wins += _refill(m, st, pool, area & m.free, min(3.0, max(0.1, seconds - now)))
    log(f"finished: cost {st.cost:.1f}, bound {bound}, tries {tries}, improved {wins}, {time.time() - t0:.1f}s")
    plates = list(pb.locked) + m.plates(st.ids)
    locked_cost = _total(pb, m, pb.locked) - float(m.bare[m.free].sum())
    say(1.0, "Done", plates)
    return Solution(plates, st.cost + locked_cost,
                    None if bound is None else bound + locked_cost,
                    time.time() - t0, (m.R, m.C))


def _total(pb, m, plates):
    """Color error of a layout, from scratch."""
    val = m.bare.copy()
    for pl in plates:
        for r, c in pl.studs:
            val[r * m.C + c] = m.err[r * m.C + c, pl.color]
    return val.sum()


def total_cost(pb, plates):
    return float(_total(pb, _Model(pb), plates))
