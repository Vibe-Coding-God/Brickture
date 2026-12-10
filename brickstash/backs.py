"""Back plates: LEGO plates clipped behind the baseplates to hold them together.

They only need to cross the joins; gaps elsewhere are fine. So whether a set of back plates can do it
depends on where the joins are and not on the picture, and can be settled before the picture is made:

    x = 1 if a plate of this size and rotation goes behind this spot
    every stud holds at most one back plate, and no size is used more often than you own it
    the rules of links.py hold: level "firm" at least, "strong" if there are plates enough
    as few plates as possible

Space for a border is kept by letting back plates stick out past the baseplates. Every stud of that
space must be filled, by plates with at least GRIP rows and columns of studs under the baseplates.

If it can't be done on one layout of the baseplates, others are tried. The layout that works is then
kept for the mosaic, so that the joins cannot move any more.
"""
from dataclasses import dataclass, field
import time

import highspy
import numpy as np
import scipy.sparse as sp

from .boards import Base, index_map
from .links import Links

# One plate may serve two neighboring stretches of a join. Behind the baseplates nothing else helps, so
# the stretches are half as long as for the picture's plates: "firm" really is a plate every 8 studs.
RULES = {"firm": (4, 2), "strong": (2, 4)}
GRIP = 2                        # studs a plate in the border space must reach under the baseplates
MOST_SPACE = 6                  # studs
BUY = ((2, 4), (4, 4))          # sizes to suggest when plates are missing
_MANY = 16000                   # more possible spots than this are thinned out


@dataclass
class Fit:
    status: str                 # possible, short (a list of plates would fix it), not found, impossible
    layout: list = None         # boards.Base: the baseplates, as they must lie
    plates: list = field(default_factory=list)      # boards.Base: the back plates, by board row and column
    buy: dict = field(default_factory=dict)         # {size: how many more are needed}
    asked: int = 0              # border space asked for, in studs
    space: int = 0              # border space it keeps
    level: str = "firm"         # or strong


class Flat:
    """The part of a back plate that lies under the board, as links.py wants it."""

    def __init__(self, b, R, C):
        self.studs = [(r, c) for r in range(max(0, b.row), min(R, b.row + b.h))
                      for c in range(max(0, b.col), min(C, b.col + b.w))]


def report(layout, R, C, plates, rule=RULES["firm"]):
    """links.Report on how well these back plates hold the board."""
    on = [f for f in (Flat(b, R, C) for b in plates) if f.studs]
    return Links(layout, R, C, *rule).report(on)


class _Spots:
    """Every useful place for a back plate, as columns of sparse matrices."""

    def __init__(self, layout, R, C, sizes, w):
        self.R, self.C, self.w, self.sizes = R, C, w, sizes
        self.tall, self.wide = R + 2 * w, C + 2 * w
        ix = index_map(layout, R, C).astype(float)
        cum = [np.pad(v.cumsum(0).cumsum(1), ((1, 0), (1, 0))) for v in (ix, ix * ix)]
        found = []                                          # arrays of (size, h, w, row, col)
        for k, (a, b) in enumerate(sizes):
            for h, n in dict.fromkeys([(a, b), (b, a)]):
                if h <= R and n <= C:                       # wholly behind the board, across a join
                    one, two = (g[h:, n:] - g[:-h, n:] - g[h:, :-n] + g[:-h, :-n] for g in cum)
                    r, c = np.where(np.abs(two * (h * n) - one * one) > 0.5)
                    found.append(np.column_stack([np.full(len(r), k), np.full(len(r), h), np.full(len(r), n), r, c]))
                if w:
                    found.append(self._edge(k, h, n))
        at = np.concatenate([np.empty((0, 5)), *found]).astype(int)
        self.thin = len(at) > _MANY
        if self.thin:
            out = (at[:, 3] < 0) | (at[:, 4] < 0) | (at[:, 3] + at[:, 1] > R) | (at[:, 4] + at[:, 2] > C)
            at = at[out | ((at[:, 3] % 2 == 0) & (at[:, 4] % 2 == 0))]
        self.A = self._matrix(at)
        # how many studs each plate has behind each baseplate
        flat = np.full((self.tall, self.wide), -1)
        flat[w:w + R, w:w + C] = ix.astype(int)
        flat = flat.ravel()
        on = np.where(flat >= 0)[0]
        own = sp.csr_matrix((np.ones(len(on)), (flat[on], on)), shape=(len(layout), len(flat)))
        T = (own @ self.A).tocsc()
        touched = np.diff(T.indptr)
        least = np.array([T.data[lo:hi].min() if hi > lo else 0 for lo, hi in zip(T.indptr, T.indptr[1:])])
        area = at[:, 1] * at[:, 2]
        even = touched * least / area                       # 1 if shared equally among the baseplates
        sticks = np.asarray(self.A[np.where(flat < 0)[0]].sum(0)).ravel() > 0 if w else np.zeros(len(at), bool)
        keep = sticks | (touched > 2) | (even > 0.45) | ((least >= 2) & (area <= 8))
        self.at, self.A = at[keep], self.A[:, keep]
        self.cost = 1 + 0.2 * np.where(sticks[keep], 0, 1 - even[keep])
        self.inside = np.where(flat >= 0)[0]
        self.outside = np.where(flat < 0)[0]

    def _edge(self, k, h, n):
        """Places that stick out by exactly the border space. (Any less, and no plate could reach the
        studs beyond it.)"""
        R, C, w = self.R, self.C, self.w

        def starts(size, board):
            """(first row or column, sticks out?) of plates that grip the board."""
            out = {}
            for s in [-w, board + w - size, *range(0, board - size + 1)]:
                low, high = max(0, -s), max(0, s + size - board)
                if low in (0, w) and high in (0, w) and size - low - high >= GRIP:
                    out[s] = bool(low or high)
            return out
        rows, cols = starts(h, R), starts(n, C)
        spots = [(k, h, n, r, c) for r, x in rows.items() for c, y in cols.items() if x or y]
        return np.array(spots, int).reshape(-1, 5)

    def _matrix(self, at):
        rows, start = [], [0]
        for _, h, n, r, c in at:
            a = ((r + self.w + np.arange(h))[:, None] * self.wide + c + self.w + np.arange(n)).ravel()
            rows.append(a)
            start.append(start[-1] + len(a))
        idx = np.concatenate(rows) if rows else np.empty(0, int)
        return sp.csc_matrix((np.ones(len(idx)), idx, start), shape=(self.tall * self.wide, len(at)))


def _place(layout, R, C, own, w=0, buy=(), limit=5.0, rule=RULES["firm"]):
    """Back plates that hold the board and keep `w` studs of space around it.

    Returns (plates, extra, proven): plates is a list of Base, or None; extra counts the bought ones;
    proven is True if there is certainly no better answer (or none at all).
    """
    t0 = time.time()
    sizes = sorted({s for s, n in own.items() if n > 0} | set(buy))
    if not sizes:
        return None, {}, True
    spots = _Spots(layout, R, C, sizes, w)
    n, K = spots.A.shape[1], len(sizes)
    if not n:
        return None, {}, True
    cells = np.unique(spots.A.indices)
    if w and len(np.setdiff1d(spots.outside, cells)):
        return None, {}, True                               # some of the space cannot be reached
    links = Links(layout, R, C, *rule, sizes=sizes)
    behind = spots.A[spots.inside].tocsc()
    must = np.isin(cells, spots.outside)
    have = np.array([own.get(s, 0) for s in sizes], float)
    stock = sp.csr_matrix((np.ones(n), (spots.at[:, 0], np.arange(n))), shape=(K, n))
    proven = not spots.thin
    while True:
        M = links.matrix(behind).tocsr()
        need = links.needs
        q = len(need)
        slack = q if buy else 0                             # only to notice that nothing would help
        A = sp.vstack([sp.hstack([spots.A[cells], sp.csr_matrix((len(cells), K + slack))]),
                       sp.hstack([stock, -sp.identity(K), sp.csr_matrix((K, slack))]),
                       sp.hstack([M, sp.csr_matrix((q, K))] + ([sp.identity(q)] if slack else []))]).tocsc()
        bought = np.array([50.0 + 3 * a * b if (a, b) in buy else 0.0 for a, b in sizes])
        lp = highspy.HighsLp()
        lp.num_row_, lp.num_col_ = A.shape
        lp.col_cost_ = np.concatenate([spots.cost, bought, np.full(slack, 1e5)])
        lp.col_lower_ = np.zeros(A.shape[1])
        lp.col_upper_ = np.concatenate([np.ones(n), [999.0 if s in buy else 0.0 for s in sizes], np.full(slack, 99.0)])
        inf = highspy.kHighsInf
        lp.row_lower_ = np.concatenate([np.where(must, 1.0, -inf), np.full(K, -inf), need])
        lp.row_upper_ = np.concatenate([np.ones(len(cells)), have, np.full(q, inf)])
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
        lp.integrality_ = [highspy.HighsVarType.kInteger] * A.shape[1]
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("time_limit", max(0.5, limit - (time.time() - t0)))
        h.setOptionValue("mip_rel_gap", 0.005 if buy else 0.15)
        h.passModel(lp)
        h.run()
        status, x = h.getModelStatus(), np.array(h.getSolution().col_value)
        if status == highspy.HighsModelStatus.kInfeasible:
            return None, {}, proven
        if len(x) != A.shape[1] or h.getInfo().primal_solution_status != 2:
            return None, {}, False
        proven = proven and status == highspy.HighsModelStatus.kOptimal
        if slack and x[n + K:].sum() > 0.5:
            return None, {}, proven
        plates = [Base(int(r), int(c), int(a), int(b), None) for _, a, b, r, c in spots.at[x[:n] > 0.5]]
        extra = {s: int(round(v)) for s, v in zip(sizes, x[n:n + K]) if v > 0.5}
        if report(layout, R, C, plates, rule).ok:
            return plates, extra, proven
        flats = [f for f in (Flat(b, R, C) for b in plates) if f.studs]
        if not links.tighten(flats) or time.time() - t0 > limit:
            return None, {}, False


def _useful(size):
    """Big enough to grip two studs on both sides of a join."""
    return size[0] >= 2 or size[1] >= 4


def _join(layout, R, C, own, limit, rule=RULES["firm"]):
    """Back plates for the joins alone. Returns (plates or None, proven)."""
    # plates that could hide a whole baseplate make for a harder search: first without them
    slim = {s: n for s, n in own.items() if not any(
        s[0] >= min(b.h, b.w) and s[1] >= max(b.h, b.w) for b in layout)}
    some = [slim] if slim and len(slim) < len(own) else []
    if not slim and len(own) > 1:                           # or with just one size
        some = [{s: n} for s, n in sorted(own.items(), key=lambda t: -t[1])[:2]]
    for part in some:
        plates, _, _ = _place(layout, R, C, part, limit=limit / 3, rule=rule)
        if plates:
            return plates, True
    plates, _, proven = _place(layout, R, C, own, limit=limit, rule=rule)
    return plates, proven


def corner(space):
    """Shortest side of a plate that can fill a corner of the border space."""
    return space + GRIP


def fit(layouts, R, C, own, space=0, limit=12.0):
    """Can these back plates hold the board together? `layouts`: ways the baseplates could lie, the
    favorite first. own: {size: count}. Returns a Fit."""
    t0 = time.time()
    own = {tuple(sorted(s)): n for s, n in own.items() if n > 0 and _useful(sorted(s))}

    def left():
        return limit - (time.time() - t0)
    sure, found, best = True, None, None
    for i, layout in enumerate(layouts if own else []):
        if i and left() < 0.5 * limit:
            sure = False
            break
        plates, proven = _join(layout, R, C, own, 0.3 * limit)
        if plates:
            found = Fit("possible", layout, plates, asked=space)
            break
        sure = sure and proven
    if not found:                                           # what would help?
        for layout in layouts[:3]:
            plates, extra, _ = _place(layout, R, C, own, buy=BUY, limit=max(1.5, 0.2 * limit))
            if not plates:
                plates, _ = _join(layout, R, C, {**own, BUY[0]: 999}, max(1.5, 0.2 * limit))
                used = sum(tuple(sorted((b.h, b.w))) == BUY[0] for b in plates or [])
                extra = {BUY[0]: n for n in [used - own.get(BUY[0], 0)] if n > 0}
            if plates and not extra:
                found = Fit("possible", layout, plates, asked=space)
                break
            if plates and (best is None or sum(extra.values()) < sum(best.buy.values())):
                best = Fit("short" if sure else "not found", layout, plates, extra, space)
            if best and left() < 2:
                break
    if not found:
        # even a pile of plates did not do it. That is certain only if no plate can grip a baseplate.
        return best or Fit("impossible" if any(b.h * b.w == 1 for b in layouts[0]) else "not found", layouts[0], asked=space)
    plates, _ = _join(found.layout, R, C, own, min(3.0, max(1.5, left() / 3)), RULES["strong"])
    if plates:
        found.plates, found.level = plates, "strong"
    for w in range(min(space, MOST_SPACE), 0, -1):
        big = sum(n for (a, b), n in own.items() if a >= corner(w))
        area = sum(n * a * b for (a, b), n in own.items())
        if big < 4 or area < 2 * (w + GRIP) * (R + C) - 4 * GRIP * GRIP + 4 * w * w:
            continue                                        # not enough for the corners, or in all
        for level in dict.fromkeys([found.level, "firm"]):
            plates, _, _ = _place(found.layout, R, C, own, w, limit=min(5.0, max(2.5, left() / 2)), rule=RULES[level])
            if plates:
                found.plates, found.space, found.level = plates, w, level
                return found
    return found
