"""Baseplates: which rectangles they can make, and which baseplate should lie where.

A baseplate only matters to the picture where studs stay bare, because its color shows there.
So the best layout depends on the plates and the best plates depend on the layout. Written as
one model, next to the plate variables x of solver.py:

    y = 1 if this baseplate (size, color, rotation) lies at this position
    every stud of the board is covered by exactly one baseplate
    each kind of baseplate is used at most as often as you own it
    a bare stud pays the color error of the baseplate it lies on

`best_layout` solves it by going back and forth. For a fixed layout the plate relaxation gives
each stud a price: what covering it is worth. With those prices, the layout that could help most
is a small exact cover problem. If even that cannot beat the best layout so far, we are done.
"""
from collections import namedtuple
import math
import time

import highspy
import numpy as np
import scipy.sparse as sp

from .catalog import MAX_SIDE

Stock = namedtuple("Stock", "h w color count")        # baseplates you own
Base = namedtuple("Base", "row col h w color")        # one baseplate, placed


def _sums(stock, limit):
    """Every length up to `limit` that sides of these baseplates can add up to."""
    reach = {0}
    for s in stock:
        for _ in range(min(s.count, limit)):
            more = {a + b for a in reach for b in (s.h, s.w) if a + b <= limit} - reach
            if not more:
                break
            reach |= more
    return sorted(reach)


def _areas(stock, limit):
    """Every area up to `limit` that some of these baseplates add up to, as a bit set."""
    bits, top = 1, (1 << (limit + 1)) - 1
    for s in stock:
        for _ in range(min(s.count, limit // (s.h * s.w))):
            new = (bits | bits << (s.h * s.w)) & top
            if new == bits:
                break
            bits = new
    return bits


class _Cover:
    """All the ways baseplates could lie on an R x C board, as an exact cover problem."""

    def __init__(self, stock, R, C):
        self.stock = stock
        rs, cs = (sorted(set(_sums(stock, n)) | {n}) for n in (R, C))
        ra, ca = ({v: i for i, v in enumerate(p)} for p in (rs, cs))
        self.var, self.start, self.index = [], [0], []
        wide = len(cs) - 1
        self.cells = (len(rs) - 1) * wide
        for k, s in enumerate(stock):
            if s.count < 1:
                continue
            for h, w in dict.fromkeys([(s.h, s.w), (s.w, s.h)]):
                for r in rs:
                    if r + h not in ra:
                        continue
                    for c in cs:
                        if c + w not in ca:
                            continue
                        self.var.append(Base(r, c, h, w, s.color))
                        self.index += [a * wide + b for a in range(ra[r], ra[r + h])
                                       for b in range(ca[c], ca[c + w])] + [self.cells + k]
                        self.start.append(len(self.index))

    def solve(self, obj, wants=(), slack=0.0, limit=4.0):
        """Cheapest exact cover. `wants`: lists of positions of which at least one should be used,
        each missed at a cost of `slack`. Returns a sorted list of Base, or None."""
        if not self.var:
            return None
        n, k = len(self.var), len(wants)
        A = sp.csc_matrix((np.ones(len(self.index)), np.array(self.index), np.array(self.start)),
                          shape=(self.cells + len(self.stock), n))
        if k:
            W = sp.csr_matrix((np.ones(sum(map(len, wants))), np.concatenate([np.asarray(w, int) for w in wants]),
                               np.cumsum([0] + [len(w) for w in wants])), shape=(k, n))
            A = sp.vstack([sp.hstack([A, sp.csc_matrix((A.shape[0], k))]),
                           sp.hstack([W, sp.identity(k)])]).tocsc()
        lp = highspy.HighsLp()
        lp.num_row_, lp.num_col_ = A.shape
        lp.col_cost_ = np.concatenate([obj, np.full(k, slack)])
        lp.col_lower_, lp.col_upper_ = np.zeros(n + k), np.ones(n + k)
        lp.row_lower_ = np.array([1.0] * self.cells + [0.0] * len(self.stock) + [1.0] * k)
        lp.row_upper_ = np.array([1.0] * self.cells + [float(s.count) for s in self.stock] + [highspy.kHighsInf] * k)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
        lp.integrality_ = [highspy.HighsVarType.kInteger] * (n + k)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("time_limit", float(limit))
        h.setOptionValue("mip_rel_gap", 1e-7)
        h.passModel(lp)
        h.run()
        x = np.array(h.getSolution().col_value)
        if len(x) != n + k or h.getInfo().primal_solution_status != 2:
            return None
        return sorted(v for v, t in zip(self.var, x[:n]) if t > 0.5)


def tile(stock, R, C, cost=None, limit=4.0):
    """Cover an R x C board exactly. Returns a list of Base, or None if it can't be done.

    cost: optional {color: (R, C) array}, what each stud costs on a baseplate of that color.
    Among equal costs, fewer baseplates win.
    """
    cum = {}
    for k, a in (cost or {}).items():
        g = np.zeros((R + 1, C + 1))
        g[1:, 1:] = a.cumsum(0).cumsum(1)
        cum[k] = g
    scale = max([float(np.abs(g[-1, -1])) for g in cum.values()] + [1.0])
    cover = _Cover(stock, R, C)
    obj = np.full(len(cover.var), 1e-5 * scale)
    for i, b in enumerate(cover.var):
        if b.color in cum:
            g = cum[b.color]
            obj[i] += g[b.row + b.h, b.col + b.w] - g[b.row, b.col + b.w] - g[b.row + b.h, b.col] + g[b.row, b.col]
    out = cover.solve(obj, limit=limit)
    return out if out and sum(b.h * b.w for b in out) == R * C else None


def arrange(stock, R, C, plates, bare=None, keep=(), limit=8.0, noise=None):
    """Lay baseplates under plates that are already placed, so that the two layers lock together.

    Avoids joins that line up in both layers, never puts a baseplate exactly under a plate of the
    same outline (if it can be helped), and links plates that would otherwise be in separate groups.
    bare: {color: (R, C) array}, cost of a bare stud on that color. keep: a layout to stay close to.
    noise: random numbers to add to the preferences, for variety.
    """
    t0 = time.time()
    pid = np.full((R, C), -1)
    for i, p in enumerate(plates):
        pid[p.row:p.row + p.h, p.col:p.col + p.w] = i
    size = [p.h * p.w for p in plates]
    # 1 where the joins of the plates are (or a stud is bare), running down and running across
    down = np.ones((R, C + 1))
    down[:, 1:C] = (pid[:, 1:] != pid[:, :-1]) | (pid[:, 1:] < 0) | (pid[:, :-1] < 0)
    across = np.ones((R + 1, C))
    across[1:R] = (pid[1:] != pid[:-1]) | (pid[1:] < 0) | (pid[:-1] < 0)
    down[:, [0, C]] = 0                        # the edge of the board is nobody's join
    across[[0, R]] = 0
    cover = _Cover(stock, R, C)
    obj, under = np.zeros(len(cover.var)), []
    old = set(keep)
    for i, b in enumerate(cover.var):
        r, c, rr, cc = b.row, b.col, b.row + b.h, b.col + b.w
        on = pid[r:rr, c:cc]
        here = set(np.unique(on).tolist()) - {-1}
        under.append(here)
        obj[i] = down[r:rr, c].sum() + down[r:rr, cc].sum() + across[r, c:cc].sum() + across[rr, c:cc].sum()
        obj[i] += 0.05 - 0.5 * (b in old)
        if len(here) == 1 and (on >= 0).all() and size[next(iter(here))] == b.h * b.w:
            obj[i] += 1000
        if bare and (on < 0).any():
            obj[i] += 0.2 * bare[b.color][r:rr, c:cc][on < 0].sum()
    if noise is not None:
        obj += np.resize(noise, len(obj))
    wants, best = [], None
    for _ in range(6):
        out = cover.solve(obj, wants, 60.0, max(1.0, limit - (time.time() - t0)))
        if out is None:
            break
        best = out
        up = list(range(len(plates)))

        def top(x):
            while up[x] != x:
                up[x] = up[up[x]]
                x = up[x]
            return x
        for b in out:
            first, *rest = list(set(np.unique(pid[b.row:b.row + b.h, b.col:b.col + b.w]).tolist()) - {-1}) or [None]
            for x in rest:
                up[top(x)] = top(first)
        groups = {}
        for x in range(len(plates)):
            groups.setdefault(top(x), set()).add(x)
        if len(groups) < 2 or time.time() - t0 > limit:
            break
        new = []
        for g in groups.values():
            hit = [i for i, u in enumerate(under) if u & g and u - g]
            if hit and hit not in wants:
                new.append(hit)
        if not new:
            break
        wants += new
    return best


def shown_fraction(R, C, aspect):
    """How much of a photo (aspect = width / height) survives cropping to an R x C board."""
    a = C / R
    return min(a / aspect, aspect / a)


def score(R, C, aspect, studs):
    """How good a board is: shows most of the photo, in detail, with enough bricks to cover it."""
    enough = min(1.0, studs / (1.1 * R * C)) if studs else 1.0
    return shown_fraction(R, C, aspect) ** 1.5 * math.sqrt(R * C) * enough ** 2


def _rectangles(stock, limit):
    """Every size of board these baseplates might make, and a function that gives the layout of one
    (None if it turns out to be impossible)."""
    t0 = time.time()
    easy = {}                                  # plain grids of one kind need no search
    for s in sorted(stock, key=lambda s: s.h * s.w):
        for h, w in dict.fromkeys([(s.h, s.w), (s.w, s.h)]):
            for a in range(1, min(s.count, MAX_SIDE // h) + 1):
                for b in range(1, min(s.count // a, MAX_SIDE // w) + 1):
                    easy[a * h, b * w] = [Base(i * h, j * w, h, w, s.color)
                                          for i in range(a) for j in range(b)]
    sides = [n for n in _sums(stock, MAX_SIDE) if n > 0]
    areas = _areas(stock, MAX_SIDE * MAX_SIDE)
    todo = [(R, C) for R in sides for C in sides if areas >> (R * C) & 1]

    def lay(R, C):
        layout = easy.get((R, C))
        if layout is None and time.time() - t0 < limit:
            layout = tile(stock, R, C, limit=1.5)
        return layout
    return todo, lay


def options(stock, aspect, studs, want=3, limit=4.0):
    """The best rectangles these baseplates can make, best first: [(R, C, layout), ...]."""
    stock = [s for s in stock if s.count > 0 and min(s.h, s.w) <= MAX_SIDE]
    if not stock:
        return []
    todo, lay = _rectangles(stock, limit)
    todo.sort(key=lambda b: -score(*b, aspect, studs))
    out = []
    for R, C in todo:
        if len(out) == want:
            break
        layout = lay(R, C)
        if layout:
            out.append((R, C, layout))
    return out


def ways(stock, R, C, first, n=6, limit=4.0):
    """Up to n different ways these baseplates can lie on an R x C board: `first`, then others.
    Ways that differ only in color count as the same."""
    def shape(layout):
        return tuple(sorted((b.row, b.col, b.h, b.w) for b in layout))
    t0, out, seen = time.time(), [list(first)], {shape(first)}
    stock = [s for s in stock if s.count > 0]
    sides = {(s.h, s.w) for s in stock}
    if len(sides) == 1 and all(h == w for h, w in sides):
        return out
    cover, rng = _Cover(stock, R, C), np.random.default_rng(0)
    for _ in range(3 * n):
        if len(out) >= n or time.time() - t0 > limit:
            break
        other = cover.solve(0.3 + rng.random(len(cover.var)), limit=1.0)
        if other and shape(other) not in seen:
            seen.add(shape(other))
            out.append(other)
    return out


SPARE = 1.15          # plates to have, as a multiple of the picture, so that colors have some choice
STRETCH = 0.03        # a photo may be squeezed this much to fill a board; too little to notice

Advice = namedtuple("Advice", "R C layout rows cols")      # a board, and a picture on it


def whole_photo(R, C, aspect, studs):
    """The largest picture of a whole photo (aspect = width / height) on an R x C board, from plates
    that cover `studs` studs (0 = not known yet). Returns (rows, columns)."""
    if abs(C / R / aspect - 1) <= STRETCH:
        rows, cols = float(R), float(C)
    else:
        rows, cols = min(R, C / aspect), min(C, R * aspect)
    if studs and rows * cols * SPARE > studs:
        rows, cols = (studs / SPARE / aspect) ** 0.5, (studs / SPARE * aspect) ** 0.5
        return max(1, min(R, int(rows))), max(1, min(C, int(cols)))
    return max(1, min(R, round(rows))), max(1, min(C, round(cols)))


def recommend(stock, aspect, studs, limit=4.0):
    """One size that shows the whole photo, as large as the plates and baseplates allow.

    Without baseplates, any size can be had. With them, the board may be bigger than the picture;
    a smaller board with less bare border wins unless the bigger one is clearly better.
    Returns an Advice, or None if the baseplates make no rectangle.
    """
    if not stock:
        rows, cols = whole_photo(MAX_SIDE, MAX_SIDE, aspect, studs)
        return Advice(rows, cols, None, rows, cols)
    stock = [s for s in stock if s.count > 0 and min(s.h, s.w) <= MAX_SIDE]
    todo, lay = _rectangles(stock, limit)
    ranked = []
    for R, C in todo:
        rows, cols = whole_photo(R, C, aspect, studs)
        ranked.append((rows * cols - 0.15 * (R * C - rows * cols), -R * C, R, C, rows, cols))
    spare = None
    for _, _, R, C, rows, cols in sorted(ranked, reverse=True):
        layout = lay(R, C)
        if not layout:
            continue
        top, left = (R - rows) // 2, (C - cols) // 2
        used = all(b.row < top + rows and b.row + b.h > top and b.col < left + cols and b.col + b.w > left
                   for b in layout)
        advice = Advice(R, C, layout, rows, cols)
        if used:                             # every baseplate carries part of the picture
            return advice
        spare = spare or advice
    return spare


def color_map(layout, R, C):
    """Baseplate color name under each stud."""
    out = np.empty((R, C), object)
    for b in layout:
        out[b.row:b.row + b.h, b.col:b.col + b.w] = b.color
    return out


def index_map(layout, R, C):
    """Which baseplate (position in the list) lies under each stud."""
    out = np.zeros((R, C), int)
    for i, b in enumerate(layout):
        out[b.row:b.row + b.h, b.col:b.col + b.w] = i
    return out


def best_layout(stock, R, C, bare, picture, relax, limit, log=lambda s: None):
    """Choose where each baseplate goes.

    bare     {color: (R, C) array}, what a bare stud costs on that color
    picture  (R, C) bools, studs that belong to the picture
    relax    relax(layout or None) -> (Relaxation, coverage); None means: pretend every stud lies
             on the most flattering color. coverage is (R, C), the fraction covered by plates.
    Returns (layout, its Relaxation or None).
    """
    t0 = time.time()
    colors = {s.color for s in stock if s.count > 0}
    if len(colors) <= 1:
        return tile(stock, R, C, limit=10), None
    kinder = np.min([bare[k] for k in colors], axis=0)
    ideal, covered = relax(None)
    if ideal is None:                                  # no plate fits at all: only baseplates show
        return tile(stock, R, C, {k: (bare[k] - kinder) * picture for k in colors}, 10), None
    likely_bare = np.clip(1 - covered, 0, 1) * picture
    layout = tile(stock, R, C, {k: (bare[k] - kinder) * (likely_bare + 1e-4 * picture)
                                for k in colors}, 10)
    best, seen = None, set()
    while layout and tuple(layout) not in seen:
        seen.add(tuple(layout))
        lp, _ = relax(layout)
        log(f"baseplate layout {len(seen)}: cost at least {lp.bound:.1f} (ideal {ideal.bound:.1f})")
        if best is None or lp.bound < best[1].bound:
            best = (layout, lp)
        near = 1e-3 * abs(best[1].bound)
        if best[1].bound - ideal.bound <= near or time.time() - t0 > limit:
            break
        price = lp.price.reshape(R, C)
        gain = {k: np.minimum(0, bare[k] - price) * picture for k in colors}
        other = tile(stock, R, C, gain, 10)
        if other is None:
            break
        hope = sum(gain[b.color][b.row:b.row + b.h, b.col:b.col + b.w].sum() for b in other)
        if lp.bound + hope >= best[1].bound - near:    # nothing else can be better
            break
        layout = other
    return best if best else (tile(stock, R, C, limit=10), None)
