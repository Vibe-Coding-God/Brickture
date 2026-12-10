"""Do the baseplates hold together as one piece?

Baseplates do not connect to each other. Only plates that lie across a join hold them together.
What matters is where the joins of the two layers line up, not which pieces are bigger: a small
baseplate under a join between two large plates links them just as well as a plate across a join.
Two rules say how well:

    stitch rule      cut each straight join into stretches of at most `every` studs; some plate must
                     cross each stretch, gripping two studs on both sides (or the whole baseplate, if
                     it has fewer than two)
    one-piece rule   for any group of baseplates, at least `keep` plates link it to the others,
                     so the board survives losing any `keep - 1` plates

A baseplate that lies under a single plate is only filler: if that plate comes off, the filler drops
out but the picture does not split. So fillers don't count when judging strength.

There are far too many groups to list, so only groups that turn out to be badly linked are added,
like subtour elimination in the traveling salesperson problem.
"""
from collections import Counter, namedtuple
import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import maximum_flow

from . import boards
from .lang import tr

# name -> (every, keep); every=None means no stitch rule
LEVELS = {"basic": (None, 1), "firm": (8, 2), "strong": (4, 4)}

Report = namedtuple("Report", "ok pieces strength weak groups")
#   ok        both rules hold
#   pieces    how many separate pieces the board is in
#   strength  fewest plates that must come off before it splits (0 if it already has)
#   weak      [(baseplate, baseplate, [(stud, stud), ...])] joins, or parts of joins, to fix
#   groups    the separate pieces, as sets of baseplate numbers (from 0)


def describe(every, keep):
    """The rule in words."""
    loose = keep - 1
    one = tr("Every baseplate is linked to the rest", "每块底板都与其他底板相连") if not every else \
        tr("Every stud along each join has a plate across", "每条接缝的每个凸点处都有薄板跨过") if every == 1 else \
        tr(f"Each join has a plate across at least every {every} studs", f"每条接缝至少每 {every} 个凸点就有一块薄板跨过")
    two = tr("but one loose plate could split the board", "但只要松脱一块薄板，整板就可能分开") if loose == 0 else \
        tr(f"and the board stays in one piece even if any {loose} plate{'s come' if loose > 1 else ' comes'} loose",
           f"即使任意 {loose} 块薄板松脱，整板仍然连在一起")
    return tr(f"{one}, {two}.", f"{one}，{two}。")


def level_name(every, keep):
    return next((n for n, v in LEVELS.items() if v == (every, keep)), "custom")


def level_word(name):
    """'firm' -> 'Firm', in the reader's language."""
    return tr(name.capitalize(), {"basic": "基本", "firm": "牢固", "strong": "很牢固", "custom": "自定义"}[name])


class Links:
    def __init__(self, layout, R, C, every, keep, mask=None, sizes=None):
        self.layout, self.R, self.C = layout, R, C
        self.every, self.keep = every, max(1, keep)
        self.B = len(layout)
        self.ix = boards.index_map(layout, R, C).ravel()
        self.area = np.array([b.h * b.w for b in layout])
        self.grip = np.minimum(2, self.area)
        # baseplates too big to lie wholly under any plate (all of them, if the sizes aren't given)
        self.surely = {i for i, b in enumerate(layout) if sizes is None or not any(
            min(z) >= min(b.h, b.w) and max(z) >= max(b.h, b.w) and z[0] * z[1] > b.h * b.w for z in sizes)}
        self.joins = {}                     # (a, b) -> [(stud in a, stud in b), ...] along the join
        self.stretches = []                 # [(stud, stud), ...]: some plate must cross each of these
        inside = np.ones(R * C, bool) if mask is None else np.asarray(mask).ravel()
        g = np.arange(R * C).reshape(R, C)
        for left, right in [(g[:, c], g[:, c + 1]) for c in range(C - 1)] + \
                [(g[r], g[r + 1]) for r in range(R - 1)]:
            run, last = [], None            # parts of one straight join, each between two baseplates
            for s, t in zip(left.tolist(), right.tolist()):
                a, b = int(self.ix[s]), int(self.ix[t])
                if a != b:
                    self.joins.setdefault((min(a, b), max(a, b)), []).append((s, t) if a < b else (t, s))
                if a == b or not (inside[s] and inside[t]):
                    self._split(run)
                    run, last = [], None
                    continue
                if (a, b) != last:
                    run.append([])
                    last = (a, b)
                run[-1].append((s, t))
            self._split(run)
        # every baseplate needs `keep` plates to others, unless it is filler. Only certain if some
        # other baseplate is surely not filler.
        # cuts: (group of baseplates, baseplates to ignore, links needed to all the others)
        few = range(self.B if self.B > 2 else self.B - 1)
        self.cuts = [(frozenset([i]), frozenset(), self.keep) for i in few if self.surely - {i}]

    def _split(self, run):
        """Cut one straight join into stretches. Parts shorter than a stretch are taken together."""
        if not self.every or not run:
            return
        ends = {int(self.ix[x]) for part in run for pair in part for x in pair}
        if sum(map(len, run)) < self.every and not ends & self.surely:
            return                          # a short join among small baseplates does no harm
        short = []
        for part in run + [None]:
            if short and (part is None or len(short) + len(part) > self.every):
                self.stretches.append(short)
                short = []
            if part and len(part) >= self.every:
                for k in np.array_split(np.arange(len(part)), math.ceil(len(part) / self.every)):
                    self.stretches.append([part[i] for i in k])
            elif part:
                short = short + part

    @property
    def needs(self):
        return np.array([1.0] * len(self.stretches) + [float(n) for _, _, n in self.cuts])

    # ---- which placements help which rule
    def matrix(self, studs_by_placement):
        """Rows: stretches, then cuts. Columns: placements. 1 where the placement counts."""
        A = studs_by_placement.tocsc()
        n = A.shape[1]
        own = sp.csr_matrix((np.ones(len(self.ix)), (self.ix, np.arange(len(self.ix)))),
                            shape=(self.B, len(self.ix)))
        T = (own @ A).tocsr()               # studs of each placement on each baseplate
        by_stud = A.tocsr()
        total = np.asarray(A.sum(0)).ravel()
        rows, cols, vals = [], [], []

        def on(a):
            v = np.zeros(n)
            lo, hi = T.indptr[a], T.indptr[a + 1]
            v[T.indices[lo:hi]] = T.data[lo:hi]
            return v
        cache = {}
        for i, pairs in enumerate(self.stretches):
            found = []
            for s, t in pairs:
                hit = np.intersect1d(by_stud.indices[by_stud.indptr[s]:by_stud.indptr[s + 1]],
                                     by_stud.indices[by_stud.indptr[t]:by_stud.indptr[t + 1]])
                for q in (int(self.ix[s]), int(self.ix[t])):
                    if q not in cache:
                        if len(cache) > 40:
                            cache.clear()
                        cache[q] = on(q)
                    hit = hit[cache[q][hit] >= self.grip[q]]
                found.append(hit)
            found = np.unique(np.concatenate(found))
            rows.append(np.full(len(found), i))
            cols.append(found)
            vals.append(np.ones(len(found)))
        for i, (cut, skip, need) in enumerate(self.cuts, len(self.stretches)):
            side = np.asarray(T[sorted(cut)].sum(0)).ravel()
            idle = np.asarray(T[sorted(skip)].sum(0)).ravel() if skip else 0.0
            whole = (side > self.area[sorted(cut)].sum() - 0.5) & (total > side + 0.5)
            hit = np.where(((side > 0.5) & (total - side - idle > 0.5)) | whole)[0]
            rows.append(np.full(len(hit), i))
            cols.append(hit)
            vals.append(np.where(whole[hit], float(need), 1.0))    # whole: they all become filler
        rows = np.concatenate(rows) if rows else np.empty(0, int)
        cols = np.concatenate(cols) if cols else np.empty(0, int)
        vals = np.concatenate(vals) if vals else np.empty(0)
        return sp.csc_matrix((vals, (rows, cols)), shape=(len(self.needs), n))

    def of_plates(self, plates):
        """The same matrix for a list of plates."""
        idx = [[r * self.C + c for r, c in p.studs] for p in plates]
        lens = [len(i) for i in idx]
        A = sp.csc_matrix((np.ones(sum(lens)), (np.concatenate(idx) if idx else [],
                                                np.repeat(np.arange(len(plates)), lens))),
                          shape=(self.R * self.C, len(plates)))
        return self.matrix(A)

    # ---- is it one piece, and how firmly?
    def _bridges(self, plates):
        """{set of baseplates: how many plates lie on exactly those}, for sets of two or more."""
        out = Counter()
        for p in plates:
            on = frozenset(int(self.ix[r * self.C + c]) for r, c in p.studs)
            if len(on) > 1:
                out[on] += 1
        return out

    def fillers(self, plates):
        """Baseplates wholly under one plate, which also lies on another baseplate."""
        out = set()
        for p in plates:
            on = Counter(int(self.ix[r * self.C + c]) for r, c in p.studs)
            if len(on) > 1:
                out |= {i for i, n in on.items() if n == self.area[i]}
        return frozenset(out)

    def _pieces(self, bridges):
        up = list(range(self.B))

        def top(x):
            while up[x] != x:
                up[x] = up[up[x]]
                x = up[x]
            return x
        for on in bridges:
            first, *rest = on
            for x in rest:
                up[top(x)] = top(first)
        out = {}
        for i in range(self.B):
            out.setdefault(top(i), set()).add(i)
        return sorted(out.values(), key=lambda s: -len(s))

    def _weakest(self, bridges, enough, skip=frozenset()):
        """Fewest plates holding some group to the rest, and that group, leaving out `skip`. Stops
        early at any group held by fewer than `enough` plates (0: never). Found as the smallest of
        the maximum flows out of one baseplate."""
        real = [i for i in range(self.B) if i not in skip]
        at = {i: k for k, i in enumerate(real)}
        slim = Counter()
        for on, count in bridges.items():
            on = frozenset(at[i] for i in on if i in at)
            if len(on) > 1:
                slim[on] += count
        B, n = len(real), len(real) + 2 * len(slim)
        r, c, v = [], [], []
        for i, (on, count) in enumerate(slim.items()):
            a, b = B + 2 * i, B + 2 * i + 1
            r.append(a); c.append(b); v.append(count)
            for x in on:
                r += [x, b]; c += [a, x]; v += [100000, 100000]
        G = sp.csr_matrix((v, (r, c)), shape=(n, n), dtype=np.int32)
        best, side = 10 ** 6, None
        for t in range(1, B):
            f = maximum_flow(G, 0, t)
            if f.flow_value < best:
                left = G - f.flow
                seen, stack = np.zeros(n, bool), [0]
                seen[0] = True
                while stack:
                    x = stack.pop()
                    lo, hi = left.indptr[x], left.indptr[x + 1]
                    for y, cap in zip(left.indices[lo:hi], left.data[lo:hi]):
                        if cap > 0 and not seen[y]:
                            seen[y] = True
                            stack.append(int(y))
                best, side = int(f.flow_value), frozenset(real[q] for q in np.where(seen[:B])[0])
                if best < enough:
                    break
        return best, side

    def _parts(self, pairs):
        """[(baseplate, baseplate, pairs)] of a list of stud pairs."""
        out = {}
        for s, t in pairs:
            a, b = int(self.ix[s]), int(self.ix[t])
            out.setdefault((min(a, b), max(a, b)), []).append((s, t))
        return [(a, b, p) for (a, b), p in out.items()]

    def report(self, plates, full=False):
        """full=True works out the exact strength even when it is more than enough."""
        if self.B < 2:
            return Report(True, 1, 10 ** 6, [], [set(range(self.B))])
        M = self.of_plates(plates)
        got = np.asarray(M.sum(1)).ravel()
        weak = [q for s, n in zip(self.stretches, got) if n < 0.5 for q in self._parts(s)]
        bridges = self._bridges(plates)
        pieces = self._pieces(bridges)
        if len(pieces) > 1:
            where = {i: k for k, g in enumerate(pieces) for i in g}
            seen = {(a, b) for a, b, _ in weak}
            weak += [(a, b, p) for (a, b), p in self.joins.items()
                     if where[a] != where[b] and (a, b) not in seen]
            return Report(False, len(pieces), 0, weak, pieces)
        skip = self.fillers(plates)
        strength, side = self._weakest(bridges, 0 if full else self.keep, skip)
        if strength < self.keep:
            seen = {(a, b) for a, b, _ in weak}
            weak += [(a, b, p) for (a, b), p in self.joins.items()
                     if (a in side) != (b in side) and not {a, b} & skip and (a, b) not in seen]
        return Report(not weak and strength >= self.keep, 1, strength, weak, pieces)

    def tighten(self, plates):
        """Add the groups that are linked too weakly right now. True if any were added."""
        bridges = self._bridges(plates)
        pieces = self._pieces(bridges)
        skip = self.fillers(plates)
        if len(pieces) > 1:
            new = [(frozenset(g), frozenset(), 1) for g in pieces]
        else:
            # groups are made of proper baseplates, plus the fillers that hang on to them alone
            links, host = Counter(), {}
            for on, count in bridges.items():
                proper = on - skip
                for f in on & skip:
                    host[f] = proper
                if len(proper) > 1:
                    for i in proper:
                        links[i] += count

            def group(some):
                return (frozenset(some) | {f for f, h in host.items() if h and h <= some}, frozenset(), self.keep)
            proper = [i for i in range(self.B) if i not in skip]
            new = [group(frozenset([i])) for i in proper if links[i] < self.keep] if len(proper) > 1 else []
            strength, side = self._weakest(bridges, self.keep, skip)
            if strength < self.keep:
                new.append(group(side))
        new = [g for g in dict.fromkeys(new) if g not in self.cuts and len(g[0]) < self.B]
        if new:                              # drop rules about baseplates that are only filler by now
            fixed = [c for c in self.cuts if c[0] & self.surely]
            self.cuts = fixed + [c for c in self.cuts if not c[0] & self.surely and not c[0] <= skip]
        self.cuts += new
        return bool(new)
