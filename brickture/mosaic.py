"""Everything between the user's choices and the solver: set up, solve, save, re-plan."""
from collections import Counter
from dataclasses import dataclass, field, replace
import json
import time

import numpy as np

from . import boards, image, solver
from .lang import tr
from .links import Links
from .catalog import PAGE, rgb

BARE = {"cover": 100.0, "balanced": 30.0, "show": 0.0}     # cost of leaving a stud bare


def _lab(color):
    return image.srgb_to_lab(np.array(rgb(color)) / 255)


@dataclass
class Mosaic:
    target: np.ndarray        # (R, C, 3) sRGB 0..1 for the whole board
    inventory: dict           # {(size, color): count}
    base: str = "Light Bluish Gray"     # baseplate color, if no baseplates are listed
    fit: float = 0.0
    bare_penalty: float = BARE["cover"]
    loud: float = 1.0         # how strongly to avoid bricks more vivid than the photo
    cross: object = "joins"   # "joins": plates stay off the joins between baseplates if they can;
                              # "free": they may cross anything. Builds saved by older versions may
                              # have a number N here: no plate crosses a line every N studs
    stock: list = field(default_factory=list)      # boards.Stock: baseplates you own
    layout: list = None       # boards.Base: where each baseplate goes
    hold: str = "board"       # what holds the baseplates together: "board" behind them, or "plates"
    every: int = None         # if plates: see links.py
    keep: int = 1
    backing: str = "wood"     # if a board: "wood" or "behind" (see backing.py)
    backs: dict = field(default_factory=dict)      # if behind: {size: count}, back plates you own,
    behind: list = None       # where they go (boards.Base), and
    space: int = 0            # studs of border space they keep
    picture: tuple = None     # (row, col, rows, cols) if smaller than the board
    plates: list = None
    gap: float = None
    ended: str = None
    seconds: float = None
    verdict: str = None       # connection: None (nothing to connect), ok, impossible or not found
    fixes: list = None        # suggestions, if the connection did not work (see fixes.py)
    relaxed: object = field(default=None, repr=False, compare=False)

    @property
    def shape(self):
        return self.target.shape[:2]

    @property
    def colors(self):
        return sorted({c for (_, c), n in self.inventory.items() if n > 0})

    # ---- the board
    def mask(self):
        out = np.ones(self.shape, bool)
        if self.picture:
            r, c, h, w = self.picture
            out[:] = False
            out[r:r + h, c:c + w] = True
        return out

    def base_colors(self):
        R, C = self.shape
        if self.layout:
            return boards.color_map(self.layout, R, C)
        return np.full((R, C), self.base, object)

    def _blocks(self, n):
        """Number the n x n blocks, counted inside each baseplate from its own corner."""
        R, C = self.shape
        out, k = np.zeros((R, C), int), 0
        for b in self.layout or [boards.Base(0, 0, R, C, self.base)]:
            for r in range(b.row, b.row + b.h, n):
                for c in range(b.col, b.col + b.w, n):
                    k += 1
                    out[r:min(r + n, b.row + b.h), c:min(c + n, b.col + b.w)] = k
        return out

    @property
    def by_plates(self):
        """Must the plates hold the baseplates together?"""
        return self.hold == "plates" and len(self.layout or []) > 1

    @property
    def needs_backing(self):
        return self.hold != "plates" and len(self.layout or []) > 1

    def links(self):
        owned = {s for (s, _), n in self.inventory.items() if n > 0}
        return Links(self.layout, *self.shape, self.every, self.keep, self.mask(), owned)

    def _can_rearrange(self):
        """Could these baseplates lie in a different pattern, apart from their colors?"""
        sides = {(s.h, s.w) for s in self.stock if s.count > 0}
        return len(sides) > 1 or any(h != w for h, w in sides)

    def _has_small_baseplates(self):
        """Is some baseplate small enough to lie under one of the plates?"""
        sizes = [s for (s, _), n in self.inventory.items() if n > 0]
        return any(a >= min(b.h, b.w) and z >= max(b.h, b.w) for b in self.layout for a, z in sizes)

    def region(self):
        if self.cross in ("free", "joins") or self.hold == "plates":
            return None
        return self._blocks(int(self.cross))

    def apart(self):
        """The baseplate under each stud, if plates should stay off the joins."""
        if self.cross != "joins" or self.hold == "plates" or len(self.layout or []) < 2:
            return None
        return boards.index_map(self.layout, *self.shape)

    def crossing(self):
        """Plates that lie across a join between baseplates."""
        if len(self.layout or []) < 2:
            return []
        ix = boards.index_map(self.layout, *self.shape)
        return [p for p in self.plates if np.ptp(ix[p.row:p.row + p.h, p.col:p.col + p.w]) > 0]

    def section_map(self):
        """Guide page number for each stud, 1, 2, 3 ...; 0 where there is nothing to build."""
        n = PAGE
        whole = not self.layout or self.hold == "plates" or self.cross == "free" or \
            min(min(b.h, b.w) for b in self.layout) < 8
        if self.hold != "plates" and isinstance(self.cross, int) and 6 <= self.cross <= 20:
            n, whole = self.cross, False
        blocks = replace(self, layout=None)._blocks(n) if whole else self._blocks(n)
        live = [k for k in range(1, blocks.max() + 1) if self.mask()[blocks == k].any()]
        out = np.zeros_like(blocks)
        for i, k in enumerate(live, 1):
            out[blocks == k] = i
        return out

    def sections_of(self, p, sections=None):
        s = self.section_map() if sections is None else sections
        return set(int(v) for v in np.unique(s[p.row:p.row + p.h, p.col:p.col + p.w]))

    # ---- solving
    def problem(self, locked=(), base_lab=None, region="own"):
        names = self.colors + [c for c in sorted({p.color for p in locked}) if c not in self.colors]
        lab = image.srgb_to_lab(np.array([rgb(c) for c in names]).reshape(-1, 3) / 255)
        per_color = np.array([sum(n * a * b for ((a, b), c), n in self.inventory.items() if c == name)
                              for name in names], float)
        mask, target = self.mask(), image.srgb_to_lab(self.target)
        if per_color.sum() > 0 and self.fit > 0:
            target = target.copy()
            target[mask] = image.fit_lightness(target[mask], lab, per_color, self.fit)
        if base_lab is None:
            under = self.base_colors()
            base_lab = np.empty(self.shape + (3,))
            for c in set(under.ravel()):
                base_lab[under == c] = _lab(c)
        inv = {(s, names.index(c)): n for (s, c), n in self.inventory.items() if n > 0}
        lock = [p.with_color(names.index(p.color)) for p in locked]
        return names, solver.Problem(target, names, lab, inv, base_lab, self.bare_penalty, self.loud,
                                     self.region() if isinstance(region, str) else region,
                                     None if mask.all() else mask, lock,
                                     self.apart() if isinstance(region, str) else None)

    def _choose_layout(self, limit, log):
        """Set self.layout. Returns a Relaxation that fits it, if one was computed on the way."""
        R, C = self.shape
        colors = sorted({s.color for s in self.stock if s.count > 0})
        mask = self.mask()
        _, pb = self.problem(base_lab=_lab(colors[0]), region=None)
        bare = {k: ((pb.target_lab - _lab(k)) ** 2).sum(2) / 100.0 + self.bare_penalty for k in colors}

        def relaxed(layout):
            if layout is None:
                best = np.argmin([bare[k] for k in colors], axis=0)
                base, region = np.array([_lab(k) for k in colors])[best], None
            else:
                trial = replace(self, layout=layout)
                base, region = None, "own"
                _, pb = trial.problem()
                return solver.relax(pb, limit, log), None
            _, pb = self.problem(base_lab=base, region=region)
            lp = solver.relax(pb, limit, log)
            if lp is None:
                return None, None
            m = solver._Model(pb)
            A, _ = m.columns(lp.ids)
            return lp, np.asarray(A[:m.N] @ lp.x).reshape(R, C)

        self.layout, lp = boards.best_layout(self.stock, R, C, bare, mask, relaxed, limit, log)
        if self.layout is None:
            raise ValueError(tr("Those baseplates cannot make a board of this size.", "这些底板拼不出这个尺寸。"))
        return lp

    def solve(self, seconds=45, progress=None, locked=(), start=None, log=lambda s: None,
              stop=lambda: False, settle=False, quick=False):
        if not self.colors:
            raise ValueError(tr("Add at least one brick first.", "请先添加至少一块积木。"))
        t0, lp = time.time(), self.relaxed if quick else None
        if self.stock and not self.layout:
            if progress:
                progress(0.01, tr("Choosing where each baseplate goes", "正在安排每块底板的位置"), None)
            lp = self._choose_layout(max(8.0, seconds * 0.4), log)
        names, pb = self.problem(locked)
        links = self.links() if self.by_plates else None
        impossible = False
        if links and not quick:
            if progress:
                progress(0.02, tr("Checking that the baseplates can be connected", "正在检查底板能否连接起来"), None)
            impossible = solver.prove_impossible(pb, links)
        if lp is None:
            if progress:
                progress(0.03, tr("Working out the best use of your bricks", "正在计算怎样用好你的积木"), None)
            lp = solver.relax(pb, max((seconds - (time.time() - t0)) * 0.6, 10), log)
        self.relaxed = lp

        def named(plates):
            return [p.with_color(names[p.color]) for p in plates]

        def report(f, msg, plates):
            if progress:
                spent = time.time() - t0
                progress(min(0.99, max(f, spent / max(seconds, 1))) if f < 1 else 1.0, msg,
                         None if plates is None else named(plates))

        def left():
            return max(1.0, seconds - (time.time() - t0))

        begin = [p.with_color(names.index(p.color)) for p in (start or []) if p.color in names]
        more = dict(progress=report, log=log, stop=stop)
        movable = links and self.stock and not (quick or locked) and self._can_rearrange()
        if movable:
            impossible = False                  # the proof was only about this one layout
            bare = {s.color: ((pb.target_lab - _lab(s.color)) ** 2).sum(2) / 100.0 + self.bare_penalty
                    for s in self.stock}

        def use(layout):
            """Lay the baseplates this way."""
            nonlocal pb, links, lp
            if layout != self.layout:
                self.layout = layout
                _, pb = self.problem(locked)
                if len({s.color for s in self.stock}) > 1:
                    lp = solver.relax(pb, 15, log)
            links = self.links()

        def missing(plates):
            rep = links.report(plates)
            return 0 if rep.ok else len(rep.weak) + rep.pieces

        def run(limit, plates, **extra):
            return solver.solve(pb, limit, start=plates, settle=settle, relaxed=lp, links=links, **more, **extra)

        if movable and self._has_small_baseplates():
            # The picture first, then baseplates under it. Try a few ways of laying them, each time
            # letting the plates adapt, and go on with the best.
            rng = np.random.default_rng(0)
            first = solver.solve(pb, min(30.0, max(3.0, 0.15 * seconds)), relaxed=lp, **more)
            slot, tried, best = max(3.0, 0.15 * seconds), set(), None
            ways = [self.layout, boards.arrange(self.stock, *self.shape, first.plates, bare)]
            while ways and not stop() and (best is None or left() > 0.45 * seconds):
                way = ways.pop(0)
                if way and tuple(way) not in tried:
                    tried.add(tuple(way))
                    use(way)
                    sol = run(slot, best[2].plates if best else first.plates)
                    value = sol.cost + solver.MISS * missing(sol.plates)
                    log(f"baseplates laid way {len(tried)}: {missing(sol.plates)} weak spots, value {value:.0f}")
                    if best is None or value < best[0]:
                        best = (value, way, sol)
                if not ways and len(tried) < 5:
                    for noise in (0.0, 1.5):
                        ways.append(boards.arrange(self.stock, *self.shape, best[2].plates, bare, best[1],
                                                   noise=noise * rng.random(1 << 16)))
                    if all(not w or tuple(w) in tried for w in ways):
                        break
            use(best[1])
            sol = best[2] if stop() else run(left(), best[2].plates)
        elif movable:
            sol = run(left(), begin, give_up=0.5 * left())
            for _ in range(3):                             # still loose: move baseplates, try again
                gap = missing(sol.plates)
                if not gap or stop() or left() < 3:
                    break
                old, way = self.layout, boards.arrange(self.stock, *self.shape, sol.plates, bare, self.layout)
                if way:
                    use(way)
                    if missing(sol.plates) >= gap:
                        use(old)
                same = self.layout == old
                sol = run(left(), sol.plates, **({} if same else {"give_up": 0.6 * left()}))
        else:
            sol = run(left(), begin, quick=quick)
        self.plates, self.gap, self.ended = named(sol.plates), sol.gap, sol.ended
        self.seconds = time.time() - t0
        self.verdict = self.fixes = None
        if links:
            good = self.links().report(self.plates).ok
            self.verdict = "ok" if good else "impossible" if impossible else "not found"
        return self

    def replan(self, missing, finished, seconds=45, progress=None, log=lambda s: None, **more):
        """Re-solve after losing pieces. `missing`: {(size, color): count}; `finished`: section numbers
        that are already built and must not change. Returns a new Mosaic; this one is untouched,
        so an interrupted re-plan cannot leave it half changed."""
        s = self.section_map()
        locked = [p for p in self.plates if self.sections_of(p, s) & set(finished)]
        inv = dict(self.inventory)
        for k, n in missing.items():
            inv[k] = max(0, inv.get(k, 0) - n)
        built = Counter((p.size, p.color) for p in locked)
        for k, n in built.items():            # what is already in place is certainly owned
            inv[k] = max(inv.get(k, 0), n)
        rest = [p for p in self.plates if p not in set(locked)]
        return replace(self, inventory=inv, plates=None, gap=None, relaxed=None).solve(
            seconds, progress, locked, rest, log, **more)

    # ---- facts about the finished layout
    def used(self):
        return Counter((p.size, p.color) for p in self.plates)

    def left(self):
        u = self.used()
        return {k: n - u.get(k, 0) for k, n in self.inventory.items() if n - u.get(k, 0) > 0}

    def bare(self):
        return int(self.mask().sum()) - sum(p.h * p.w for p in self.plates)

    # ---- save and open
    def dumps(self):
        return json.dumps({
            "format": "brickstash-2",                 # Brickture's first name, kept so that old saved builds still open
            "shape": self.shape,
            "target": np.round(np.clip(self.target, 0, 1) * 255).astype(int).ravel().tolist(),
            "inventory": [[*s, c, n] for (s, c), n in self.inventory.items()],
            "base": self.base, "fit": self.fit, "bare_penalty": self.bare_penalty,
            "loud": self.loud, "cross": self.cross, "hold": self.hold, "every": self.every,
            "keep": self.keep, "backing": self.backing, "space": self.space,
            "backs": [[*s, n] for s, n in self.backs.items()], "behind": self.behind,
            "verdict": self.verdict, "picture": self.picture, "gap": self.gap,
            "stock": self.stock, "layout": self.layout,
            "plates": [[p.row, p.col, p.h, p.w, p.color] for p in self.plates]})

    @classmethod
    def loads(cls, text):
        try:
            d = json.loads(text)
            if d["format"] == "brickstash-1":         # saved by the first version
                d.update(cross=16 if d["keep_sections"] else "free", picture=None, stock=[],
                         layout=None, loud=d.get("loud", 0.0))
            elif d["format"] != "brickstash-2":
                raise ValueError
            R, C = d["shape"]
            m = cls(np.array(d["target"], float).reshape(R, C, 3) / 255,
                    {((a, b), c): int(n) for a, b, c, n in d["inventory"]},
                    d["base"], d["fit"], d["bare_penalty"], d["loud"], d["cross"],
                    [boards.Stock(*s) for s in d["stock"]],
                    [boards.Base(*b) for b in d["layout"]] if d["layout"] else None,
                    d.get("hold", "board"), d.get("every"), d.get("keep", 1),
                    "behind" if d.get("backing") == "behind" else "wood",
                    {(a, b): int(n) for a, b, n in d.get("backs", [])},
                    [boards.Base(*b) for b in d["behind"]] if d.get("behind") else None, int(d.get("space", 0)),
                    tuple(d["picture"]) if d["picture"] else None, gap=d["gap"])
            m.plates = [solver.Plate(r, c, h, w, tuple(sorted((h, w))), col)
                        for r, c, h, w, col in d["plates"]]
            for name in [p.color for p in m.plates] + [c for _, c in m.inventory] + [m.base] + \
                    [b.color for b in m.layout or []]:
                rgb(name)
            m.section_map()
            m.verdict = d.get("verdict")
            if m.by_plates:
                m.links()
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
            raise ValueError(tr("This is not a saved Brickture build.", "这不是“积木成画”保存的作品文件。")) from e
        return m
