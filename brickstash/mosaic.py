"""Everything between the user's choices and the solver: set up, solve, save, re-plan."""
from collections import Counter
from dataclasses import dataclass, replace
import json

import numpy as np

from . import image, solver
from .catalog import SECTION, rgb


@dataclass
class Mosaic:
    target: np.ndarray        # (R, C, 3) sRGB 0..1, what the picture should look like
    inventory: dict           # {(size, color name): count}
    base: str                 # baseplate color name
    fit: float = 0.0
    bare_penalty: float = 30.0
    keep_sections: bool = True
    loud: float = 1.0         # how strongly to avoid bricks more vivid than the photo
    plates: list = None
    gap: float = None

    @property
    def shape(self):
        return self.target.shape[:2]

    @property
    def colors(self):
        return sorted({c for (_, c), n in self.inventory.items() if n > 0})

    def problem(self, locked=()):
        names = self.colors + [c for c in sorted({self.plate_color(p) for p in locked})
                               if c not in self.colors]
        lab = image.srgb_to_lab(np.array([rgb(c) for c in names]).reshape(-1, 3) / 255)
        per_color = np.array([sum(n * a * b for ((a, b), c), n in self.inventory.items() if c == name)
                              for name in names], float)
        target = image.srgb_to_lab(self.target)
        if per_color.sum() > 0:
            target = image.fit_lightness(target, lab, per_color, self.fit)
        inv = {(s, names.index(c)): n for (s, c), n in self.inventory.items() if n > 0}
        lock = [solver.Plate(p.row, p.col, p.h, p.w, p.size, names.index(self.plate_color(p)))
                for p in locked]
        return names, solver.Problem(target, names, lab, inv,
                                     image.srgb_to_lab(np.array(rgb(self.base)) / 255),
                                     self.bare_penalty, self.loud,
                                     SECTION if self.keep_sections else None, lock)

    # plates store the color *name* outside the solver
    @staticmethod
    def plate_color(p):
        return p.color

    def solve(self, seconds=45, progress=None, locked=(), start=None, log=lambda s: None):
        names, pb = self.problem(locked)
        if not names:
            raise ValueError("Add at least one brick first.")

        def named(plates):
            return [solver.Plate(p.row, p.col, p.h, p.w, p.size, names[p.color]) for p in plates]

        def report(f, msg, plates):
            if progress:
                progress(f, msg, None if plates is None else named(plates))

        begin = [solver.Plate(p.row, p.col, p.h, p.w, p.size, names.index(p.color))
                 for p in (start or []) if p.color in names]
        sol = solver.solve(pb, seconds, progress=report, start=begin, log=log)
        self.plates, self.gap = named(sol.plates), sol.gap
        return self

    def replan(self, missing, finished, seconds=45, progress=None, log=lambda s: None):
        """Re-solve after losing pieces. `missing`: {(size, color): count}; `finished`: section numbers
        that are already built and must not change. Returns a new Mosaic; this one is untouched,
        so an interrupted re-plan cannot leave it half changed."""
        locked = [p for p in self.plates if self.sections_of(p) & set(finished)]
        inv = dict(self.inventory)
        for k, n in missing.items():
            inv[k] = max(0, inv.get(k, 0) - n)
        built = Counter((p.size, p.color) for p in locked)
        for k, n in built.items():            # what is already glued down is certainly owned
            inv[k] = max(inv.get(k, 0), n)
        rest = [p for p in self.plates if p not in set(locked)]
        return replace(self, inventory=inv, plates=None, gap=None).solve(seconds, progress, locked, rest, log)

    # ---- facts about the finished layout
    def section_grid(self):
        R, C = self.shape
        return -(-R // SECTION), -(-C // SECTION)

    def sections_of(self, p):
        wide = self.section_grid()[1]
        return {r // SECTION * wide + c // SECTION + 1 for r, c in p.studs}

    def used(self):
        return Counter((p.size, p.color) for p in self.plates)

    def left(self):
        u = self.used()
        return {k: n - u.get(k, 0) for k, n in self.inventory.items() if n - u.get(k, 0) > 0}

    def bare(self):
        R, C = self.shape
        return R * C - sum(p.h * p.w for p in self.plates)

    # ---- save and open
    def dumps(self):
        return json.dumps({
            "format": "brickstash-1", "shape": self.shape,
            "target": np.round(np.clip(self.target, 0, 1) * 255).astype(int).ravel().tolist(),
            "inventory": [[*s, c, n] for (s, c), n in self.inventory.items()],
            "base": self.base, "fit": self.fit, "bare_penalty": self.bare_penalty,
            "keep_sections": self.keep_sections, "loud": self.loud, "gap": self.gap,
            "plates": [[p.row, p.col, p.h, p.w, p.color] for p in self.plates]})

    @classmethod
    def loads(cls, text):
        try:
            d = json.loads(text)
            if d["format"] != "brickstash-1":
                raise ValueError
            m = cls(np.array(d["target"], float).reshape(*d["shape"], 3) / 255,
                    {((a, b), c): int(n) for a, b, c, n in d["inventory"]},
                    d["base"], d["fit"], d["bare_penalty"], d["keep_sections"], d["loud"], gap=d["gap"])
            m.plates = [solver.Plate(r, c, h, w, tuple(sorted((h, w))), col)
                        for r, c, h, w, col in d["plates"]]
            for p in m.plates:
                rgb(p.color)
            rgb(m.base)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise ValueError("This is not a saved BrickStash build.") from e
        return m
