"""Ready-made piles to start from: LEGO sets, and random piles for trying the app."""
from collections import Counter

import numpy as np

from .boards import Stock
from .catalog import COLORS
from .lang import tr

# Set 40179, Mosaic Maker: 900 plates 1x1 in each of five colors, on a 48x48 baseplate in Light Bluish
# Gray (part 4186). LEGO, BrickLink and The Brothers Brick agree on these numbers. Boxes also hold a
# few spares (about 10 of each color), which are not counted here.
SETS = {
    "40179": (tr, "LEGO 40179 Mosaic Maker", "乐高 40179 马赛克拼画套装",
              {((1, 1), c): 900 for c in ("White", "Light Bluish Gray", "Dark Bluish Gray", "Black", "Yellow")},
              [Stock(48, 48, "Light Bluish Gray", 1)]),
}


def set_name(key):
    pick, en, zh, *_ = SETS[key]
    return pick(en, zh)


def set_contents(key):
    """(plates, baseplates)"""
    return dict(SETS[key][3]), list(SETS[key][4])


# ------------------------------------------------------------------ random piles
LEAST, MOST = 20, 6000
SIZES_OF_PILE = {"S": (20, 199, 100), "M": (200, 599, 350), "L": (600, MOST, 800)}   # from, to, suggested

_SIZES = {(1, 1): 22, (1, 2): 20, (1, 3): 8, (1, 4): 11, (1, 6): 5, (1, 8): 3, (2, 2): 12, (2, 3): 7,
          (2, 4): 8, (2, 6): 2, (2, 8): 1, (4, 4): 1}
_ALWAYS = ["Black", "White", "Light Bluish Gray", "Dark Bluish Gray", "Tan", "Reddish Brown"]   # so most photos can work
_BASES = {"S": [[(16, 16, 1)], [(16, 16, 2)], [(16, 32, 1)]],
          "M": [[(32, 32, 1)], [(16, 16, 4)], [(16, 32, 2)], [(32, 32, 1), (16, 16, 2)]],
          "L": [[(48, 48, 1)], [(16, 16, 9)], [(32, 32, 1), (16, 16, 5)], [(32, 32, 4)]]}
STUDS_EACH = sum(a * b * n for (a, b), n in _SIZES.items()) / sum(_SIZES.values())


def pile_size(count):
    """'S', 'M' or 'L' for a number of plates."""
    return next(k for k, (lo, hi, _) in SIZES_OF_PILE.items() if count <= hi)


def pile_word(size):
    return {"S": tr("Small", "小"), "M": tr("Medium", "中"), "L": tr("Large", "大")}[size]


def random_pile(count, seed=None):
    """`count` plates in common sizes and colors, and baseplates to match: (plates, baseplates)."""
    rng = np.random.default_rng(seed)
    count = int(min(MOST, max(LEAST, count)))
    common = [c for c, i in COLORS.items() if not i.retired and i.parts >= 300 and c not in _ALWAYS]
    weight = np.array([COLORS[c].parts for c in common], float) ** 0.7
    some = rng.choice(len(common), int(rng.integers(3, 9)), replace=False, p=weight / weight.sum())
    colors = _ALWAYS + [common[i] for i in some]
    share = rng.dirichlet(np.full(len(colors), 8.0))
    sizes = list(_SIZES)
    chance = np.array(list(_SIZES.values()), float)
    which = rng.choice(len(colors), count, p=share)
    kind = rng.choice(len(sizes), count, p=chance / chance.sum())
    pile = Counter((sizes[k], colors[w]) for k, w in zip(kind, which))
    options = _BASES[pile_size(count)]
    color = str(rng.choice(["Light Bluish Gray", "Light Bluish Gray", "Dark Bluish Gray", "White", "Green", "Tan"]))
    bases = [Stock(h, w, color, n) for h, w, n in options[rng.integers(len(options))]]
    return dict(pile), bases
