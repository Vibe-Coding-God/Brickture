"""A quick look at the picture in the colors somebody owns, before the real search.

It treats every stud on its own: how many studs each color can cover matters, plate sizes and
shapes do not. The finished mosaic looks much like it, a little blockier.
"""
import numpy as np

from . import image
from .catalog import rgb


def brightness(mosaic):
    """Average lightness (0 to 100) of the photo, and of the plates weighted by the studs they cover."""
    lab = image.srgb_to_lab(mosaic.target)[mosaic.mask()]
    total = light = 0.0
    for ((a, b), c), n in mosaic.inventory.items():
        total += n * a * b
        light += n * a * b * image.srgb_to_lab(np.array(rgb(c)) / 255)[0]
    return float(lab[:, 0].mean()), light / total if total else 0.0


def quick(mosaic, rounds=160):
    """(rows, cols, 3) colors in 0..1 of the whole board. Colors get prices that rise until no color
    is wanted on more studs than it can cover."""
    if not mosaic.colors:
        return mosaic.target
    names, pb = mosaic.problem(region=None)
    t = pb.target_lab.reshape(-1, 3)
    mask = mosaic.mask().ravel()
    cost = ((t[:, None] - pb.color_lab[None]) ** 2).sum(2) / 100.0
    vivid = np.hypot(pb.color_lab[:, 1], pb.color_lab[:, 2]) - np.hypot(t[:, 1], t[:, 2])[:, None]
    cost += pb.loud * np.maximum(vivid, 0) ** 2 / 100.0
    under = np.broadcast_to(pb.base_lab, mosaic.shape + (3,)).reshape(-1, 3)
    cost = np.column_stack([cost, ((t - under) ** 2).sum(1) / 100.0 + pb.bare_penalty])[mask]
    K = len(names)
    room = np.array([sum(n * a * b for ((a, b), c), n in mosaic.inventory.items() if c == k) for k in names], float)
    price, step = np.zeros(K + 1), 40.0
    for i in range(rounds):
        want = np.bincount((cost + price).argmin(1), minlength=K + 1)[:K]
        price[:K] = np.maximum(0, price[:K] + step * (want - room) / np.maximum(want + room, 1))
        step *= 0.97
    pick = (cost + price).argmin(1)
    for k in np.argsort(-(np.bincount(pick, minlength=K + 1)[:K] - room)):    # whatever is still too many
        mine = np.where(pick == k)[0]
        over = len(mine) - int(room[k])
        if over <= 0:
            continue
        left = room - np.bincount(pick, minlength=K + 1)[:K]
        other = cost[mine] + price
        other[:, k] = np.inf
        other[:, :K][:, left <= 0] = np.inf
        easy = np.argsort(other.min(1) - cost[mine, k])
        for s in easy[:over]:
            row = cost[mine[s]] + price
            row[k] = np.inf
            row[:K][left <= 0] = np.inf
            new = int(row.argmin())
            pick[mine[s]] = new
            if new < K:
                left[new] -= 1
    colors = np.array([rgb(c) for c in names], float).reshape(-1, 3) / 255
    out = np.array([rgb(c) for c in mosaic.base_colors().ravel()], float) / 255
    shown = np.where(mask)[0][pick < K]
    out[shown] = colors[pick[pick < K]]
    return out.reshape(mosaic.shape + (3,))
