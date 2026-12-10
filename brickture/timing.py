"""Search times: how long to suggest, and reading and writing HH:MM:SS."""
import math
import re
import time

import numpy as np

from . import image, solver
from .lang import tr

REFERENCE = 0.14      # seconds `measure_speed` took where the formula below was fitted


def measure_speed():
    """How slow this computer is: 1.0 like the reference, 2.0 takes twice as long."""
    rng = np.random.default_rng(0)
    target = image.srgb_to_lab(rng.random((16, 16, 3)))
    lab = image.srgb_to_lab(rng.random((10, 3)))
    sizes = [(1, 1), (1, 2), (1, 4), (2, 2), (2, 4)]
    pb = solver.Problem(target, list(range(10)), lab, {(s, c): 4 for s in sizes for c in range(10)},
                        lab[0])
    t = time.time()
    for _ in range(3):
        solver.relax(pb, 10)
    return min(4.0, max(0.5, (time.time() - t) / 3 / REFERENCE))


def suggest(studs, kinds, baseplate_colors=1, slowness=1.0):
    """Seconds after which more searching rarely shows. `kinds`: different (size, color) pairs."""
    t = 35 * (studs / 1024) ** 0.6 * (kinds / 100) ** 0.9 * slowness
    if baseplate_colors > 1:
        t *= 1.4                      # the baseplate layout has to be searched too
    return int(max(10, math.ceil(t / 5) * 5))


def connecting(studs, join_studs, every, slowness=1.0):
    """Extra seconds for holding the baseplates together with plates: a second relaxation, which
    grows with the picture, and repairs along the joins."""
    t = (1 + 0.002 * studs + 0.008 * join_studs * (1.5 if every and every < 8 else 1.0)) * slowness
    return int(max(5, math.ceil(t / 5) * 5))


def in_words(seconds):
    return tr(f"{seconds} seconds", f"{seconds} 秒") if seconds < 90 else \
        tr(f"{round(seconds / 60)} minutes", f"{round(seconds / 60)} 分钟")


def to_text(seconds):
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def from_text(text):
    """'01:30:00' -> 5400. Raises ValueError with a message for the user."""
    m = re.fullmatch(r"(\d{1,2}):(\d{1,2}):(\d{1,2})", text.strip())
    if not m or int(m[2]) > 59 or int(m[3]) > 59:
        raise ValueError(tr("Write the time as HH:MM:SS, for example 00:01:30.", "请按 时:分:秒 填写，例如 00:01:30。"))
    s = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
    if s < 1:
        raise ValueError(tr("Use at least 1 second.", "至少需要 1 秒。"))
    return s
