"""What to suggest when the plates cannot hold the baseplates together as firmly as asked."""
from collections import Counter
from dataclasses import dataclass, replace
import time

from . import boards, solver
from .catalog import label, size_name
from .lang import Later, tr
from .links import LEVELS, Links, describe, level_name, level_word

# baseplates that are easy to find, smallest first
STANDARD = [(8, 8), (8, 16), (16, 16), (16, 32), (32, 32), (32, 48), (48, 48), (64, 64)]


SECONDS = 45           # most time to spend looking for suggestions


@dataclass
class Fix:
    kind: str              # bigger, plates, lower or board
    text: object           # str() of it is in the reader's language
    mosaic: object = None  # the finished result, if it can be used right away
    change: float = None   # how much worse the colors match (0.01 = 1%)


def why(m, report):
    """The likely reason, in a sentence."""
    sizes = [s for (s, _), n in m.inventory.items() if n > 0]
    if all(s == (1, 1) for s in sizes):
        return tr("Your plates are all 1x1, and a 1x1 plate can't lie across a join.", "你的薄板全是 1x1，1x1 薄板无法跨过接缝。")
    if m.every and not any(b >= 4 or a >= 2 for a, b in sizes):
        return tr("None of your plates is big enough to grip two studs on both sides of a join. "
                  "That takes a 1x4, a 2x2 or anything larger.",
                  "你的薄板都不够大，无法在接缝两侧各压住两个凸点。至少需要 1x4、2x2 或更大的薄板。")
    if any(b.h * b.w == 1 for b in m.layout):
        return tr("A 1x1 baseplate fits under only one plate, so it can't link to its neighbors.", "1x1 的底板只能被一块薄板压住，无法与相邻底板相连。")
    mask = m.mask()
    if any(not mask[b.row:b.row + b.h, b.col:b.col + b.w].any() for b in m.layout):
        return tr("Some baseplates lie entirely in the bare border, where there are no plates to hold them.", "有些底板完全在空白边缘里，那里没有薄板可以固定它们。")
    return tr("There aren't enough plates that fit across the weak joins.", "能跨过薄弱接缝的薄板不够。")


def _cost(m):
    names, pb = m.problem()
    return solver.total_cost(pb, [p.with_color(names.index(p.color)) for p in m.plates])


def _merge(layout, weak, least):
    """Swap baseplates around the weak joins for standard ones of at least `least` square studs.
    Returns (new layout, [(old numbers, new baseplate), ...]) or None."""
    rows = sorted({b.row for b in layout})
    cols = sorted({b.col for b in layout})
    blocks = []
    for h, w in dict.fromkeys(p for s in STANDARD for p in (s, s[::-1])):
        if h * w < least:
            continue
        for r in rows:
            for c in cols:
                inside = [i for i, b in enumerate(layout) if b.row >= r and b.col >= c
                          and b.row + b.h <= r + h and b.col + b.w <= c + w]
                if len(inside) > 1 and sum(layout[i].h * layout[i].w for i in inside) == h * w:
                    blocks.append((h * w, frozenset(inside), boards.Base(r, c, h, w, layout[inside[0]].color)))
    blocks.sort(key=lambda t: t[0])
    chosen = []
    for a, b in weak:
        if any(a in s and b in s for _, s, _ in chosen):
            continue
        hit = next((t for t in blocks if a in t[1] and b in t[1]
                    and all(s <= t[1] or not s & t[1] for _, s, _ in chosen)), None)
        if hit is None:
            return None
        chosen = [t for t in chosen if not t[1] <= hit[1]] + [hit]
    gone = set().union(*(s for _, s, _ in chosen)) if chosen else set()
    new = sorted([b for i, b in enumerate(layout) if i not in gone] + [b for _, _, b in chosen])
    return new, [(sorted(i + 1 for i in s), b) for _, s, b in chosen]


def _numbers(n):
    return str(n[0]) if len(n) == 1 else tr(", ", "、").join(map(str, n[:-1])) + tr(f" and {n[-1]}", f" 和 {n[-1]}")


def _swap_text(swaps):
    if len(swaps) <= 2 and all(len(n) <= 9 for n, _ in swaps):
        return tr("; ", "；").join(tr(f"replace baseplates {_numbers(n)} with one {size}", f"把底板 {_numbers(n)} 换成一块 {size}")
                                   for n, size in ((n, size_name(tuple(sorted((b.h, b.w))))) for n, b in swaps))
    kinds = Counter(size_name(tuple(sorted((b.h, b.w)))) for _, b in swaps)
    total = sum(len(n) for n, _ in swaps)
    return tr(f"replace the {total} baseplates around the weak joins with ", f"把薄弱接缝周围的 {total} 块底板换成") + \
        tr(" and ", "和").join(tr(f"{n} of {s}" if n > 1 else f"one {s}", f" {n} 块 {s}") for s, n in kinds.items())


def _bigger(swaps, sure):
    text = _swap_text(swaps)
    return text[0].upper() + text[1:] + tr(".", "。") + ("" if sure else tr(
        " This removes the weak joins, but the search couldn't confirm that it's enough.",
        "这样就没有那些薄弱接缝了，但搜索没能确认这样是否足够。"))


def _lower(every, keep):
    if level_name(every, keep) != "custom":
        name = level_word(level_name(every, keep))
        return tr(f"{name} works.", f"“{name}”可以做到。")
    rule = describe(every, keep)
    return tr(f"These numbers work: {rule[0].lower()}{rule[1:]}", f"这组数字可以做到：{rule}")


def find(m, seconds=SECONDS, stop=lambda: False, progress=None):
    """A list of Fix, for a mosaic whose connection did not work."""
    t0 = time.time()
    report = m.links().report(m.plates)
    here = max(_cost(m), 1.0)
    out = []

    def left():
        return seconds - (time.time() - t0)

    def attempt(new, limit=9.0):
        """Try to connect `new`, starting from the plates we have. The finished Mosaic or None."""
        if stop() or left() < 2:
            return None
        if progress:
            progress(min(0.98, 1 - left() / seconds), tr("Looking for ways to fix the weak joins", "正在寻找加固薄弱接缝的办法"), None)
        new = new.solve(min(limit, left()), start=m.plates, quick=True, stop=stop)
        return new if new.verdict in ("ok", None) else None

    # 1. bigger baseplates
    weak = sorted({(a, b) for a, b, _ in report.weak})
    tried, untested = set(), None
    for least in (1, 256, 1024, 2304):
        merged = _merge(m.layout, weak, least)
        if merged is None or not merged[1] or tuple(merged[0]) in tried:
            continue
        tried.add(tuple(merged[0]))
        untested = untested or merged
        done = attempt(replace(m, layout=merged[0], stock=[]))
        if done:
            out.append(Fix("bigger", Later(lambda swaps=merged[1]: _bigger(swaps, True))))
            break
    else:
        if untested:
            out.append(Fix("bigger", Later(lambda: _bigger(untested[1], False))))
        elif weak:
            out.append(Fix("bigger", Later(lambda: tr("Use fewer, larger baseplates, so there are fewer joins to hold.",
                                                    "改用数量更少、尺寸更大的底板，接缝就会变少。"))))

    # 2. more plates
    area = Counter()
    for p in m.plates:
        area[p.color] += p.h * p.w
    if area:
        color = area.most_common(1)[0][0]
        own = m.inventory.get(((2, 4), color), 0)
        done = None
        for extra in dict.fromkeys((min(40, max(2, len(report.weak))), min(40, max(4, 2 * len(report.weak))))):
            done = done or attempt(replace(m, inventory={**m.inventory, ((2, 4), color): own + extra},
                                           relaxed=None), 12.0)
        if done:
            n = max(1, done.used().get(((2, 4), color), 0) - own)
            out.append(Fix("plates", Later(lambda: tr(
                f"Add {n} more 2x4 plate{'s' if n > 1 else ''}. This works with {label(color)}, for example.",
                f"再加 {n} 块 2x4 薄板，例如{label(color)}。"))))

    # 3. a lower strength: the strongest that works
    ladder = []
    if report.pieces == 1:                      # what the plates on the board already reach
        full = m.links().report(m.plates, full=True)
        for every in [e for e in range(m.every or 17, 17)] + [None]:
            if Links(m.layout, *m.shape, every, 1, m.mask()).report(m.plates).ok:
                ladder.append((every, min(m.keep, full.strength)))
                break
    ladder += [v for v in (LEVELS["strong"], LEVELS["firm"], LEVELS["basic"])]
    weaker = [(e, k) for e, k in dict.fromkeys(ladder)
              if (e, k) != (m.every, m.keep) and k <= m.keep and (e or 99) >= (m.every or 99)]
    weaker.sort(key=lambda v: (-(1 / (v[0] or 99)), -v[1]))
    for every, keep in weaker:
        new = replace(m, every=every, keep=keep, verdict="ok", fixes=None)
        if not new.links().report(m.plates).ok:
            new = attempt(replace(m, every=every, keep=keep))
        if new:
            out.append(Fix("lower", Later(lambda e=every, k=keep: _lower(e, k)), new, _cost(new) / here - 1))
            break

    # 4. something behind it
    out.append(Fix("board", Later(lambda: tr("Stick the baseplates onto it, so plates don't have to join them.",
                                             "把底板粘在上面，就不需要薄板来连接。")),
                   replace(m, hold="board", backing="wood", verdict=None, fixes=None)))
    return out
