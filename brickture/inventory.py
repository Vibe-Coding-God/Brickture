"""Read and write the list of what somebody owns: plates and baseplates."""
import csv
import io

from .boards import Stock
from .lang import tr
from .catalog import BY_LEGO_NUMBER, COLORS, MORE_SIZES, SIZES, read_size, size_name

PART_TO_SIZE = {part: size for size, part in {**SIZES, **MORE_SIZES}.items()}
ID_TO_COLOR = {str(i.rebrickable): n for n, i in COLORS.items() if i.rebrickable is not None}
NAME_TO_COLOR = {n.lower(): n for n in COLORS}


class InventoryError(ValueError):
    pass


def _count(text):
    try:
        n = float(text)
        if n != int(n) or n < 0:
            raise ValueError
        return int(n)
    except (ValueError, OverflowError):
        return None


def read_csv(text):
    """Return (plates, baseplates, notes). Accepts two layouts:

    size,color,lego_color,count   e.g.  2x4,Red,21,12   or   baseplate 32x32,Green,28,1
                                  (lego_color is optional; if given, it decides the color)
    Part,Color,Quantity           a Rebrickable parts list (other columns are ignored)
    """
    rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
    if not rows:
        raise InventoryError(tr("The file has no rows.", "文件里没有内容。"))
    head = {(h or "").strip().lower(): h for h in rows[0]}
    if {"size", "color", "count"} <= head.keys():
        ks, kc, kn, reb = head["size"], head["color"], head["count"], False
    elif {"part", "color", "quantity"} <= head.keys():
        ks, kc, kn, reb = head["part"], head["color"], head["quantity"], True
    else:
        raise InventoryError(tr("The first line must be 'size,color,count', or 'Part,Color,Quantity' from Rebrickable.",
                                "第一行必须是 size,color,count，或 Rebrickable 导出的 Part,Color,Quantity。"))
    inv, bases, other, notes = {}, {}, 0, []
    for i, row in enumerate(rows, 2):
        s, c, n = ((row.get(k) or "").strip() for k in (ks, kc, kn))
        num = (row.get(head.get("lego_color"), "") or "").strip() if not reb else ""
        if not (s or c or n):
            continue
        count = _count(n)
        is_base = not reb and s.lower().startswith("baseplate")
        if is_base:
            size = read_size(s[len("baseplate"):])
        else:
            size = PART_TO_SIZE.get(s.rstrip("ab")) if reb else read_size(s)
        if reb:
            color = ID_TO_COLOR.get(c)
        elif num:
            color = BY_LEGO_NUMBER.get(int(num)) if num.isdigit() else None
        else:
            color = NAME_TO_COLOR.get(c.lower())
        if count is None:
            notes.append(tr(f"Line {i}: '{n}' is not a whole number, so it was skipped.",
                            f"第 {i} 行：“{n}”不是整数，已跳过。"))
        elif size is None or color is None:
            if reb:
                other += count
            else:
                bad = tr(f"size '{s}'", f"尺寸“{s}”") if size is None else tr(f"color '{num or c}'", f"颜色“{num or c}”")
                notes.append(tr(f"Line {i}: {bad} was not understood, so it was skipped.",
                                f"第 {i} 行：看不懂{bad}，已跳过。"))
        elif count:
            where, key = (bases, (size, color)) if is_base else (inv, (size, color))
            where[key] = where.get(key, 0) + count
    if other:
        notes.append(tr(f"{other} pieces are not plain plates in a known color, so they were left out.",
                        f"有 {other} 块不是已知颜色的普通薄板，已略过。"))
    return inv, [Stock(h, w, c, n) for ((h, w), c), n in bases.items()], notes


def write_csv(inv, bases=()):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["size", "color", "lego_color", "count"])
    for (size, color), n in sorted(inv.items(), key=lambda t: (t[0][1], t[0][0])):
        if n:
            w.writerow([size_name(size), color, COLORS[color].lego, n])
    for b in bases:
        w.writerow([f"baseplate {b.h}x{b.w}", b.color, COLORS[b.color].lego, b.count])
    return out.getvalue()


def studs(inv):
    return sum(n * a * b for ((a, b), _), n in inv.items())
