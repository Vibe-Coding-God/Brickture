"""Read and write the list of bricks somebody owns: {((short, long), color name): count}."""
import csv
import io

from .catalog import COLORS, SIZES, size_name

PART_TO_SIZE = {part: size for size, part in SIZES.items()}
ID_TO_COLOR = {str(cid): name for name, (_, cid) in COLORS.items()}
NAME_TO_COLOR = {n.lower(): n for n in COLORS}


class InventoryError(ValueError):
    pass


def _size(text):
    t = text.lower().replace("×", "x").replace(" ", "")
    try:
        a, b = sorted(int(v) for v in t.split("x"))
    except ValueError:
        return None
    return (a, b) if (a, b) in SIZES else None


def _count(text):
    try:
        n = float(text)
        if n != int(n) or n < 0:
            raise ValueError
        return int(n)
    except (ValueError, OverflowError):
        return None


def read_csv(text):
    """Return (inventory, notes). Accepts two layouts:

    size,color,count        e.g.  2x4,Red,12
    Part,Color,Quantity     a Rebrickable parts list (other columns are ignored)
    """
    rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
    if not rows:
        raise InventoryError("The file has no rows.")
    head = {(h or "").strip().lower(): h for h in rows[0]}
    if {"size", "color", "count"} <= head.keys():
        ks, kc, kn, reb = head["size"], head["color"], head["count"], False
    elif {"part", "color", "quantity"} <= head.keys():
        ks, kc, kn, reb = head["part"], head["color"], head["quantity"], True
    else:
        raise InventoryError("The first line must be 'size,color,count', "
                             "or 'Part,Color,Quantity' from Rebrickable.")
    inv, other, notes = {}, 0, []
    for i, row in enumerate(rows, 2):
        s, c, n = ((row.get(k) or "").strip() for k in (ks, kc, kn))
        if not (s or c or n):
            continue
        count = _count(n)
        size = PART_TO_SIZE.get(s.rstrip("ab")) if reb else _size(s)
        color = ID_TO_COLOR.get(c) if reb else NAME_TO_COLOR.get(c.lower())
        if count is None:
            notes.append(f"Line {i}: '{n}' is not a whole number, so it was skipped.")
        elif size is None or color is None:
            if reb:
                other += count
            else:
                bad = f"size '{s}'" if size is None else f"color '{c}'"
                notes.append(f"Line {i}: {bad} is not in the catalog, so it was skipped.")
        elif count:
            inv[size, color] = inv.get((size, color), 0) + count
    if other:
        notes.append(f"{other} pieces are not plain plates in a known color, so they were left out.")
    return inv, notes


def write_csv(inv):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["size", "color", "count"])
    for (size, color), n in sorted(inv.items(), key=lambda t: (t[0][1], t[0][0])):
        if n:
            w.writerow([size_name(size), color, n])
    return out.getvalue()


def studs(inv):
    return sum(n * a * b for ((a, b), _), n in inv.items())
