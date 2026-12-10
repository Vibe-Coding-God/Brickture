"""Pictures of the mosaic."""
import numpy as np
from PIL import Image, ImageDraw

from .catalog import rgb
from .lang import tr


def edge_color(color):
    r, g, b = color
    return tuple(int(v * 0.70) for v in color) if r + g + b > 150 else tuple(v + 55 for v in color)


def draw(mosaic, plates=None, scale=12, detail=True):
    """The mosaic on its baseplates. `plates` defaults to the mosaic's own."""
    plates = (mosaic.plates or []) if plates is None else plates
    R, C = mosaic.shape
    z = scale
    under = mosaic.base_colors()
    lut = {c: np.array(rgb(c), np.uint8) for c in set(under.ravel())}
    cells = np.array([[lut[c] for c in row] for row in under], np.uint8)
    img = Image.fromarray(cells).resize((C * z, R * z), Image.Resampling.NEAREST)
    d = ImageDraw.Draw(img)
    q = z * 0.28
    if detail:
        for r in range(R):
            for c in range(C):
                x, y = c * z + z / 2, r * z + z / 2
                d.ellipse([x - q, y - q, x + q, y + q], outline=edge_color(rgb(under[r, c])))
        for b in mosaic.layout or []:
            d.rectangle([b.col * z, b.row * z, (b.col + b.w) * z - 1, (b.row + b.h) * z - 1],
                        outline=edge_color(rgb(b.color)))
    for p in plates:
        col = rgb(p.color)
        e = edge_color(col)
        box = [p.col * z, p.row * z, (p.col + p.w) * z - 1, (p.row + p.h) * z - 1]
        d.rectangle(box, fill=col, outline=e if detail else None)
        if detail:
            for r, c in p.studs:
                x, y = c * z + z / 2, r * z + z / 2
                d.ellipse([x - q, y - q, x + q, y + q], outline=e)
    return img


def pixels(grid, scale=8):
    """A (R, C, 3) color grid in 0..1 as a blocky picture."""
    a = np.round(np.clip(grid, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(a).resize((a.shape[1] * scale, a.shape[0] * scale), Image.Resampling.NEAREST)


def weak_joins(mosaic, report, scale=12):
    """The mosaic with its baseplates numbered and the weak joins in red."""
    from PIL import ImageFont
    img = draw(mosaic, scale=scale, detail=False)
    white = Image.new("RGB", img.size, (255, 255, 255))
    img = Image.blend(img, white, 0.45)
    d = ImageDraw.Draw(img)
    z, C = scale, mosaic.shape[1]
    for b in mosaic.layout:
        d.rectangle([b.col * z, b.row * z, (b.col + b.w) * z - 1, (b.row + b.h) * z - 1],
                    outline=(40, 40, 40), width=2)
    for _, _, pairs in report.weak:
        for s, t in pairs:
            (r1, c1), (r2, c2) = divmod(s, C), divmod(t, C)
            if r1 == r2:
                x = max(c1, c2) * z
                d.line([x, r1 * z, x, (r1 + 1) * z], fill=(214, 24, 24), width=max(4, z // 2))
            else:
                y = max(r1, r2) * z
                d.line([c1 * z, y, (c1 + 1) * z, y], fill=(214, 24, 24), width=max(4, z // 2))
    for i, b in enumerate(mosaic.layout, 1):
        size = int(min(26, 0.5 * z * min(b.h, b.w)))
        if size < 8:
            continue
        x, y = (b.col + b.w / 2) * z, (b.row + b.h / 2) * z
        d.ellipse([x - size * .8, y - size * .8, x + size * .8, y + size * .8], fill=(255, 255, 255),
                  outline=(40, 40, 40))
        d.text((x, y), str(i), fill=(20, 20, 20), anchor="mm", font=ImageFont.load_default(size))
    return img


def backing_plan(mosaic, plan, scale=12):
    """Where the back plates go. Baseplate outlines and numbers are drawn over them."""
    from PIL import ImageFont
    e, z, (R, C) = plan.space, scale, plan.outer
    img = Image.new("RGB", (C * z + 1, R * z + 1), (255, 255, 255))
    d = ImageDraw.Draw(img)

    def box(b):
        return [(b.col + e) * z, (b.row + e) * z, (b.col + b.w + e) * z, (b.row + b.h + e) * z]
    ix = {}
    for i, b in enumerate(mosaic.layout):
        for r in range(b.row, b.row + b.h):
            for c in range(b.col, b.col + b.w):
                ix[r, c] = i
    for b in mosaic.layout:
        d.rectangle(box(b), fill=(240, 242, 244))
    small = ImageFont.load_default(max(8, int(z * 0.85)))
    for b in plan.plates:
        on = {ix.get((r, c)) for r in range(b.row, b.row + b.h) for c in range(b.col, b.col + b.w)} - {None}
        d.rectangle(box(b), fill=(242, 169, 59) if len(on) > 1 else (250, 220, 170), outline=(146, 64, 14))
    for b in mosaic.layout:
        d.rectangle(box(b), outline=(30, 64, 120), width=max(2, z // 5))
    for b in plan.plates:
        if min(b.h, b.w) * z >= 20 and max(b.h, b.w) >= 4:
            x0, y0, x1, y1 = box(b)
            at, t = ((x0 + x1) / 2, (y0 + y1) / 2), f"{min(b.h, b.w)}x{max(b.h, b.w)}"
            a0, b0, a1, b1 = d.textbbox(at, t, anchor="mm", font=small)
            d.rectangle([a0 - 2, b0 - 2, a1 + 2, b1 + 2], fill=(255, 244, 222))
            d.text(at, t, fill=(70, 30, 5), anchor="mm", font=small)
    for i, b in enumerate(mosaic.layout, 1):
        s = int(min(30, 0.25 * z * min(b.h, b.w)))
        if s >= 9 and min(b.h, b.w) > 6:
            x0, y0, x1, y1 = box(b)
            d.text(((x0 + x1) / 2, (y0 + y1) / 2), str(i), fill=(30, 64, 120), anchor="mm",
                   font=ImageFont.load_default(s))
    return img


def connection_diagram(every, keep):
    """An SVG that shows what the two connection numbers mean, on a join 16 studs long."""
    import math
    u, gap, top = 15, 64, 46
    wide = 8 * u
    n = max(1, math.ceil(16 / every)) if every else 1
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {2 * wide + gap + 92} {16 * u + top + 34}" '
           'font-family="Helvetica,Arial,PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif" font-size="13">']

    def board(x, shift=0):
        for i in (0, 1):
            x0 = x + i * (4 * u) + (shift if i else 0)
            out.append(f'<rect x="{x0}" y="{top}" width="{4 * u}" height="{16 * u}" '
                       f'fill="{"#dfe3e7" if i else "#cfd5da"}" stroke="#59636e"/>')
            for r in range(16):
                for c in range(4):
                    out.append(f'<circle cx="{x0 + (c + .5) * u}" cy="{top + (r + .5) * u}" r="4" '
                               'fill="none" stroke="#9aa3ab"/>')

    def plate(x, y, h, text="", off=False):
        style = 'fill="none" stroke="#c2410c" stroke-dasharray="4 3"' if off else 'fill="#f59e0b" stroke="#92400e"'
        out.append(f'<rect x="{x + 1}" y="{y + 1}" width="{4 * u - 2}" height="{h - 2}" rx="2" {style}/>')
        if text:
            out.append(f'<text x="{x + 2 * u}" y="{y + h / 2 + 4.5}" text-anchor="middle" '
                       f'fill="{"#c2410c" if off else "#3b1d03"}">{text}</text>')
    # left: one plate across every stretch
    x = 58
    out.append(f'<text x="{x + 4 * u}" y="16" text-anchor="middle" font-weight="bold">{tr("Along each join", "每条接缝")}</text>')
    out.append(f'<text x="{x + 4 * u}" y="34" text-anchor="middle">'
               + (tr(f'a plate at least every {every} studs', f'至少每 {every} 个凸点一块') if every and every > 1 else
                  tr('a plate on every stud', '每个凸点处都有') if every else tr('no minimum', '不作要求')) + '</text>')
    board(x)
    edges = [round(i * 16 / n) for i in range(n + 1)] if every else [0, 16]
    for a, b in zip(edges, edges[1:]):
        h = min(2, b - a)
        y = top + ((a + b) / 2 - h / 2) * u
        if every:
            out.append(f'<path d="M{x - 8} {top + a * u + 2} h-7 V{top + b * u - 2} h7" fill="none" stroke="#59636e"/>')
            if n <= 8:
                out.append(f'<text x="{x - 20}" y="{top + (a + b) / 2 * u + 4}" text-anchor="end">{b - a}</text>')
        plate(x + 2 * u, y, h * u)
    out.append(f'<text x="{x + 4 * u}" y="{top + 16 * u + 18}" text-anchor="middle" fill="#59636e">'
               + (tr('studs', '凸点') if every else tr('linked somewhere', '某处相连即可')) + '</text>')
    # right: how many may come loose
    x = 58 + wide + gap
    loose = keep - 1
    out.append(f'<text x="{x + 4 * u}" y="16" text-anchor="middle" font-weight="bold">{tr("If plates come loose", "如果薄板松脱")}</text>')
    out.append(f'<text x="{x + 4 * u}" y="34" text-anchor="middle">'
               + (tr(f'any {loose} off: still one piece', f'松脱任意 {loose} 块仍是一整块') if loose else tr('even one may split it', '松脱一块就可能分开')) + '</text>')
    board(x)
    k = max(keep, 1)
    step = 16 / k
    h = min(2, max(1, int(step)))
    for i in range(k):
        y = top + ((i + .5) * step - h / 2) * u
        plate(x + 2 * u, y, h * u, tr("off", "松脱") if i < loose else tr("holds", "固定"), off=i < loose)
    out.append(f'<text x="{x + 4 * u}" y="{top + 16 * u + 18}" text-anchor="middle" fill="#59636e">'
               + tr(f'{keep} plate{"s" if keep > 1 else ""} linking two parts', f'连接两部分的薄板：{keep} 块') + '</text>')
    out.append('</svg>')
    return "".join(out)
