"""The printable building guide (PDF)."""
from collections import Counter, defaultdict
import io
from pathlib import Path
import re

import numpy as np
from reportlab.lib.colors import Color, HexColor, black, white
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from . import backing, render
from .boards import Base
from .catalog import COLORS, label, rgb, size_name
from .lang import current, tr

INK, SOFT, LINE = HexColor("#1f2328"), HexColor("#5c6570"), HexColor("#d5d9de")
M = 46          # page margin, points


def note():
    return tr("LEGO® is a trademark of the LEGO Group of companies, which does not sponsor, authorize or "
              "endorse this guide.", "LEGO® 是乐高集团的商标，乐高集团未赞助、授权或认可本指南。")


# ---- fonts: PDF's own for English, a bundled one that has Chinese otherwise
def _noto(weight):
    name = f"NotoSansSC-{weight}"
    if name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(name, str(Path(__file__).parent / "fonts" / f"{name}.ttf")))
    return name


def _font():
    return _noto("Regular") if current() == "zh" else "Helvetica"


def _bold():
    return _noto("Bold") if current() == "zh" else "Helvetica-Bold"


def _clean(title):
    """A title with only characters that can be printed, and the font to print it in."""
    title = title.strip()[:60]
    if current() != "zh" and title == title.encode("latin-1", "ignore").decode("latin-1"):
        return title, _bold()
    font = _noto("Bold")
    known = pdfmetrics.getFont(font).face.charToGlyph
    return "".join(ch for ch in title if ord(ch) in known).strip(), font


def color_codes(mosaic):
    """A letter for each color used, most used first: A, B, C ... Z, AA, AB ..."""
    area = Counter()
    for p in mosaic.plates:
        area[p.color] += p.h * p.w
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"        # no I or O: too easy to misread
    codes = list(letters) + [a + b for a in letters for b in letters]
    return {c: codes[i] for i, (c, _) in enumerate(sorted(area.items(), key=lambda t: (-t[1], t[0])))}


def _fill(color):
    r, g, b = rgb(color)
    return Color(r / 255, g / 255, b / 255)


def _on(color):
    r, g, b = rgb(color)
    return black if 0.299 * r + 0.587 * g + 0.114 * b > 120 else white


def _edge(color):
    return Color(*(v / 255 for v in render.edge_color(rgb(color))))


def _swatch(c, x, y, color, code, w=20, h=14, size=9):
    c.setFillColor(_fill(color)); c.setStrokeColor(_edge(color)); c.setLineWidth(0.6)
    c.rect(x, y, w, h, fill=1, stroke=1)
    c.setFillColor(_on(color)); c.setFont(_bold(), size)
    c.drawCentredString(x + w / 2, y + h / 2 - size * 0.36, code)


def build_pdf(mosaic, title="My mosaic", page="letter"):
    W, H = A4 if page.lower() == "a4" else letter
    title = title if _clean(title)[0] else tr("My mosaic", "我的拼画")
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(W, H))
    c.setCreator("Brickture")
    c.setTitle(tr(f"{title} - building guide", f"{title} - 拼搭指南"))
    codes = color_codes(mosaic)
    smap = mosaic.section_map()
    _cover(c, W, H, mosaic, title, smap)
    if mosaic.layout:
        _baseplates(c, W, H, mosaic)
    if mosaic.needs_backing:
        _backing(c, W, H, mosaic)
    _pieces(c, W, H, mosaic, codes)
    where = [(p, mosaic.sections_of(p, smap)) for p in mosaic.plates]
    for s in range(1, smap.max() + 1):
        _section(c, W, H, mosaic, codes, s, smap, where)
    _leftovers(c, W, H, mosaic)
    c.save()
    return buf.getvalue()


def _foot(c, W, text=""):
    c.setFont(_font(), 9); c.setFillColor(SOFT)
    c.drawString(M, 26, text)
    c.drawRightString(W - M, 26, tr(f"Page {c.getPageNumber()}", f"第 {c.getPageNumber()} 页"))


def _heading(c, H, text, size=22, font=None):
    c.setFillColor(INK); c.setFont(font or _bold(), size)
    c.drawString(M, H - M - size * 0.8, text)


def _cover(c, W, H, m, title, smap):
    R, C = m.shape
    title, font = _clean(title)
    size = 28
    while size > 12 and c.stringWidth(title, font, size) > W - 2 * M:
        size -= 1
    _heading(c, H, title, size, font)
    c.setFont(_font(), 12); c.setFillColor(SOFT)
    cm = lambda n: f"{n * 0.8:.0f}"
    inch = lambda n: f"{n * 0.8 / 2.54:.0f}"
    c.drawString(M, H - M - 46, tr(
        f"{C} studs wide, {R} studs tall   ({cm(C)} x {cm(R)} cm, about {inch(C)} x {inch(R)} in)",
        f"宽 {C} 个凸点，高 {R} 个凸点（{cm(C)} x {cm(R)} 厘米，约 {inch(C)} x {inch(R)} 英寸）"))
    c.drawString(M, H - M - 63, tr(f"{len(m.plates):,} pieces", f"{len(m.plates):,} 块薄板") +
                 (tr(f", {m.bare():,} studs left bare", f"，{m.bare():,} 个凸点留空") if m.bare() else
                  tr(", every stud covered", "，所有凸点都已覆盖")))
    top, low = H - M - 82, 150
    k = min((W - 2 * M) / C, (top - low) / R)
    w, h = C * k, R * k
    x, y = (W - w) / 2, top - h
    c.drawImage(ImageReader(render.draw(m, scale=14)), x, y, w, h)
    boxes = {s: _box(smap, s) for s in range(1, smap.max() + 1)}
    for pen, width in ((white, 3), (INK, 1)):
        c.setStrokeColor(pen); c.setLineWidth(width)
        for r, q, rr, qq in boxes.values():
            c.rect(x + q * k, y + h - (r + rr) * k, qq * k, rr * k)
    for s, (r, q, rr, qq) in boxes.items():
        rad = min(10, 0.36 * k * min(rr, qq))
        cx, cy = x + q * k + rad + 4 * rad / 10, y + h - r * k - rad - 4 * rad / 10
        c.setFillColor(white); c.setStrokeColor(INK); c.setLineWidth(1)
        c.circle(cx, cy, rad, fill=1, stroke=1)
        c.setFillColor(INK); c.setFont(_bold(), rad * 1.1)
        c.drawCentredString(cx, cy - rad * 0.4, str(s))
    if m.by_plates:
        first = tr("1.  Lay your baseplates tightly side by side, as shown on the next page.", "1.  按下一页所示，把底板紧挨着摆好。")
    elif m.needs_backing:
        first = tr("1.  Lay out your baseplates and make the backing, as shown on the next pages.", "1.  按后面几页所示，摆好底板并做好背板。")
    elif m.layout:
        first = tr("1.  Lay out your baseplates as shown on the next page.", "1.  按下一页所示摆好底板。")
    else:
        first = tr(f"1.  Find or join baseplates in {label(m.base)} covering {C} x {R} studs.",
                   f"1.  准备{label(m.base)}底板，拼满宽 {C} x 高 {R} 个凸点。")
    steps = [tr("How to build", "拼搭方法"), first,
             tr("2.  Build one numbered section at a time. Each has its own page.", "2.  按编号一次拼一个分区，每个分区各有一页。"),
             tr("3.  Set out the pieces listed on that page, then place them row by row from the top left.",
                "3.  先备齐该页列出的薄板，再从左上角开始逐行拼放。")]
    if m.by_plates or m.crossing():
        steps[2] += tr(" Press dashed plates onto every baseplate they touch.", "虚线薄板要同时压住它碰到的每块底板。")
    ty = min(y - 24, 128)
    for i, t in enumerate(steps):
        c.setFont(_bold() if i == 0 else _font(), 12 if i == 0 else 11)
        c.setFillColor(INK); c.drawString(M, ty - i * 17, t)
    c.setFont(_font(), 7.5); c.setFillColor(SOFT); c.drawString(M, 42, note())
    _foot(c, W, "")
    c.showPage()


def _matrix(c, W, H, heading, intro, counts, codes=None, colors=None, remark=""):
    """Table of colors (rows) by plate sizes (columns), over as many pages as needed."""
    every = sorted({k[0] for k, n in counts.items() if n})
    if len(every) > 12:                          # too many columns for one page
        for i in range(0, len(every), 12):
            some = every[i:i + 12]
            _matrix(c, W, H, heading, [*intro[:1], tr(f"Sizes {size_name(some[0])} to {size_name(some[-1])}.", f"尺寸 {size_name(some[0])} 至 {size_name(some[-1])}。")],
                    {k: n for k, n in counts.items() if k[0] in some}, codes, colors, remark)
        return
    sizes = every
    colors = [x for x in colors if any(n and k[1] == x for k, n in counts.items())]
    x0, name_w = M, 186
    cw = min(46, (W - 2 * M - name_w - 40) / max(1, len(sizes)))
    row_h = 19
    todo = list(colors)
    first = True
    while todo or first:
        _heading(c, H, heading if first else heading + tr(" (continued)", "（续）"))
        y = H - M - 40
        if first:
            c.setFont(_font(), 11); c.setFillColor(SOFT)
            for line in intro:
                c.drawString(M, y, line); y -= 15
        y -= 18
        c.setFont(_bold(), 10); c.setFillColor(INK)
        c.drawString(x0, y, tr("Color", "颜色"))
        for i, s in enumerate(sizes):
            c.drawCentredString(x0 + name_w + cw * (i + 0.5), y, size_name(s))
        c.drawRightString(x0 + name_w + cw * len(sizes) + 40, y, tr("Total", "合计"))
        right = x0 + name_w + cw * len(sizes) + 40
        y -= 7
        c.setStrokeColor(INK); c.setLineWidth(1); c.line(x0, y, right, y)
        while todo and y - row_h > 78:
            name = todo.pop(0)
            y -= row_h
            _swatch(c, x0, y + 3, name, codes[name] if codes else "")
            c.setFont(_font(), 10); c.setFillColor(INK); 
            text, size = label(name), 9.5
            while c.stringWidth(text, _font(), size) > name_w - 30 and size > 6.5:
                size -= 0.25
            c.setFont(_font(), size); c.drawString(x0 + 27, y + 6, text)
            c.setFont(_font(), 10)
            total = 0
            for i, s in enumerate(sizes):
                n = counts.get((s, name), 0); total += n
                c.setFillColor(INK if n else LINE)
                c.drawCentredString(x0 + name_w + cw * (i + 0.5), y + 6, str(n) if n else "-")
            c.setFillColor(INK); c.setFont(_bold(), 10)
            c.drawRightString(right, y + 6, f"{total:,}")
            c.setStrokeColor(LINE); c.setLineWidth(0.5); c.line(x0, y, right, y)
        if not todo:
            c.setFont(_bold(), 10); c.setFillColor(INK)
            c.drawString(x0, y - 15, tr("Total", "合计"))
            for i, s in enumerate(sizes):
                c.drawCentredString(x0 + name_w + cw * (i + 0.5), y - 15,
                                    str(sum(n for k, n in counts.items() if k[0] == s)))
            c.drawRightString(right, y - 15, f"{sum(counts.values()):,}")
            if remark:
                c.setFont(_font(), 9); c.setFillColor(SOFT); c.drawString(x0, y - 38, remark)
        _foot(c, W)
        c.showPage()
        first = False


def _pieces(c, W, H, m, codes):
    _matrix(c, W, H, tr("Pieces you need", "需要的薄板"),
            [tr("The whole mosaic, by plate size and color.", "整幅拼画所需，按尺寸和颜色排列。"),
             tr("The letter on each color is the same letter printed on that piece in every section.",
                "每种颜色的字母，与各分区图中印在薄板上的字母相同。")],
            m.used(), codes, list(codes))


def _leftovers(c, W, H, m):
    left = m.left()
    if not left:
        return
    order = [x for x in COLORS if any(k[1] == x for k in left)]
    _matrix(c, W, H, tr("Pieces left over", "剩余的薄板"),
            [tr("What should still be in your pile when you finish.", "拼完后应该还剩下这些。")], left, None, order)


_WORD = re.compile("[\u4e00-\u9fff][\uff0c\u3002\uff1b\uff1a\uff09\u3001\u201d]*|[^\\s\u4e00-\u9fff]+|\\s+")


def _wrap(c, text, font, size, width):
    """Split into lines. Chinese may break between any two characters, but not before punctuation."""
    out, line = [], ""
    for word in _WORD.findall(text):
        if line and word.strip() and c.stringWidth(line + word, font, size) > width:
            out.append(line.rstrip())
            line = word
        elif line or word.strip():
            line += word
    return out + [line.rstrip()]


def _steps(c, W, y, steps):
    """Numbered steps, starting at height y. Returns the height below them."""
    for i, t in enumerate(steps, 1):
        c.setFillColor(INK); c.setFont(_bold(), 11); c.drawString(M, y, f"{i}.")
        c.setFont(_font(), 11)
        for row in _wrap(c, t, _font(), 11, W - 2 * M - 22):
            c.drawString(M + 22, y, row)
            y -= 14
        y -= 5
    return y


def backing_caption(p):
    return tr("Dark orange plates cross a join. Blue lines are the baseplates.", "深橙色薄板跨过接缝。蓝线是底板。") + (
        tr(" Outside them is the space for your border.", "蓝线外面是留给边框的空间。") if p.space else "")


def _backing(c, W, H, m):
    """How to make the backing: what to get, a drawing, and the steps."""
    p = backing.plan(m)
    R, C = m.shape
    _heading(c, H, tr("Make the backing", "制作背板"))
    c.setFont(_font(), 11); c.setFillColor(SOFT)
    extra = backing.to_get(p)
    c.drawString(M, H - M - 36, backing.summary(p) + tr(".", "。"))
    c.drawString(M, H - M - 51, tr("Finished size: ", "成品尺寸：") + backing.size_words(*p.outer))
    y = H - M - 74
    if p.kind == "wood":
        k = min((W - 2 * M - 70) / C, 270 / R)
        x0, y0 = M + 48, y - 18 - R * k
        c.setStrokeColor(INK); c.setLineWidth(1.4); c.setFillColor(HexColor("#f3e7d3"))
        c.rect(x0, y0, C * k, R * k, fill=1, stroke=1)
        for i, b in enumerate(m.layout, 1):
            c.setLineWidth(0.7); c.setDash(4, 3)
            c.rect(x0 + b.col * k, y0 + (R - b.row - b.h) * k, b.w * k, b.h * k, fill=0, stroke=1)
            c.setDash()
            size = max(5, min(18, 0.35 * k * min(b.h, b.w)))
            c.setFillColor(INK); c.setFont(_bold(), size)
            c.drawCentredString(x0 + (b.col + b.w / 2) * k, y0 + (R - b.row - b.h / 2) * k - size * 0.35, str(i))
        c.setFont(_font(), 9); c.setFillColor(SOFT)
        across, down = backing.join_marks(m)
        last = -99
        for q in [0] + across + [C]:
            if (q - last) * k >= 26 or q == C:
                c.drawCentredString(x0 + q * k, y - 12, f"{q * 0.8:g}")
                last = q
        last = -99
        for q in [0] + down + [R]:
            if (q - last) * k >= 11 or q == R:
                c.drawRightString(x0 - 6, y0 + (R - q) * k - 3, f"{q * 0.8:g}")
                last = q
        c.drawString(x0, y0 - 14, tr("Measurements in centimeters. Numbers in the boxes are baseplates.", "尺寸单位为厘米。方框中的数字是底板编号。"))
        y = y0 - 40
    else:
        head = [(tr("Piece", "薄板"), M), (tr("Number", "编号"), M + 120), (tr("Needed", "需要"), M + 220),
                (tr("You have", "你有"), M + 320), (tr("To get", "还缺"), M + 420)]
        c.setFont(_bold(), 10); c.setFillColor(INK)
        for t, x in head:
            c.drawString(x, y, t)
        y -= 6
        c.setStrokeColor(INK); c.setLineWidth(1); c.line(M, y, W - M, y)
        for part in p.parts:
            y -= 15
            c.setFont(_font(), 10)
            for t, (_, x) in zip((backing.part_name(part.size), part.number, part.need, part.have, part.get), head):
                c.drawString(x, y, str(t))
        y -= 8
        c.line(M, y, W - M, y)
        y -= 15
        c.setFont(_bold(), 10)
        for t, (_, x) in zip((tr("Total", "合计"), "", sum(x.need for x in p.parts), sum(x.have for x in p.parts), extra), head):
            c.drawString(x, y, str(t))
        y -= 16
        c.setFont(_font(), 9); c.setFillColor(SOFT)
        c.drawString(M, y, tr("These are back plates, not part of the picture. Number: the LEGO design number, for ordering.",
                             "这些是背板薄板，不用于画面。编号：乐高零件设计编号，方便购买。"))
        _foot(c, W); c.showPage()
        _heading(c, H, tr("Make the backing: where the plates go", "制作背板：薄板的位置"))
        c.setFont(_font(), 11); c.setFillColor(SOFT)
        c.drawString(M, H - M - 36, tr("These plates go behind the baseplates. Seen from the front, studs up.",
                                       "这些薄板放在底板背面。图为从正面看，凸点朝上。"))
        rr, cc = p.outer
        k = min((W - 2 * M) / cc, 390 / rr)
        pic = render.backing_plan(m, p, scale=max(12, int(4 * k)))
        y = H - M - 52 - rr * k
        c.drawImage(ImageReader(pic), M, y, cc * k, rr * k)
        y -= 14
        c.setFont(_font(), 9); c.setFillColor(SOFT)
        c.drawString(M, y, backing_caption(p))
        y -= 26
    steps = backing.steps(m, p)
    tall = sum(14 * len(_wrap(c, t, _font(), 11, W - 2 * M - 22)) + 5 for t in steps)
    if y - tall < 44:
        _foot(c, W); c.showPage()
        _heading(c, H, tr("Make the backing: steps", "制作背板：步骤"))
        y = H - M - 48
    _steps(c, W, y, steps)
    _foot(c, W)
    c.showPage()


def _box(smap, s):
    """Top row, left column, rows and columns of section s."""
    r, q = np.where(smap == s)
    return int(r.min()), int(q.min()), int(np.ptp(r)) + 1, int(np.ptp(q)) + 1


def _baseplates(c, W, H, m):
    """Where each baseplate goes."""
    R, C = m.shape
    _heading(c, H, tr("Lay out your baseplates", "摆放底板"))
    c.setFont(_font(), 11); c.setFillColor(SOFT)
    n = len(m.layout)
    c.drawString(M, H - M - 36, tr(
        f"{n} baseplate{'s' if n > 1 else ''}, {C} studs wide and {R} studs tall. "
        "Seen from the front, with the top of the picture at the top.",
        f"共 {n} 块底板，宽 {C} 个凸点，高 {R} 个凸点。图为从正面看，上方即画面上方。"))
    k = min((W - 2 * M) / C, 380 / R)
    x, y = M, H - M - 56 - R * k
    for i, b in enumerate(m.layout, 1):
        bx, by, w, h = x + b.col * k, y + (R - b.row - b.h) * k, b.w * k, b.h * k
        c.setFillColor(_fill(b.color)); c.setStrokeColor(INK); c.setLineWidth(1.2)
        c.rect(bx, by, w, h, fill=1, stroke=1)
        size = max(5, min(22, 0.4 * min(w, h)))
        c.setFillColor(_on(b.color)); c.setFont(_bold(), size)
        c.drawCentredString(bx + w / 2, by + h / 2 - size * 0.35, str(i))
    ty = y - 28
    weak = []
    if n > 1:
        if m.by_plates:
            weak = m.links().report(m.plates).weak
            says = tr("Red joins are weak. Support them from behind.", "红色接缝不牢固，请从背面加固。") if weak else \
                tr("Plates across the joins hold these together, so push them tightly side by side first.",
                   "跨过接缝的薄板会把它们固定住，所以请先把底板紧挨着摆好。")
        else:
            says = tr("These are joined from behind. The next pages show how.", "这些底板从背面固定。接下来几页说明怎样做。")
        c.setFillColor(INK); c.setFont(_font(), 11); c.drawString(M, y - 20, says)
        ty -= 22
    c.setStrokeColor(HexColor("#d61818")); c.setLineWidth(4)
    for _, _, pairs in weak:
        for s, t in pairs:
            (r1, c1), (r2, c2) = divmod(s, C), divmod(t, C)
            if r1 == r2:
                c.line(x + max(c1, c2) * k, y + (R - r1) * k, x + max(c1, c2) * k, y + (R - r1 - 1) * k)
            else:
                c.line(x + c1 * k, y + (R - max(r1, r2)) * k, x + (c1 + 1) * k, y + (R - max(r1, r2)) * k)
    kinds = {}
    for i, b in enumerate(m.layout, 1):
        kinds.setdefault((tuple(sorted((b.h, b.w))), b.color), []).append(i)
    have = Counter()
    for s in m.stock:
        have[tuple(sorted((s.h, s.w))), s.color] += s.count
    c.setFillColor(INK); c.setFont(_bold(), 12); c.drawString(M, ty, tr("Baseplates to use", "使用的底板"))
    for (size, color), ids in sorted(kinds.items(), key=lambda t: t[1]):
        ty -= 20
        if ty < 60:
            break
        _swatch(c, M, ty - 3, color, "")
        c.setFont(_font(), 10); c.setFillColor(INK)
        nums = ", ".join(map(str, ids))
        c.drawString(M + 27, ty, tr(f"{len(ids)} of {size_name(size)} in {label(color)}   (number{'s' if len(ids) > 1 else ''} {nums})",
                                      f"{size_name(size)} {label(color)}：{len(ids)} 块（编号 {nums}）")[:110])
    spare = [(k, n - len(kinds.get(k, []))) for k, n in have.items() if n > len(kinds.get(k, []))]
    if spare and ty > 110:
        ty -= 30
        c.setFont(_bold(), 12); c.drawString(M, ty, tr("Not needed", "用不到"))
        for (size, color), n in spare:
            ty -= 18
            if ty < 50:
                break
            c.setFont(_font(), 10); c.drawString(M, ty, tr(f"{n} of {size_name(size)} in {label(color)}", f"{size_name(size)} {label(color)}：{n} 块"))
    _foot(c, W)
    c.showPage()


def _visible_center(p, r0, c0, nr, nc, X, Y):
    """Middle of the part of a plate that shows on this page."""
    top, low = max(p.row, r0), min(p.row + p.h, r0 + nr)
    left, right = max(p.col, c0), min(p.col + p.w, c0 + nc)
    return (X(left) + X(right)) / 2, (Y(top) + Y(low)) / 2


def _section(c, W, H, m, codes, s, smap, where):
    R, C = m.shape
    r0, c0, nr, nc = _box(smap, s)
    plates = [p for p, on in where if s in on]
    mine = [p for p, on in where if min(on) == s]     # counted on the first page they appear
    _heading(c, H, tr(f"Section {s} of {smap.max()}", f"第 {s} 分区（共 {smap.max()} 个）"))
    c.setFont(_font(), 11); c.setFillColor(SOFT)
    c.drawString(M, H - M - 36, tr(f"{len(mine)} pieces", f"{len(mine)} 块薄板"))

    # where this section sits
    k = 54 / max(R, C)
    mx, my = W - M - C * k, H - M - R * k + 8
    c.setStrokeColor(SOFT); c.setLineWidth(0.6)
    c.setFillColor(white); c.rect(mx, my, C * k, R * k, fill=1, stroke=1)
    for t in range(1, smap.max() + 1):
        a, b, aa, bb = _box(smap, t)
        c.setFillColor(INK if t == s else white)
        c.rect(mx + b * k, my + (R - a - aa) * k, bb * k, aa * k, fill=1, stroke=1)

    # the grid
    u = min((W - 2 * M - 18) / nc, 464 / max(nr, 16), 34)
    gx, gy = M + 18, H - M - 82          # top-left corner
    X = lambda q: gx + (q - c0) * u
    Y = lambda r: gy - (r - r0) * u
    c.setFont(_font(), 9); c.setFillColor(SOFT)
    for q in range(nc):
        c.drawCentredString(gx + (q + 0.5) * u, gy + 5, str(c0 + q + 1))
    for r in range(nr):
        c.drawRightString(gx - 5, gy - (r + 0.5) * u - 3, str(r0 + r + 1))
    c.setLineWidth(0.8)
    under = m.base_colors()
    for b in m.layout or [Base(0, 0, R, C, m.base)]:       # the baseplates this section lies on
        t, l = max(b.row, r0), max(b.col, c0)
        hh, ww = min(b.row + b.h, r0 + nr) - t, min(b.col + b.w, c0 + nc) - l
        if hh > 0 and ww > 0:
            c.setFillColor(_fill(b.color)); c.setStrokeColor(INK)
            c.rect(X(l), Y(t + hh), ww * u, hh * u, fill=1, stroke=1)
    c.setLineWidth(0.4)
    for r in range(nr):
        for q in range(nc):
            c.setStrokeColor(_edge(under[r0 + r, c0 + q]))
            c.circle(gx + (q + 0.5) * u, gy - (r + 0.5) * u, u * 0.27, fill=0)
    spanning = {id(p) for p, on in where if len(on) > 1}
    c.saveState()
    clip = c.beginPath(); clip.rect(gx - 1, gy - nr * u - 1, nc * u + 2, nr * u + 2)
    c.clipPath(clip, stroke=0)
    for p in plates:
        x, y, w, h = X(p.col), Y(p.row + p.h), p.w * u, p.h * u
        c.setFillColor(_fill(p.color)); c.setStrokeColor(_edge(p.color)); c.setLineWidth(0.5)
        c.rect(x, y, w, h, fill=1, stroke=0)
        for r, q in p.studs:
            c.circle(X(q) + u / 2, Y(r) - u / 2, u * 0.27, fill=0)
        c.setFont(_bold(), 10)
        lx, ly = _visible_center(p, r0, c0, nr, nc, X, Y)
        c.setFillColor(_fill(p.color))
        c.circle(lx, ly, u * 0.24, fill=1, stroke=0)
        c.setFillColor(_on(p.color))
        c.drawCentredString(lx, ly - 3.6, codes[p.color])
        c.setStrokeColor(INK if _on(p.color) == black else white); c.setLineWidth(1.1)
        if id(p) in spanning:
            c.setDash(4, 3)
        c.rect(x + 0.6, y + 0.6, w - 1.2, h - 1.2, fill=0, stroke=1)
        c.setDash()
    c.restoreState()
    hint = tr("The letter shows the color. The outline shows the piece.", "字母表示颜色，轮廓表示薄板。")
    if any(id(p) in spanning for p in plates):
        hint += tr(" Dashed pieces continue on another page and are listed once.", "虚线薄板延续到另一页，只列一次。")

    # picking list
    need = defaultdict(Counter)
    for p in mine:
        need[p.color][p.size] += 1
    y0 = gy - nr * u - 26
    c.setFont(_bold(), 12); c.setFillColor(INK); c.drawString(M, y0, tr("Set out these pieces", "备齐这些薄板"))
    lines = []
    for col in [x for x in codes if x in need]:
        parts = [tr(f"{n} of {size_name(z)}", f"{size_name(z)} × {n}") for z, n in sorted(need[col].items(), key=lambda t: -t[0][0] * t[0][1])]
        lines.append((col, parts))
    space = y0 - 20 - 40
    cols_n = 1 if len(lines) * 19 <= space and len(lines) <= 5 else 2
    colw = (W - 2 * M) / cols_n
    size = 10 if cols_n == 1 else 9
    wrapped = []
    for col, parts in lines:                     # wrap long lists inside their column
        out, cur = [], ""
        for part in parts:
            t = part if not cur else f"{cur},  {part}"
            if c.stringWidth(t, _font(), size) > colw - 38 and cur:
                out.append(cur); cur = part
            else:
                cur = t
        wrapped.append((col, out + [cur]))
    heights = [12 * (len(t) - 1) + 19 for _, t in wrapped]
    total, acc, split = sum(heights), 0, len(wrapped)
    if cols_n == 2:
        for i, hh in enumerate(heights):
            if acc + hh > total / 2 + 8 and i:
                split = i; break
            acc += hh
    shrink = 1.0
    tallest = max(sum(heights[:split]), sum(heights[split:]))
    if tallest > space * 1.18:                   # too long for this page: give it its own
        c.setFont(_font(), 11); c.setFillColor(SOFT)
        c.drawString(M, y0 - 20, tr("This section uses many colors. The list is on the next page.", "这个分区颜色较多，清单在下一页。"))
        _foot(c, W, hint)
        c.showPage()
        _heading(c, H, tr(f"Pieces for section {s}", f"第 {s} 分区的薄板"))
        y0 = H - M - 34
    elif tallest > space:
        shrink = space / tallest
    for block, x in ((wrapped[:split], M), (wrapped[split:], M + colw)):
        y = y0 - 21
        for col, text in block:
            _swatch(c, x, y - 3, col, codes[col], h=14 * min(1, shrink + 0.1))
            c.setFont(_font(), size); c.setFillColor(INK)
            for j, t in enumerate(text):
                c.drawString(x + 27, y + 1 - j * 12 * shrink, t)
            y -= (12 * (len(text) - 1) + 19) * shrink
    if not lines:
        c.setFont(_font(), 11); c.setFillColor(SOFT)
        c.drawString(M, y0 - 20, tr("Nothing to place here: this section stays bare.", "这里不用拼，保持空白。"))
    _foot(c, W, hint)
    c.showPage()
