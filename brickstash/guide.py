"""The printable building guide (PDF)."""
from collections import Counter, defaultdict
import io

from reportlab.lib.colors import Color, HexColor, black, white
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from . import render
from .catalog import COLORS, SECTION, SIZES, rgb, size_name

INK, SOFT, LINE = HexColor("#1f2328"), HexColor("#5c6570"), HexColor("#d5d9de")
M = 46          # page margin, points
NOTE = ("LEGO® is a trademark of the LEGO Group of companies, which does not sponsor, "
        "authorize or endorse this guide.")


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
    c.setFillColor(_on(color)); c.setFont("Helvetica-Bold", size)
    c.drawCentredString(x + w / 2, y + h / 2 - size * 0.36, code)


def build_pdf(mosaic, title="My mosaic", page="letter"):
    W, H = A4 if page.lower() == "a4" else letter
    title = title.encode("latin-1", "ignore").decode("latin-1").strip()[:60] or "My mosaic"
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(W, H))
    c.setTitle(f"{title} - building guide")
    codes = color_codes(mosaic)
    _cover(c, W, H, mosaic, title)
    _pieces(c, W, H, mosaic, codes)
    rows, cols = mosaic.section_grid()
    for s in range(1, rows * cols + 1):
        _section(c, W, H, mosaic, codes, s)
    _leftovers(c, W, H, mosaic)
    c.save()
    return buf.getvalue()


def _foot(c, W, text=""):
    c.setFont("Helvetica", 9); c.setFillColor(SOFT)
    c.drawString(M, 26, text)
    c.drawRightString(W - M, 26, f"Page {c.getPageNumber()}")


def _heading(c, H, text, size=22):
    c.setFillColor(INK); c.setFont("Helvetica-Bold", size)
    c.drawString(M, H - M - size * 0.8, text)


def _cover(c, W, H, m, title):
    R, C = m.shape
    _heading(c, H, title, 28)
    c.setFont("Helvetica", 12); c.setFillColor(SOFT)
    cm = lambda n: f"{n * 0.8:.0f}"
    inch = lambda n: f"{n * 0.8 / 2.54:.0f}"
    c.drawString(M, H - M - 46, f"{C} studs wide, {R} studs tall   ({cm(C)} x {cm(R)} cm, "
                                f"about {inch(C)} x {inch(R)} in)")
    c.drawString(M, H - M - 63, f"{len(m.plates):,} pieces" +
                 (f", {m.bare():,} studs left bare" if m.bare() else ", every stud covered"))
    top, low = H - M - 82, 150
    k = min((W - 2 * M) / C, (top - low) / R)
    w, h = C * k, R * k
    x, y = (W - w) / 2, top - h
    c.drawImage(ImageReader(render.draw(m, scale=14)), x, y, w, h)
    rows, cols = m.section_grid()
    c.setLineWidth(2)
    for pen, width in ((white, 3), (INK, 1)):
        c.setStrokeColor(pen); c.setLineWidth(width)
        for a in range(0, C + 1, SECTION):
            c.line(x + min(a, C) * k, y, x + min(a, C) * k, y + h)
        for a in range(0, R + 1, SECTION):
            c.line(x, y + h - min(a, R) * k, x + w, y + h - min(a, R) * k)
        c.rect(x, y, w, h)
    for s in range(rows * cols):
        r, q = divmod(s, cols)
        cx, cy = x + q * SECTION * k + 14, y + h - r * SECTION * k - 14
        c.setFillColor(white); c.setStrokeColor(INK); c.setLineWidth(1)
        c.circle(cx, cy, 10, fill=1, stroke=1)
        c.setFillColor(INK); c.setFont("Helvetica-Bold", 11)
        c.drawCentredString(cx, cy - 4, str(s + 1))
    steps = ["How to build",
             f"1.  Find or join {m.base.lower()} baseplates covering {C} x {R} studs.",
             f"2.  Build one numbered section at a time. Each has its own page and is {SECTION} x {SECTION} studs or less.",
             "3.  Set out the pieces listed on that page, then place them row by row from the top left."]
    ty = min(y - 24, 128)
    for i, t in enumerate(steps):
        c.setFont("Helvetica-Bold" if i == 0 else "Helvetica", 12 if i == 0 else 11)
        c.setFillColor(INK); c.drawString(M, ty - i * 17, t)
    c.setFont("Helvetica", 7.5); c.setFillColor(SOFT); c.drawString(M, 42, NOTE)
    _foot(c, W, "")
    c.showPage()


def _matrix(c, W, H, heading, intro, counts, codes=None, colors=None, note=""):
    """Table of colors (rows) by plate sizes (columns), over as many pages as needed."""
    sizes = [s for s in SIZES if any(n and k[0] == s for k, n in counts.items())]
    colors = [x for x in colors if any(n and k[1] == x for k, n in counts.items())]
    x0, name_w = M, 150
    cw = min(46, (W - 2 * M - name_w - 44) / max(1, len(sizes)))
    row_h = 19
    todo = list(colors)
    first = True
    while todo or first:
        _heading(c, H, heading if first else f"{heading} (continued)")
        y = H - M - 40
        if first:
            c.setFont("Helvetica", 11); c.setFillColor(SOFT)
            for line in intro:
                c.drawString(M, y, line); y -= 15
        y -= 18
        c.setFont("Helvetica-Bold", 10); c.setFillColor(INK)
        c.drawString(x0, y, "Color")
        for i, s in enumerate(sizes):
            c.drawCentredString(x0 + name_w + cw * (i + 0.5), y, size_name(s))
        c.drawRightString(x0 + name_w + cw * len(sizes) + 40, y, "Total")
        right = x0 + name_w + cw * len(sizes) + 40
        y -= 7
        c.setStrokeColor(INK); c.setLineWidth(1); c.line(x0, y, right, y)
        while todo and y - row_h > 78:
            name = todo.pop(0)
            y -= row_h
            _swatch(c, x0, y + 3, name, codes[name] if codes else "")
            c.setFont("Helvetica", 10); c.setFillColor(INK); c.drawString(x0 + 27, y + 6, name)
            total = 0
            for i, s in enumerate(sizes):
                n = counts.get((s, name), 0); total += n
                c.setFillColor(INK if n else LINE)
                c.drawCentredString(x0 + name_w + cw * (i + 0.5), y + 6, str(n) if n else "-")
            c.setFillColor(INK); c.setFont("Helvetica-Bold", 10)
            c.drawRightString(right, y + 6, f"{total:,}")
            c.setStrokeColor(LINE); c.setLineWidth(0.5); c.line(x0, y, right, y)
        if not todo:
            c.setFont("Helvetica-Bold", 10); c.setFillColor(INK)
            c.drawString(x0, y - 15, "Total")
            for i, s in enumerate(sizes):
                c.drawCentredString(x0 + name_w + cw * (i + 0.5), y - 15,
                                    str(sum(n for k, n in counts.items() if k[0] == s)))
            c.drawRightString(right, y - 15, f"{sum(counts.values()):,}")
            if note:
                c.setFont("Helvetica", 9); c.setFillColor(SOFT); c.drawString(x0, y - 38, note)
        _foot(c, W)
        c.showPage()
        first = False


def _pieces(c, W, H, m, codes):
    _matrix(c, W, H, "Pieces you need",
            ["The whole mosaic, by plate size and color.",
             "The letter on each color is the same letter printed on that piece in every section."],
            m.used(), codes, list(codes))


def _leftovers(c, W, H, m):
    left = m.left()
    if not left:
        return
    order = [x for x in COLORS if any(k[1] == x for k in left)]
    _matrix(c, W, H, "Pieces left over", ["What should still be in your pile when you finish."], left, None, order)


def _section(c, W, H, m, codes, s):
    R, C = m.shape
    rows, cols = m.section_grid()
    sr, sc = divmod(s - 1, cols)
    r0, c0 = sr * SECTION, sc * SECTION
    nr, nc = min(SECTION, R - r0), min(SECTION, C - c0)
    plates = [p for p in m.plates if s in m.sections_of(p)]
    mine = [p for p in plates if min(m.sections_of(p)) == s]     # counted on the first page they appear
    _heading(c, H, f"Section {s} of {rows * cols}")
    c.setFont("Helvetica", 11); c.setFillColor(SOFT)
    c.drawString(M, H - M - 36, f"{len(mine)} pieces")

    # where this section sits
    k = 54 / max(rows, cols)
    mx, my = W - M - cols * k, H - M - rows * k + 8
    for a in range(rows):
        for b in range(cols):
            on = (a, b) == (sr, sc)
            c.setFillColor(INK if on else white); c.setStrokeColor(SOFT); c.setLineWidth(0.6)
            c.rect(mx + b * k, my + (rows - 1 - a) * k, k, k, fill=1, stroke=1)

    # the grid
    u = min((W - 2 * M - 18) / SECTION, 29)
    gx, gy = M + 18, H - M - 82          # top-left corner
    X = lambda q: gx + (q - c0) * u
    Y = lambda r: gy - (r - r0) * u
    c.setFont("Helvetica", 9); c.setFillColor(SOFT)
    for q in range(nc):
        c.drawCentredString(gx + (q + 0.5) * u, gy + 5, str(c0 + q + 1))
    for r in range(nr):
        c.drawRightString(gx - 5, gy - (r + 0.5) * u - 3, str(r0 + r + 1))
    base = _fill(m.base)
    c.setFillColor(base); c.setStrokeColor(INK); c.setLineWidth(0.8)
    c.rect(gx, gy - nr * u, nc * u, nr * u, fill=1, stroke=1)
    c.setStrokeColor(_edge(m.base)); c.setLineWidth(0.4)
    for r in range(nr):
        for q in range(nc):
            c.circle(gx + (q + 0.5) * u, gy - (r + 0.5) * u, u * 0.27, fill=0)
    c.saveState()
    clip = c.beginPath(); clip.rect(gx - 1, gy - nr * u - 1, nc * u + 2, nr * u + 2)
    c.clipPath(clip, stroke=0)
    for p in plates:
        x, y, w, h = X(p.col), Y(p.row + p.h), p.w * u, p.h * u
        c.setFillColor(_fill(p.color)); c.setStrokeColor(_edge(p.color)); c.setLineWidth(0.5)
        c.rect(x, y, w, h, fill=1, stroke=0)
        for r, q in p.studs:
            c.circle(X(q) + u / 2, Y(r) - u / 2, u * 0.27, fill=0)
        c.setFont("Helvetica-Bold", 10)
        c.setFillColor(_fill(p.color))
        c.circle(x + w / 2, y + h / 2, u * 0.24, fill=1, stroke=0)
        c.setFillColor(_on(p.color))
        c.drawCentredString(x + w / 2, y + h / 2 - 3.6, codes[p.color])
        c.setStrokeColor(INK if _on(p.color) == black else white); c.setLineWidth(1.1)
        c.rect(x + 0.6, y + 0.6, w - 1.2, h - 1.2, fill=0, stroke=1)
    c.restoreState()

    # picking list
    need = defaultdict(Counter)
    for p in mine:
        need[p.color][p.size] += 1
    y0 = gy - nr * u - 26
    c.setFont("Helvetica-Bold", 12); c.setFillColor(INK); c.drawString(M, y0, "Set out these pieces")
    lines = []
    for col in [x for x in codes if x in need]:
        parts = [f"{n} of {size_name(z)}" for z, n in sorted(need[col].items(), key=lambda t: -t[0][0] * t[0][1])]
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
            if c.stringWidth(t, "Helvetica", size) > colw - 38 and cur:
                out.append(cur); cur = part
            else:
                cur = t
        wrapped.append((col, out + [cur]))
    heights = [12 * (len(t) - 1) + 19 for _, t in wrapped]
    total, half, acc, split = sum(heights), 0, 0, len(wrapped)
    if cols_n == 2:
        for i, hh in enumerate(heights):
            if acc + hh > total / 2 + 8 and i:
                split = i; break
            acc += hh
    shrink = 1.0
    tallest = max(sum(heights[:split]), sum(heights[split:]))
    if tallest > space * 1.18:                   # too long for this page: give it its own
        c.setFont("Helvetica", 11); c.setFillColor(SOFT)
        c.drawString(M, y0 - 20, "This section uses many colors. The list is on the next page.")
        _foot(c, W, "The letter shows the color. The outline shows the piece.")
        c.showPage()
        _heading(c, H, f"Pieces for section {s}")
        y0 = H - M - 34
    elif tallest > space:
        shrink = space / tallest
    for block, x in ((wrapped[:split], M), (wrapped[split:], M + colw)):
        y = y0 - 21
        for col, text in block:
            _swatch(c, x, y - 3, col, codes[col], h=14 * min(1, shrink + 0.1))
            c.setFont("Helvetica", size); c.setFillColor(INK)
            for j, t in enumerate(text):
                c.drawString(x + 27, y + 1 - j * 12 * shrink, t)
            y -= (12 * (len(text) - 1) + 19) * shrink
    if not lines:
        c.setFont("Helvetica", 11); c.setFillColor(SOFT)
        c.drawString(M, y0 - 20, "Nothing to place here: this section stays bare.")
    _foot(c, W, "The letter shows the color. The outline shows the piece.")
    c.showPage()
