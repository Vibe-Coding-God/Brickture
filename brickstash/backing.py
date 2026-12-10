"""What holds the baseplates together when the picture's own plates don't.

    wood      a wood or foam board behind; no extra LEGO pieces; works with any baseplates
    behind    back plates: LEGO plates behind the joins (see backs.py); needs baseplates with tubes
              underneath. They can also keep some empty studs around the picture, for a border.
"""
from collections import Counter, namedtuple
from dataclasses import dataclass, field
from fractions import Fraction
import csv
import io

from . import backs
from .catalog import MORE_SIZES, SIZES, size_name
from .lang import tr

KINDS = ("wood", "behind")
STUD = 8.0          # millimeters

Part = namedtuple("Part", "size number need have get")


def kind_name(kind):
    return tr("Wood or foam board", "木板或泡沫板") if kind == "wood" else tr("LEGO plates behind", "背面加乐高薄板")


def part_name(size):
    return tr(f"Plate {size_name(size)}", f"薄板 {size_name(size)}")


def to_get(p):
    """How many back plates are still missing."""
    return sum(x.get for x in p.parts)


def summary(p):
    """One line: what it is and how many plates to get."""
    if p.kind == "wood":
        return kind_name("wood") + tr(", no extra LEGO pieces", "，不需要额外的乐高积木")
    n, get = len(p.plates), to_get(p)
    return kind_name("behind") + tr(f", {n} back plate{'' if n == 1 else 's'}", f"，共 {n} 块背板薄板") + (
        tr(f" ({get} to get)", f"（还缺 {get} 块）") if get else "") + (
        tr(f", {p.space} stud{'' if p.space == 1 else 's'} of border space", f"，四周留 {p.space} 个凸点的边框空间") if p.space else "")


@dataclass
class Plan:
    kind: str
    R: int                          # the board, in studs
    C: int
    space: int = 0                  # studs of border space all around
    plates: list = field(default_factory=list)     # boards.Base: the back plates. Rows and columns
                                    # count from the board's top left stud, so they can be negative.
    parts: list = field(default_factory=list)

    @property
    def outer(self):
        """Finished size in studs (rows, columns)."""
        return self.R + 2 * self.space, self.C + 2 * self.space


def plan(m):
    """Work out the backing for a mosaic."""
    R, C = m.shape
    if m.backing == "wood":
        return Plan("wood", R, C)
    if m.behind is None:                     # saved before back plates were planned ahead
        found = backs.fit([m.layout], R, C, m.backs)
        if not found.plates:
            return Plan("wood", R, C)
        m.behind, m.space = found.plates, found.space
    p = Plan("behind", R, C, m.space, m.behind)
    need = Counter(tuple(sorted((b.h, b.w))) for b in p.plates)
    for size, n in sorted(need.items(), key=lambda t: (-t[0][0] * t[0][1], t[0])):
        have = min(n, m.backs.get(size, 0))
        p.parts.append(Part(size, {**SIZES, **MORE_SIZES}.get(size, ""), n, have, n - have))
    return p


def shopping_csv(p):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["piece", "design_number", "needed", "you_have", "to_get"])
    for x in p.parts:
        w.writerow([f"Plate {size_name(x.size)}", x.number, x.need, x.have, x.get])
    return out.getvalue()


# ---- sizes in words
def cm(studs):
    return f"{studs * STUD / 10:g} cm"


def inches(mm):
    """To the nearest sixteenth, such as 15 1/8 in."""
    f = Fraction(round(mm / 25.4 * 16), 16)
    whole, part = divmod(f, 1)
    return (f"{int(whole)} {part}" if whole and part else f"{part}" if part else f"{int(whole)}") + " in"


def size_words(rows, cols):
    return tr(f"{cm(cols)} wide x {cm(rows)} tall ({inches(cols * STUD)} x {inches(rows * STUD)})",
              f"宽 {cm(cols)} x 高 {cm(rows)}（{inches(cols * STUD)} x {inches(rows * STUD)}）")


def join_marks(m):
    """Where the joins are, in studs from the left and from the top."""
    R, C = m.shape
    layout = m.layout or []
    return (sorted({b.col for b in layout} - {0}), sorted({b.row for b in layout} - {0}))


def steps(m, p):
    """How to make it: a list of sentences."""
    R, C = m.shape
    n = len(m.layout or [1])
    big = max(R, C) > 48
    if p.kind == "wood":
        across, down = join_marks(m)
        thick = tr("plywood or MDF of about 6 to 9 mm, because a board this size bends easily",
                   "约 6 至 9 毫米厚的胶合板或密度板，因为这么大的板容易弯") if big else \
            tr("5 mm foam board, or plywood or MDF of about 4 to 6 mm", "5 毫米泡沫板，或约 4 至 6 毫米厚的胶合板或密度板")
        out = [tr(f"Cut a board {size_words(R, C)}. Use {thick}. If you will add a frame later, check its opening first.",
                  f"裁一块板：{size_words(R, C)}。使用{thick}。如果之后要装画框，请先确认画框的内口尺寸。")]
        lines = []
        if across:
            lines.append(tr("upright lines " + ", ".join(cm(x) for x in across) + " from the left",
                            "竖线距左边 " + "、".join(cm(x) for x in across)))
        if down:
            lines.append(tr("level lines " + ", ".join(cm(x) for x in down) + " from the top",
                            "横线距上边 " + "、".join(cm(x) for x in down)))
        if lines:
            stops = any(b.col < x < b.col + b.w for b in m.layout for x in across) or \
                any(b.row < x < b.row + b.h for b in m.layout for x in down)
            out.append(tr("Draw a line where each join goes: " + "; ".join(lines) + "." + (
                " Some lines stop where a bigger baseplate covers them, as in the drawing." if stops else ""),
                "在每条接缝的位置画线：" + "；".join(lines) + "。" + (
                    "有些线画到较大的底板处就停下，如图所示。" if stops else "")))
        out += [tr("Put double-sided mounting tape on the back of baseplate 1, along all four edges and across "
                   "the middle. Press it on at the top left, on its lines.",
                   "在 1 号底板背面贴双面胶：四边各一条，中间再横贴一条。对准画好的线，贴在左上角。"),
                tr("Stick on the other baseplates in number order. Before each one sticks for good, push two spare "
                   "plates across its joins so the studs line up, then take the spare plates off.",
                   "按编号顺序贴上其他底板。每块贴牢之前，先用两块多余的薄板跨过接缝压一下，让凸点对齐，然后取下薄板。"),
                tr("Build the picture as in the rest of this guide.", "按本指南后面的步骤拼出画面。"),
                tr(f"To frame it, use a picture frame with an opening of {size_words(R, C)} plus about 2 mm each "
                   "way. The mosaic itself is about 1 cm deep, so the frame must be deeper than that plus your "
                   "board. A frame shop can make odd sizes.",
                   f"如需画框，内口尺寸应为{size_words(R, C)}，每个方向再加约 2 毫米。拼画本身约 1 厘米厚，"
                   "画框深度要大于这个厚度加上背板厚度。特殊尺寸可以请裱框店定做。"),
                tr("Or make a frame from wood strip 2 cm wide: two pieces "
                   f"{C * STUD / 10 + 4:g} cm long for top and bottom, and two pieces {R * STUD / 10:g} cm long "
                   "for the sides.",
                   f"也可以用 2 厘米宽的木条自制画框：上下两条各长 {C * STUD / 10 + 4:g} 厘米，"
                   f"左右两条各长 {R * STUD / 10:g} 厘米。")]
        return out
    out = [tr("Get the back plates in the list. Any colors will do" + (
                ", except that plates in the border space show unless you build over them." if p.space else "."),
              "准备好清单里的背板薄板，什么颜色都可以" + (
                "；但边框空间里的薄板会露在外面，除非你在上面搭边框。" if p.space else "。")),
           tr("Lay them on a table, studs up, as in the drawing. Gaps between them are fine.",
              "把它们凸点朝上摆在桌上，位置如图。薄板之间有空隙没关系。"),
           tr(f"Press the {n} baseplates on top, starting with number 1 at the top left. The blue lines in the drawing show "
              "where they go.", f"从左上角的 1 号开始，把 {n} 块底板压在上面。图中的蓝线就是底板的位置。")]
    if p.space:
        w = p.space
        out += [tr(f"{w} stud{'s' if w > 1 else ''} stay empty on every side. That is the space for your border. It is one plate "
                   "lower than the baseplates, so your border's first layer comes level with the baseplates and the second "
                   "with the picture.",
                   f"每边会空出 {w} 个凸点，这就是留给边框的空间。它比底板低一块薄板的高度，所以边框的第一层与底板一样高，"
                   "第二层与画面一样高。")]
    out += [tr("Turn it over and check that every plate is pressed on. Then build the picture. Where nothing lies behind a "
               "baseplate, slide a spare plate under it while you press.",
               "翻过来检查每块薄板是否压紧，然后开始拼画面。底板后面悬空的地方，按压时在下面垫一块多余的薄板。")]
    if max(p.outer) > 48 or p.space > 4:
        out += [tr("A board this size can bend, and then plates may pop off. Keep it flat, or put a wood board behind it as well.",
                   "这么大的板容易弯曲，薄板可能会弹开。请保持平放，或在背面再加一块木板。")]
    return out
