"""Command line:  python -m brickstash photo.jpg bricks.csv --width 48 --height 48 -o guide.pdf"""
import argparse
from pathlib import Path

from . import backs, boards, guide, image, inventory, lang
from .backing import KINDS
from .catalog import COLORS, read_size
from .links import LEVELS, describe
from .mosaic import Mosaic


def main():
    ap = argparse.ArgumentParser(prog="brickstash", description="Plan a mosaic from the bricks you own.")
    ap.add_argument("photo")
    ap.add_argument("bricks", help="CSV with columns size,color,count")
    ap.add_argument("--width", type=int, default=48, help="studs")
    ap.add_argument("--height", type=int, default=48, help="studs")
    ap.add_argument("--base", default="Light Bluish Gray", choices=list(COLORS), metavar="COLOR",
                    help="baseplate color, if the CSV lists no baseplates")
    ap.add_argument("--fit", type=float, default=0.0, help="0 = true to the photo, 1 = fit my bricks")
    ap.add_argument("--loud", type=float, default=1.0, help="how strongly to avoid vivid bricks in dull areas")
    ap.add_argument("--strength", default="firm", choices=["board", *LEVELS],
                    help="how firmly plates hold several baseplates together; 'board' = a backing board does")
    ap.add_argument("--backing", default="wood", choices=list(KINDS), help="with --strength board: what goes behind")
    ap.add_argument("--back-plates", default="", metavar="SIZE:COUNT,...",
                    help="with --backing behind: back plates you have, such as 2x4:12,4x4:4")
    ap.add_argument("--space", type=int, default=0, metavar="STUDS",
                    help="with --backing behind: empty studs to keep around the picture for a border")
    ap.add_argument("--seconds", type=float, default=45)
    ap.add_argument("--page", default="letter", choices=["letter", "a4"])
    ap.add_argument("--lang", default="en", choices=list(lang.LANGUAGES), help="language of the guide")
    ap.add_argument("-o", "--out", default="guide.pdf")
    a = ap.parse_args()
    lang.use(a.lang)
    inv, bases, notes = inventory.read_csv(Path(a.bricks).read_text(encoding="utf-8-sig"))
    for n in notes:
        print("Note:", n)
    img = image.crop_to(image.load_photo(a.photo), a.height, a.width)
    layout, own, found = None, {}, None
    if bases and a.strength == "board" and a.backing == "behind":
        for item in filter(None, a.back_plates.split(",")):
            size, _, count = item.partition(":")
            if not read_size(size) or not count.strip().isdigit():
                ap.error(f"--back-plates: '{item}' should look like 2x4:12")
            own[read_size(size)] = int(count)
        layout = boards.tile(bases, a.height, a.width)
        if layout and len(layout) > 1:
            found = backs.fit(boards.ways(bases, a.height, a.width, layout), a.height, a.width, own, a.space)
            layout = found.layout
            print(f"Back plates: {found.status}" + "".join(f", {n} more of {w}x{v}" for (w, v), n in found.buy.items()))
            if found.space < a.space:
                print(f"Border space: {found.space} of {a.space} studs")
    m = Mosaic(image.to_grid(img, a.height, a.width), inv, a.base, a.fit, loud=a.loud,
               stock=bases, layout=layout, backing=a.backing, backs=own,
               behind=found.plates if found else None, space=found.space if found else 0, hold="board" if a.strength == "board" else "plates",
               **dict(zip(("every", "keep"), LEVELS.get(a.strength, (None, 1))))).solve(a.seconds, log=print)
    Path(a.out).write_bytes(guide.build_pdf(m, Path(a.photo).stem.replace("_", " ").capitalize(), a.page))
    print(f"Wrote {a.out}: {len(m.plates)} pieces, {m.bare()} bare studs" +
          ("" if m.gap is None else f", within {m.gap:.1%} of the best possible"))
    if m.by_plates:
        print(f"Connection ({a.strength}): {m.verdict}. {describe(m.every, m.keep) if m.verdict == 'ok' else ''}")


if __name__ == "__main__":
    main()
