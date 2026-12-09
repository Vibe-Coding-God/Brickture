"""Command line:  python -m brickstash photo.jpg bricks.csv --width 48 --height 48 -o guide.pdf"""
import argparse
from pathlib import Path

from . import guide, image, inventory
from .catalog import COLORS
from .mosaic import Mosaic


def main():
    ap = argparse.ArgumentParser(prog="brickstash", description="Plan a mosaic from the bricks you own.")
    ap.add_argument("photo")
    ap.add_argument("bricks", help="CSV with columns size,color,count")
    ap.add_argument("--width", type=int, default=48, help="studs")
    ap.add_argument("--height", type=int, default=48, help="studs")
    ap.add_argument("--base", default="Light Bluish Gray", choices=list(COLORS), metavar="COLOR")
    ap.add_argument("--fit", type=float, default=0.0, help="0 = true to the photo, 1 = fit my bricks")
    ap.add_argument("--loud", type=float, default=1.0, help="how strongly to avoid vivid bricks in dull areas")
    ap.add_argument("--seconds", type=float, default=45)
    ap.add_argument("--page", default="letter", choices=["letter", "a4"])
    ap.add_argument("-o", "--out", default="guide.pdf")
    a = ap.parse_args()
    inv, notes = inventory.read_csv(Path(a.bricks).read_text(encoding="utf-8-sig"))
    for n in notes:
        print("Note:", n)
    img = image.crop_to(image.load_photo(a.photo), a.height, a.width)
    m = Mosaic(image.to_grid(img, a.height, a.width), inv, a.base, a.fit, loud=a.loud).solve(a.seconds, log=print)
    Path(a.out).write_bytes(guide.build_pdf(m, Path(a.photo).stem.replace("_", " ").capitalize(), a.page))
    print(f"Wrote {a.out}: {len(m.plates)} pieces, {m.bare()} bare studs" +
          ("" if m.gap is None else f", within {m.gap:.1%} of the best possible"))


if __name__ == "__main__":
    main()
