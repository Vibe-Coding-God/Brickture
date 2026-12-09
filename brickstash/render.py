"""Pictures of the mosaic."""
import numpy as np
from PIL import Image, ImageDraw

from .catalog import rgb


def edge_color(color):
    r, g, b = color
    return tuple(int(v * 0.70) for v in color) if r + g + b > 150 else tuple(v + 55 for v in color)


def draw(mosaic, plates=None, scale=12, detail=True):
    plates = mosaic.plates if plates is None else plates
    R, C = mosaic.shape
    z = scale
    img = Image.new("RGB", (C * z, R * z), rgb(mosaic.base))
    d = ImageDraw.Draw(img)
    if detail:
        e = edge_color(rgb(mosaic.base))
        q = z * 0.28
        for r in range(R):
            for c in range(C):
                x, y = c * z + z / 2, r * z + z / 2
                d.ellipse([x - q, y - q, x + q, y + q], outline=e)
    for p in plates:
        col = rgb(p.color)
        e = edge_color(col)
        box = [p.col * z, p.row * z, (p.col + p.w) * z - 1, (p.row + p.h) * z - 1]
        d.rectangle(box, fill=col, outline=e if detail else None)
        if detail:
            q = z * 0.28
            for r, c in p.studs:
                x, y = c * z + z / 2, r * z + z / 2
                d.ellipse([x - q, y - q, x + q, y + q], outline=e)
    return img


def target_image(mosaic, scale=12):
    a = np.round(np.clip(mosaic.target, 0, 1) * 255).astype(np.uint8)
    R, C = mosaic.shape
    return Image.fromarray(a).resize((C * scale, R * scale), Image.Resampling.NEAREST)
