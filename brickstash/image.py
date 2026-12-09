"""Turn a photo into a grid of target colors, one per stud."""
import numpy as np
from PIL import Image, ImageEnhance, ImageOps


def srgb_to_lab(rgb):
    """sRGB values 0..1 (last axis = 3) -> CIE Lab, where distance ~ how different two colors look."""
    rgb = np.asarray(rgb, float)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def load_photo(file):
    img = ImageOps.exif_transpose(Image.open(file))
    if img.mode in ("RGBA", "LA", "P"):           # transparent areas become white
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")
    img.thumbnail((1600, 1600))
    return img


def crop_to(img, rows, cols, zoom=1.0, cx=0.5, cy=0.5):
    """Crop to the mosaic's shape. zoom >= 1; cx, cy in 0..1 slide the crop window."""
    w, h = img.size
    scale = min(w / cols, h / rows) / max(zoom, 1.0)
    cw, ch = cols * scale, rows * scale
    x, y = (w - cw) * cx, (h - ch) * cy
    return img.crop((round(x), round(y), round(x + cw), round(y + ch)))


def to_grid(img, rows, cols, brightness=1.0, contrast=1.0, saturation=1.0):
    """Return (rows, cols, 3) sRGB values in 0..1. `img` should already be cropped."""
    img = img.resize((cols, rows), Image.Resampling.LANCZOS, reducing_gap=3.0)
    for enhancer, value in ((ImageEnhance.Brightness, brightness),
                            (ImageEnhance.Contrast, contrast),
                            (ImageEnhance.Color, saturation)):
        if value != 1.0:
            img = enhancer(img).enhance(value)
    return np.asarray(img, float) / 255.0


def fit_lightness(lab, brick_lab, brick_studs, strength):
    """Shift the photo's light/dark balance toward the light/dark balance of the bricks.

    strength 0 = true to the photo, 1 = fully matched to the pile.
    """
    if strength <= 0 or len(brick_lab) == 0:
        return lab
    flat = lab.reshape(-1, 3).copy()
    order = np.argsort(flat[:, 0], kind="stable")
    rank = np.empty(len(flat))
    rank[order] = (np.arange(len(flat)) + 0.5) / len(flat)
    idx = np.argsort(brick_lab[:, 0])
    cum = (np.cumsum(brick_studs[idx]) - brick_studs[idx] / 2) / brick_studs.sum()
    matched = np.interp(rank, cum, brick_lab[idx, 0])
    flat[:, 0] = (1 - strength) * flat[:, 0] + strength * matched
    return flat.reshape(lab.shape)
