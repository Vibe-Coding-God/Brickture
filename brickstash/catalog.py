"""Plate sizes and colors the program knows about.

To add a color or a size, add a line here. Nothing else needs to change.
Color values are on-screen approximations of the real plastic. If your bricks
look different, edit the hex codes: the solver matches against these values.
"""

# (short side, long side) in studs -> common design number of the plain plate
SIZES = {
    (1, 1): "3024", (1, 2): "3023", (1, 3): "3623", (1, 4): "3710",
    (1, 6): "3666", (1, 8): "3460", (2, 2): "3022", (2, 3): "3021",
    (2, 4): "3020", (2, 6): "3795", (2, 8): "3034", (4, 4): "3031",
}

# name -> (hex, Rebrickable color id)
COLORS = {
    "Black": ("05131D", 0), "Dark Bluish Gray": ("6C6E68", 72),
    "Light Bluish Gray": ("A0A5A9", 71), "White": ("FFFFFF", 15),
    "Red": ("C91A09", 4), "Dark Red": ("720E0F", 320),
    "Orange": ("FE8A18", 25), "Dark Orange": ("A95500", 484),
    "Yellow": ("F2CD37", 14), "Bright Light Orange": ("F8BB3D", 191),
    "Bright Light Yellow": ("FFF03A", 226), "Tan": ("E4CD9E", 19),
    "Dark Tan": ("958A73", 28), "Light Nougat": ("F6D7B3", 78),
    "Nougat": ("D09168", 92), "Medium Nougat": ("AA7D55", 84),
    "Reddish Brown": ("582A12", 70), "Dark Brown": ("352100", 308),
    "Lime": ("BBE90B", 27), "Bright Green": ("4B9F4A", 10),
    "Green": ("237841", 2), "Dark Green": ("184632", 288),
    "Olive Green": ("9B9A5A", 326), "Sand Green": ("A0BCAC", 378),
    "Blue": ("0055BF", 1), "Dark Blue": ("0A3463", 272),
    "Medium Blue": ("5A93DB", 73), "Bright Light Blue": ("9FC3E9", 212),
    "Sand Blue": ("6074A1", 379), "Dark Azure": ("078BC9", 321),
    "Medium Azure": ("36AEBF", 322), "Dark Turquoise": ("008F9B", 3),
    "Light Aqua": ("ADC3C0", 323), "Dark Purple": ("3F3691", 85),
    "Medium Lavender": ("AC78BA", 30), "Lavender": ("E1D5ED", 31),
    "Magenta": ("923978", 26), "Dark Pink": ("C870A0", 5),
    "Bright Pink": ("E4ADC8", 29),
}

SECTION = 16  # studs per side of one guide page


def size_name(size):
    return f"{size[0]}x{size[1]}"


def rgb(color):
    h = COLORS[color][0]
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
