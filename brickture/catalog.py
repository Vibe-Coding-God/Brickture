"""Plate sizes and LEGO colors.

Each color is stored under its common hobby name (the BrickLink name), because those are unique,
but is shown with LEGO's own name and number. LEGO's and the hobby's names often disagree:
LEGO's "Dark Green" (28) is the hobby's "Green", and the hobby's "Dark Green" is LEGO's
"Earth Green" (141). The number is what settles it.

Sources: official names and numbers from the LDraw color table and Brickset. "parts" is how many
different parts Brickset lists in that color, used only to sort common colors first (it is a
guess where Brickset's page could not be read). Hex values are on-screen approximations. If your
bricks look different, edit them: the optimizer matches against these values.
"""
from collections import namedtuple

import numpy as np

from .lang import tr

# Plate sizes shown at first: (short side, long side) in studs -> common design number.
# People can add any other size in the app.
SIZES = {
    (1, 1): "3024", (1, 2): "3023", (1, 3): "3623", (1, 4): "3710",
    (1, 6): "3666", (1, 8): "3460", (2, 2): "3022", (2, 3): "3021",
    (2, 4): "3020", (2, 6): "3795", (2, 8): "3034", (4, 4): "3031",
}
# Other plates LEGO makes, so that Rebrickable lists are read in full.
MORE_SIZES = {
    (1, 5): "78329", (1, 10): "4477", (1, 12): "60479", (2, 10): "3832", (2, 12): "2445",
    (2, 14): "91988", (2, 16): "4282", (3, 3): "11212", (4, 6): "3032", (4, 8): "3035",
    (4, 10): "3030", (4, 12): "3029", (6, 6): "3958", (6, 8): "3036", (6, 10): "3033",
    (6, 12): "3028", (6, 14): "3456", (6, 16): "3027", (6, 24): "3026", (8, 8): "41539",
    (8, 16): "92438", (16, 16): "91405",
}

ColorInfo = namedtuple("ColorInfo", "hex lego lego_name group parts retired rebrickable")

# common name | LEGO number | LEGO name | hex | parts | Rebrickable id (blank = unknown) | r = retired
_TABLE = {
    "Black, gray and white": """
Black|26|Black|05131D|8217|0|
White|1|White|FFFFFF|7000|15|
Light Bluish Gray|194|Medium Stone Grey|A0A5A9|3491|71|
Dark Bluish Gray|199|Dark Stone Grey|6C6E68|2876|72|
Light Gray|2|Grey|9BA19D|430|7|r
Dark Gray|27|Dark Grey|6D6E5C|416|8|r
Very Light Bluish Gray|208|Light Stone Grey|E6E3E0|20|151|r
Very Light Gray|103|Light Grey|BCB4A5|4|503|r""",
    "Red": """
Red|21|Bright Red|C91A09|4970|4|
Dark Red|154|Dark Red|720E0F|1334|320|
Coral|353|Vibrant Coral|FF698F|265|1050|
Sand Red|153|Sand Red|D67572|10|335|r
Salmon|101|Medium Red|F2705E|8|12|r
Rust|216|Rust|B31004|2|216|r""",
    "Orange": """
Orange|106|Bright Orange|FE8A18|1958|25|
Bright Light Orange|191|Flame Yellowish Orange|F8BB3D|1274|191|
Dark Orange|38|Dark Orange|A95500|967|484|
Reddish Orange|402|Reddish Orange|CA4C0B|256||
Medium Orange|105|Bright Yellowish Orange|FFA70B|48|462|r
Earth Orange|12|Light Orange Brown|FA9C1C|8|366|r""",
    "Yellow": """
Yellow|24|Bright Yellow|F2CD37|4484|14|
Bright Light Yellow|226|Cool Yellow|FFF03A|694|226|
Neon Yellow|368|Vibrant Yellow|EDF500|190||
Ochre Yellow|424|Ochre Yellow|DD982E|8||
Light Yellow|3|Light Yellow|FBE696|10|18|r""",
    "Brown, tan and skin tones": """
Tan|5|Brick Yellow|E4CD9E|2381|19|
Reddish Brown|192|Reddish Brown|582A12|2229|70|
Light Nougat|283|Light Nougat|F6D7B3|2068|78|
Medium Nougat|312|Medium Nougat|AA7D55|1289|84|
Dark Tan|138|Sand Yellow|958A73|1213|28|
Dark Brown|308|Dark Brown|352100|811|308|
Nougat|18|Nougat|D09168|388|92|
Medium Brown|370|Medium Brown|755945|54||
Warm Tan|36|Warm Yellowish Orange|F3CF9B|20|68|
Sienna|422|Sienna Brown|915C3C|9||
Umber|423|Umber Brown|543F33|6||
Brown|25|Earth Orange|583927|209|6|r
Light Brown|217|Brown|7C503A|30|86|r
Dark Nougat|128|Dark Nougat|AD6140|2|128|r""",
    "Green": """
Green|28|Dark Green|237841|1670|2|
Lime|119|Bright Yellowish Green|BBE90B|1538|27|
Bright Green|37|Bright Green|4B9F4A|951|10|
Dark Green|141|Earth Green|184632|933|288|
Sand Green|151|Sand Green|A0BCAC|812|378|
Dark Turquoise|107|Bright Bluish Green|008F9B|790|3|
Olive Green|330|Olive Green|9B9A5A|566|326|
Yellowish Green|326|Spring Yellowish Green|DFEEA5|326|158|
Medium Green|29|Medium Green|73DCA1|20|74|r
Aqua|118|Light Bluish Green|B3D7D1|13|118|r
Medium Lime|115|Medium Yellowish Green|C7D23C|10|115|r
Light Turquoise|116|Medium Bluish Green|55A5AF|8|11|r
Light Green|6|Light Green|C2DAB8|3|17|r
Light Lime|120|Light Yellowish Green|D9E4A7|2|120|r""",
    "Blue": """
Blue|23|Bright Blue|0055BF|2746|1|
Dark Blue|140|Earth Blue|0A3463|2027|272|
Medium Azure|322|Medium Azur|36AEBF|994|322|
Dark Azure|321|Dark Azur|078BC9|904|321|
Medium Blue|102|Medium Blue|5A93DB|778|73|
Sand Blue|135|Sand Blue|6074A1|741|379|
Bright Light Blue|212|Light Royal Blue|9FC3E9|642|212|
Light Aqua|323|Aqua|ADC3C0|578|323|
Violet|110|Bright Bluish Violet|4354A3|15|110|r
Sky Blue|232|Dove Blue|7DBFDD|14|232|r
Maersk Blue|11|Pastel Blue|54A9C8|10|313|r
Light Blue|45|Light Blue|B4D2E3|6|9|r
Dark Blue-Violet|196|Dark Royal Blue|2032B0|5|23|r""",
    "Purple and pink": """
Dark Purple|268|Medium Lilac|3F3691|1023|85|
Bright Pink|222|Light Purple|E4ADC8|812|29|
Dark Pink|221|Bright Purple|C870A0|687|5|
Magenta|124|Bright Reddish Violet|923978|640|26|
Medium Lavender|324|Medium Lavender|AC78BA|548|30|
Lavender|325|Lavender|E1D5ED|466|31|
Blue Violet|431|Blue Violet|806AEC|102||
Warm Pink|430|Warm Pink|F6B7BF|36||
Purple|104|Bright Violet|81007B|57|22|r
Pink|9|Light Reddish Violet|FC97AC|12|13|r
Sand Purple|136|Sand Violet|845E84|8|373|r
Light Violet|39|Light Bluish Violet|C9CAE2|5|20|r
Light Pink|223|Light Pink|FECCCF|4|77|r""",
}

COLORS = {}
for _group, _rows in _TABLE.items():
    for _row in _rows.strip().splitlines():
        _name, _num, _lego, _hex, _parts, _reb, _ret = _row.split("|")
        COLORS[_name] = ColorInfo(_hex, int(_num), _lego, _group, int(_parts), _ret == "r",
                                  int(_reb) if _reb else None)
BY_LEGO_NUMBER = {i.lego: n for n, i in COLORS.items()}
GROUPS = list(_TABLE)
BASEPLATE_COLORS = ["Light Bluish Gray", "Green", "White", "Blue", "Tan", "Dark Bluish Gray", "Black"]

# What the app calls each color in Chinese. LEGO's number, shown next to it, is what settles it.
_ZH = """
Black 黑色|White 白色|Light Bluish Gray 浅灰色|Dark Bluish Gray 深灰色|Light Gray 旧浅灰色|Dark Gray 旧深灰色
Very Light Bluish Gray 极浅蓝灰色|Very Light Gray 极浅灰色
Red 红色|Dark Red 深红色|Coral 珊瑚色|Sand Red 沙红色|Salmon 鲑鱼红色|Rust 铁锈色
Orange 橙色|Bright Light Orange 亮浅橙色|Dark Orange 深橙色|Reddish Orange 红橙色|Medium Orange 中橙色|Earth Orange 土橙色
Yellow 黄色|Bright Light Yellow 亮浅黄色|Neon Yellow 荧光黄色|Ochre Yellow 赭黄色|Light Yellow 浅黄色
Tan 米色|Reddish Brown 红棕色|Light Nougat 浅肤色|Medium Nougat 中肤色|Dark Tan 深米色|Dark Brown 深棕色|Nougat 肤色
Medium Brown 中棕色|Warm Tan 暖米色|Sienna 赭棕色|Umber 焦茶色|Brown 旧棕色|Light Brown 浅棕色|Dark Nougat 深肤色
Green 绿色|Lime 青柠色|Bright Green 亮绿色|Dark Green 深绿色|Sand Green 沙绿色|Dark Turquoise 深松石色|Olive Green 橄榄绿色
Yellowish Green 黄绿色|Medium Green 中绿色|Aqua 水绿色|Medium Lime 中青柠色|Light Turquoise 浅松石色|Light Green 浅绿色|Light Lime 浅青柠色
Blue 蓝色|Dark Blue 深蓝色|Medium Azure 中天蓝色|Dark Azure 深天蓝色|Medium Blue 中蓝色|Sand Blue 沙蓝色|Bright Light Blue 亮浅蓝色
Light Aqua 浅水蓝色|Violet 紫罗兰色|Sky Blue 天空蓝色|Maersk Blue 马士基蓝色|Light Blue 浅蓝色|Dark Blue-Violet 深蓝紫色
Dark Purple 深紫色|Bright Pink 亮粉色|Dark Pink 深粉色|Magenta 品红色|Medium Lavender 中薰衣草色|Lavender 薰衣草色|Blue Violet 蓝紫色
Warm Pink 暖粉色|Purple 紫色|Pink 粉色|Sand Purple 沙紫色|Light Violet 浅紫色|Light Pink 浅粉色
"""
ZH = dict(t.rsplit(" ", 1) for line in _ZH.strip().splitlines() for t in line.split("|"))
GROUPS_ZH = dict(zip(GROUPS, ["黑、灰、白", "红色系", "橙色系", "黄色系", "棕色、米色、肤色", "绿色系", "蓝色系", "紫色、粉色"]))

PAGE = 16       # most studs per side on one page of the guide
MAX_SIDE = 64   # largest picture, in studs per side


def size_name(size):
    return f"{size[0]}x{size[1]}"


def read_size(text):
    """'4 x 2' -> (2, 4). None if it is not a size of 1 to MAX_SIDE studs."""
    try:
        a, b = sorted(int(v) for v in text.lower().replace("\u00d7", "x").replace(" ", "").split("x"))
    except ValueError:
        return None
    return (a, b) if 1 <= a and b <= MAX_SIDE else None


def rgb(color):
    h = COLORS[color].hex
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def label(color, both=True):
    """'Bright Red 21 (Red)': LEGO's name and number, then the common name if it differs."""
    i = COLORS[color]
    name = tr(i.lego_name, ZH[color])
    return f"{name} {i.lego}" + (f" ({color})" if both and color != name else "")


def group_name(group):
    return tr(group, GROUPS_ZH[group])


def _lookalikes(a, b):
    from .image import srgb_to_lab
    x, y = srgb_to_lab(np.array([rgb(a), rgb(b)]) / 255)
    return float(np.linalg.norm(x - y)) < 22


def group_colors(group, retired=False):
    """Colors of a group, most common first. If two look-alikes would touch, one of the next
    two colors goes between them when there is one."""
    left = sorted((c for c, i in COLORS.items() if i.group == group and not i.retired),
                  key=lambda c: -COLORS[c].parts)
    out = []
    while left:
        pick = next((c for c in left[:3] if not out or not _lookalikes(out[-1], c)), left[0])
        left.remove(pick)
        out.append(pick)
    if retired:
        out += sorted((c for c, i in COLORS.items() if i.group == group and i.retired),
                      key=lambda c: -COLORS[c].parts)
    return out
