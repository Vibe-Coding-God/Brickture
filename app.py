"""Brickture web app.  Start it with:  uv run streamlit run app.py

Five steps, one at a time: photo, pieces, size, make, build. Widgets that are not on the current
step lose their values in Streamlit, so every setting lives in DEFAULTS and is kept by `init`.
"""
from collections import Counter
from dataclasses import replace
import hashlib
import html
import io
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st
from streamlit import runtime
from streamlit.runtime.scriptrunner import get_script_run_ctx

from brickture import (backing, backs, boards, fixes, guide, image, inventory, lang, links, piles, preview, render,
                        style, timing, widgets)
from brickture.catalog import (COLORS, GROUPS, MAX_SIDE, MORE_SIZES, SIZES, group_colors, group_name, label,
                                read_size, size_name)
from brickture.lang import tr
from brickture.mosaic import BARE, Mosaic

HERE = Path(__file__).parent
ICONS = dict(zip(GROUPS, "⚫🔴🟠🟡🟤🟢🔵🟣"))
BACK_SIZES = [(2, 4), (2, 6), (2, 8), (4, 4), (4, 6), (4, 8), (6, 6), (6, 8)]
CLOSED = 300                                    # a search ends this many seconds after its page was closed
FIT = {"off": 0.0, "some": 0.5, "full": 1.0}
S = st.session_state

st.set_page_config(page_title="Brickture", page_icon="🧱", layout="wide")
style.apply()

# settings that belong to a widget, with what they start at
DEFAULTS = {
    "source": "set", "which_set": None, "random_n": piles.SIZES_OF_PILE["M"][2], "retired": False,
    "see_numbers": False, "have_bases": "mine", "customize": False, "board_choice": 0,
    "pic_w": 32, "pic_h": 32, "br": 1.0, "co": 1.0, "sa": 1.0, "loud": 1.0,
    "join": "plates", "level": "firm", "my_every": 6, "my_loose": 2, "under": "tubes", "space_on": False, "space": 2,
    "bare": "cover", "early": True, "paper": "letter"}
# the rest of what has to be remembered
OTHER = {"step": 1, "photo": None, "pile": {}, "start_pile": {}, "bases": [], "version": 0, "notes": [],
         "loaded": None, "before": None, "crop": None, "crop_hand": None, "crop_no": 0, "match": "off", "base_any": "Light Bluish Gray",
         "result": None, "job": None, "job_error": None, "build_no": 0, "pdf": None, "time_mine": None,
         "title": "", "backs": {}, "search_back": None, "pic_for": None, "table_key": 0, "bases_key": 0,
         "adding": False, "made_from": None}

# what can be chosen, for the settings that are a choice
CHOICES = {
    "source": ("set", "type", "file", "random"), "which_set": (None, *piles.SETS, "sample"), "have_bases": ("mine", "any"),
    "board_choice": range(100), "join": ("plates", "wood", "behind"), "level": (*links.LEVELS, "custom"),
    "under": ("tubes", "flat"), "bare": tuple(BARE), "paper": ("letter", "A4"), "lang": tuple(lang.LANGUAGES),
    "base_kind": ("16 x 16", "32 x 32", "48 x 48", "other"), "preset": (None, *piles.SIZES_OF_PILE)}


# ---------------------------------------------------------------- remembering things
def init():
    if "lang" not in S:
        S.lang = "zh" if (st.context.locale or "").lower().startswith("zh") else "en"
        S.paper = "letter" if (st.context.locale or "en-US").endswith(("US", "CA")) else "A4"
    S.setdefault("sizes", names_of(SIZES))
    S.setdefault("back_sizes", names_of(BACK_SIZES))
    for k, v in {**DEFAULTS, **OTHER}.items():
        S.setdefault(k, v.copy() if isinstance(v, (dict, list)) else v)
    for k in [*DEFAULTS, "sizes", "back_sizes", "lang"]:     # setting a value again keeps it while its widget is hidden
        S[k] = S[k]
    mend()
    lang.use(S.lang)


def spoken(words):
    """Streamlit may ask for the words on a choice later, from a place that doesn't know the reader's
    language. This remembers it."""
    code = S.lang

    def say(choice):
        was = lang.current()
        lang.use(code)
        try:
            return words(choice)
        finally:
            lang.use(was)
    return say


def mend():
    """If a choice and the language are clicked at nearly the same time, Streamlit can give the words on
    the button instead of the choice itself. Then go back to the choice before."""
    good = S.setdefault("good", {})
    for k, choices in CHOICES.items():
        if k in S and S[k] not in choices:
            S[k] = good.get(k, {**DEFAULTS, "base_kind": "32 x 32"}.get(k))
        elif k in S:
            good[k] = S[k]


def names_of(sizes):
    return [size_name(s) for s in sorted(s for s in sizes if s)]


def go(n):
    S.step, S.adding, S.job_error = n, False, None


def and_list(words):
    """'a, b and c', in the reader's language."""
    *most, last = words
    return tr(", ", "、").join(most) + tr(" and ", "和") + last if most else last


# ---------------------------------------------------------------- filling in bricks and photos (callbacks)
def load_pieces(inv, bases, loaded, notes=()):
    """Replace the bricks and baseplates. The old ones can be brought back."""
    S.before = (dict(S.pile), list(S.bases), S.have_bases, S.loaded) if S.pile or S.bases else None
    put_pieces(inv, bases, "mine" if bases else S.have_bases, loaded)
    S.notes = list(notes)


def put_pieces(inv, bases, have, loaded):
    S.pile = S.start_pile = dict(inv)
    S.version += 1                             # makes the tables start fresh
    S.sizes = names_of({read_size(t) for t in S.sizes} | set(SIZES) | {k[0] for k in inv})
    if bases:
        S.bases = list(bases)
    S.have_bases, S.loaded, S.notes = have, loaded, []
    S.which_set = loaded[1] if loaded and loaded[0] == "set" else None
    S.bases_key += 1


def undo_pieces():
    inv, bases, have, loaded = S.before
    S.bases = []
    put_pieces(inv, bases, have, loaded)
    S.before = None


def set_pieces(which):
    """The plates and baseplates of a set or of the sample pile."""
    if which == "sample":
        inv, bases, _ = inventory.read_csv((HERE / "sample_bricks.csv").read_text(encoding="utf-8"))
        return inv, bases
    return piles.set_contents(which)


def use_set():
    if S.which_set in CHOICES["which_set"][1:]:
        load_pieces(*set_pieces(S.which_set), ("set", S.which_set))


def use_random():
    load_pieces(*piles.random_pile(S.random_n), ("random", S.random_n))


def use_file():
    lang.use(S.lang)
    f = S.csv_file
    if f is None:
        return
    try:
        inv, bases, notes = inventory.read_csv(f.getvalue().decode("utf-8-sig"))
    except (inventory.InventoryError, UnicodeDecodeError) as e:
        why = str(e) if isinstance(e, inventory.InventoryError) else ""
        S.notes = [tr("Could not read that file. ", "无法读取这个文件。") + why]
        return
    load_pieces(inv, bases, ("file", f.name), notes)


def set_photo(data, name):
    S.photo = {"data": data, "name": name, "id": hashlib.md5(data).hexdigest()}


def use_photo():
    f = S.photo_file
    if f is not None:
        set_photo(f.getvalue(), Path(f.name).stem.replace("_", " ").capitalize())


def try_example():
    lang.use(S.lang)
    set_photo((HERE / "sample_photo.jpg").read_bytes(), tr("Sample mosaic", "示例拼画"))
    load_pieces(*set_pieces("sample"), ("set", "sample"))
    S.customize, S.match = False, "off"
    go(3)


def open_build():
    lang.use(S.lang)
    f = S.build_file
    if f is None:
        return
    try:
        S.result = Mosaic.loads(f.getvalue().decode())
    except (ValueError, UnicodeDecodeError) as e:
        S.job_error = tr("That file could not be read.", "无法读取这个文件。") if isinstance(e, UnicodeDecodeError) else str(e)
        return
    end_job()
    S.title, S.pdf, S.build_no, S.made_from = f.name.removesuffix(".json"), None, S.build_no + 1, None
    go(5)


def end_job():
    """Stop the search and don't use what it found."""
    if S.job is not None:
        S.job["stop"].set()
        S.job = None


def start_over():
    end_job()
    S.photo, S.customize, S.match = None, False, "off"
    go(1)


def change_base(what, box):
    """Set how many of a baseplate there are, or remove it (box is None, or the number is 0)."""
    n = int(S[box] or 0) if box else 0
    S.bases = [s._replace(count=n) if (s.h, s.w, s.color) == what else s for s in S.bases]
    S.bases = [s for s in S.bases if s.count > 0]


# ---------------------------------------------------------------- working things out
def png(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


@st.cache_data(show_spinner=False)
def board_options(stock, aspect, studs):
    return boards.options([boards.Stock(*s) for s in stock], aspect, studs)


@st.cache_data(show_spinner=False)
def advise(stock, aspect, studs):
    return boards.recommend([boards.Stock(*s) for s in stock], aspect, studs)


@st.cache_data(show_spinner=False, max_entries=60)
def check_back(layout, stock, R, C, own, space, seconds):
    """Can these back plates hold the baseplates together? A backs.Fit."""
    stock, layout = [boards.Stock(*s) for s in stock], [boards.Base(*b) for b in layout]
    return backs.fit(boards.ways(stock, R, C, layout), R, C, dict(own), space, seconds)


@st.cache_resource(show_spinner=False)
def slowness():
    return timing.measure_speed()


@st.cache_data(show_spinner=False, max_entries=8)
def photo_from(data):
    return image.load_photo(io.BytesIO(data))


def photo():
    """The photo as an image, or None."""
    if not S.photo:
        return None
    try:
        return photo_from(S.photo["data"])
    except Exception:
        return None


def need_words():
    """What is still missing before a mosaic can be made."""
    return [words for words, there in (
        (tr("a photo", "照片"), photo() is not None), (tr("your plates", "薄板"), S.pile),
        (tr("your baseplates", "底板"), S.have_bases == "any" or S.bases)) if not there]


def make_plan():
    """Everything decided on the size step, worked out from the settings."""
    p = SimpleNamespace(img=photo(), mine=S.have_bases == "mine", advice=None, found=[], R=None, C=None, layout=None,
                        rows=None, cols=None, picture=None, grid=None, box=None, crop=False, join=None, back=None, lock=None)
    p.stock = [s for s in S.bases if s.count > 0] if p.mine else []
    p.studs = inventory.studs(S.pile)
    p.aspect = p.img.width / p.img.height if p.img else 1.0
    key = tuple(tuple(s) for s in p.stock)
    if p.mine and not p.stock:
        return p
    p.advice = advise(key, p.aspect, p.studs)
    if not S.customize:
        if p.advice is None:
            return p
        p.R, p.C, p.layout, p.rows, p.cols = p.advice
    elif p.mine:
        p.found = board_options(key, p.aspect, p.studs)
        if not p.found:
            return p
        if S.board_choice >= len(p.found):
            S.board_choice = 0
        p.R, p.C, p.layout = p.found[S.board_choice]
        set_picture(p)
    else:
        p.R = p.C = MAX_SIDE                           # the board will be just as big as the picture
        set_picture(p)
        p.R, p.C = p.rows, p.cols
    if (p.rows, p.cols) != (p.R, p.C):
        p.picture = ((p.R - p.rows) // 2, (p.C - p.cols) // 2, p.rows, p.cols)
    if p.img:
        p.crop = S.customize                          # the recommended size shows the whole photo
        if p.crop:
            p.box = S.crop["box"]
        take_photo(p)
    p.many = len(p.layout or []) > 1
    p.join = S.join if p.many else None
    p.hold = "plates" if p.join == "plates" else "board"
    if p.layout and not p.many:
        p.lock = p.layout                             # one baseplate it is
    if p.join == "behind" and S.under == "tubes":
        own = tuple(sorted((k, n) for k, n in S.backs.items() if n))
        ask = (tuple(map(tuple, p.layout)), key, p.R, p.C, own, S.space if S.space_on else 0)
        p.ask = ask
        with st.spinner(tr("Checking your back plates…", "正在检查你的背板薄板…")):
            p.back = check_back(*ask, 60.0 if S.search_back == ask else 10.0)
        if p.back.plates:                             # from here on, the joins must not move
            p.layout = p.lock = p.back.layout
    p.every, p.keep = (S.my_every, 1 + S.my_loose) if S.level == "custom" else links.LEVELS[S.level]
    if p.hold != "plates":
        p.every, p.keep = None, 1
    # how long to search
    p.suggested, p.connecting = None, 0
    area = p.rows * p.cols
    if p.hold == "plates" and p.many:
        length = sum(len(j) for j in links.Links(p.layout, p.R, p.C, None, 1).joins.values())
        p.connecting = timing.connecting(area, length, p.every, slowness())
    if S.pile:
        p.suggested = timing.suggest(area, len(S.pile), len({s.color for s in p.stock}) or 1, slowness())
        if p.connecting and any(min(z) >= min(b.h, b.w) and max(z) >= max(b.h, b.w) for b in p.layout for z, _ in S.pile):
            p.connecting += int(0.5 * p.suggested / 5 + 1) * 5       # small baseplates are laid several ways
        p.suggested += p.connecting
    return p


def set_picture(p):
    """The size of a cropped picture: what was asked for, or as large as fits on the board."""
    if not S.photo:
        p.rows, p.cols = p.R, p.C
        return
    if not S.crop or S.crop["photo"] != S.photo["id"]:
        new_crop((0.0, 0.0, 1.0, 1.0))
    p.limits = (p.R, p.C)
    if S.pic_for != (S.photo["id"], p.R, p.C):
        S.pic_for = (S.photo["id"], p.R, p.C)
        largest_picture(p.R, p.C, p.aspect, p.studs)
    S.pic_h, S.pic_w = min(S.pic_h, p.R), min(S.pic_w, p.C)
    p.rows, p.cols = S.pic_h, S.pic_w


def new_crop(box, by_hand=False):
    """Put the crop box somewhere. If the app does it, the box on the page has to move as well."""
    S.crop = {"photo": S.photo["id"], "box": tuple(box)}
    if not by_hand:
        S.crop_no += 1
    S.crop_hand = tuple(box)


def largest_picture(R, C, aspect, studs):
    """Set the picture to the largest size on this board that has the shape of the crop box."""
    _, _, w, h = S.crop["box"]
    S.pic_h, S.pic_w = boards.whole_photo(R, C, aspect * w / h, studs)


def crop_moved(R, C, aspect, studs):
    """The crop box was dragged (callback)."""
    box = widgets.dragged(S.photo["id"], "cropper")
    if not box:
        return
    was = S.crop["box"]
    new_crop(box, by_hand=True)
    if abs(box[2] / box[3] / (was[2] / was[3]) - 1) > 0.02:      # moved or zoomed only: same size
        largest_picture(R, C, aspect, studs)


def picture_typed(aspect):
    """A width or height was typed (callback): give the crop box that shape."""
    hand = S.crop_hand
    new_crop(image.reshape_box(hand, S.pic_w / S.pic_h / aspect))
    S.crop_hand = hand                                 # typing again starts from the same place


def crop_all(R, C, aspect, studs):
    new_crop((0.0, 0.0, 1.0, 1.0))
    largest_picture(R, C, aspect, studs)


def crop_fill(R, C, aspect):
    """The largest crop with the shape of the board."""
    k = C / R / aspect
    w, h = min(1.0, k), min(1.0, 1 / k)
    new_crop(((1 - w) / 2, (1 - h) / 2, w, h))
    S.pic_h, S.pic_w = R, C


def signature():
    """Everything a mosaic is made from, to notice when something has changed since."""
    whole = ("customize", "match", "br", "co", "sa", "loud", "bare", "join", "have_bases")
    some = [S[k] for k in whole]
    if S.customize:
        some += [S.board_choice, S.pic_w, S.pic_h, S.crop and S.crop["box"]]
    if S.join == "plates":
        some += [S.level] + ([S.my_every, S.my_loose] if S.level == "custom" else [])
    if S.join == "behind":
        some += [S.under, sorted(S.backs.items()), S.space_on and S.space]
    return repr((S.photo and S.photo["id"], sorted(S.pile.items()), sorted(S.bases) if S.have_bases == "mine" else S.base_any, some))


def take_photo(p):
    cropped = image.crop_to(p.img, p.rows, p.cols, p.box) if p.crop else p.img
    p.grid = image.to_grid(cropped, p.rows, p.cols, S.br, S.co, S.sa)


def mosaic_from(p, fit=None, layout=None):
    target = np.zeros((p.R, p.C, 3))
    r0, c0 = p.picture[:2] if p.picture else (0, 0)
    target[r0:r0 + p.rows, c0:c0 + p.cols] = p.grid
    back = p.back if p.back and p.back.plates else None
    return Mosaic(target, dict(S.pile), S.base_any, FIT[S.match] if fit is None else fit, BARE[S.bare], S.loud,
                  "free" if p.hold == "plates" else "joins", p.stock, layout=layout or p.lock, hold=p.hold,
                  every=p.every, keep=p.keep, backing="behind" if back else "wood",
                  backs=dict(S.backs) if back else {}, behind=back.plates if back else None,
                  space=back.space if back else 0, picture=p.picture)


@st.cache_data(show_spinner=False)
def to_grow(stock, aspect, studs):
    """The fewest extra baseplates of a kind already owned that make the recommended board bigger:
    (how many, height, width, the new board's rows and columns), or None."""
    now, t0 = advise(stock, aspect, studs), time.time()
    for n in range(1, 5):
        for i, s in enumerate(stock):
            if now is None or time.time() - t0 > 4:
                return None
            more = stock[:i] + ((*s[:3], s[3] + n),) + stock[i + 1:]
            v = advise(more, aspect, studs)
            if v and len(v.layout) > 1 and v.rows * v.cols > 1.1 * now.rows * now.cols:
                return n, s[0], s[1], v.R, v.C
    return None


def must_rejoin(p):
    """The way chosen to join the baseplates can't work."""
    return p.join == "behind" and not (p.back and p.back.plates)


def look(p, fit=None):
    """A quick picture of how it will come out."""
    if not S.pile:
        return render.pixels(p.grid, 8)
    return render.pixels(preview.quick(mosaic_from(p, fit, p.layout)), 8)


def still_open():
    """A function telling whether the page is still open somewhere, so that a search nobody is waiting
    for doesn't keep a shared computer busy. Short breaks in the connection don't count."""
    me, seen = get_script_run_ctx(), [time.time(), 0.0]      # last seen open, last checked

    def check():
        now = time.time()
        if me is not None and now - seen[1] > 5:
            seen[1] = now
            try:
                if runtime.get_instance().is_active_session(me.session_id):
                    seen[0] = now
            except Exception:                        # can't tell, so assume it is
                seen[0] = now
        return now - seen[0] < CLOSED
    return check


def start_job(work, seconds, made_from=None):
    """Run `work(progress, stop)` in the background so the page stays usable."""
    job = {"f": 0.0, "msg": tr("Starting", "正在开始"), "plates": None, "result": None, "error": None,
           "stop": threading.Event(), "t0": time.time(), "seconds": seconds, "done": False,
           "made_from": made_from}
    speak, here = S.lang, still_open()

    def stop():
        return job["stop"].is_set() or not here()

    def progress(f, msg, plates):
        job["f"], job["msg"] = f, msg
        if plates:
            job["plates"] = plates

    def run():
        lang.use(speak)
        try:
            job["result"] = work(progress, stop)
        except ValueError as e:
            job["error"] = str(e)
        except Exception as e:                       # show it rather than hang forever
            job["error"] = tr("Something went wrong: ", "出错了：") + repr(e)
        job["done"] = True
    S.job, S.job_error = job, None
    threading.Thread(target=run, daemon=True).start()


def with_fixes(made, rep, stop):
    """If the plates could not hold the baseplates together, look for suggestions."""
    if made.by_plates and made.verdict != "ok":
        made.fixes = fixes.find(made, fixes.SECONDS, stop, rep)
    return made


def use_result(made):
    S.result, S.pdf, S.build_no = made, None, S.build_no + 1


# ---------------------------------------------------------------- step 1: photo
def step_photo():
    img = photo()
    style.heading(tr("Turn a photo into a mosaic", "把照片变成拼画"),
                  tr("Built from the LEGO plates you already have.", "用你已有的乐高薄板来拼。"))
    with style.card("photo"):
        if S.photo and img is None:
            st.error(tr("That photo could not be opened. Try a JPG or PNG.", "无法打开这张照片，请换一张 JPG 或 PNG。"))
        if img is not None:
            _, mid, _ = st.columns([1, 2, 1])
            mid.image(img, width="stretch" if img.width >= img.height else int(420 * img.width / img.height))
            if min(img.size) < 100:
                st.warning(tr("This photo is very small, so the mosaic may look blurry. A larger copy would be better.",
                              "这张照片很小，拼画可能会模糊。换一张更大的会更好。"))
        st.file_uploader(tr("Use a different photo", "换一张照片") if img else
                         tr("Choose a photo. One clear subject, such as a face or a pet, works best.",
                            "选择一张照片。主体清晰（例如人脸或宠物）的效果最好。"),
                         type=["jpg", "jpeg", "png", "webp"], key="photo_file", on_change=use_photo)
        with st.container(horizontal=True, horizontal_alignment="center"):
            st.button(tr("Try an example", "试试示例"), on_click=try_example,
                      help=tr("Fills in a photo, bricks and baseplates, so you can see how everything works.",
                              "自动填好照片、积木和底板，让你先看看怎么用。"))
            with st.popover(tr("Open a saved build", "打开保存的作品"),
                            help=tr("Continue with a mosaic you saved on the last step.", "继续使用在最后一步保存的拼画。")):
                st.file_uploader(tr("The file from “Save this build” (my_build.json)", "“保存作品”得到的文件 (my_build.json)"), type="json",
                                 key="build_file", on_change=open_build)
    return [] if img else [tr("a photo", "照片")]


# ---------------------------------------------------------------- step 2: pieces
def step_pieces():
    style.heading(tr("What do you have?", "你有哪些积木？"),
                  tr("Your mosaic will use only the bricks and baseplates you list here.", "拼画只会用到你在这里填写的积木和底板。"))
    with style.card("bricks"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader(tr("Bricks", "积木"), anchor=False)
            words()
        st.segmented_control(tr("How to add them", "添加方式"), ["set", "type", "file", "random"], key="source", required=True,
                             label_visibility="collapsed", format_func={
            "set": tr("LEGO set or sample", "乐高套装或示例"), "type": tr("Type them in", "手动填写"),
            "file": tr("Open a list", "打开清单"), "random": tr("Random pile", "随机积木")}.get)
        if S.source == "set":
            st.caption(tr("Click one to load its plates and baseplates.", "点击一种，即可载入它的薄板和底板。"))
            st.radio(tr("Choose one", "选择一种"), [*piles.SETS, "sample"], key="which_set", label_visibility="collapsed", on_change=use_set,
                     format_func=spoken(lambda k: tr("Sample pile", "示例积木") if k == "sample" else piles.set_name(k)),
                     captions=[tr("4,500 plates, all 1x1: 900 each in white, light gray, dark gray, black and yellow. "
                                  "One 48x48 baseplate.", "4,500 块 1x1 薄板：白、浅灰、深灰、黑、黄各 900 块，另有一块 48x48 底板。"),
                               tr("Mixed sizes in 12 colors, with six baseplates.", "12 种颜色、多种尺寸的薄板，另有六块底板。")])
            if S.which_set is not None:
                inv, bases = set_pieces(S.which_set)
                if S.pile != inv or Counter(S.bases) != Counter(bases):
                    st.button(tr("Undo my changes to this set", "恢复套装原来的数量"), on_click=use_set,
                              help=tr("Goes back to exactly what comes in the box.", "恢复为盒子里原有的数量。"))
        elif S.source == "random":
            random_pile()
        elif S.source == "file":
            st.caption(tr("A list you saved here, or a parts list exported from Rebrickable.",
                          "在这里保存过的清单，或从 Rebrickable 导出的零件清单。"))
            st.file_uploader(tr("Brick list (CSV file)", "积木清单（CSV 文件）"), type="csv", key="csv_file", on_change=use_file,
                             help=tr("The first line should be: size,color,count. For example: 2x4,Red,12.",
                                     "第一行应为 size,color,count，例如 2x4,Red,12。"))
        for n in S.notes[:5]:
            st.warning(n)
        if len(S.notes) > 5:
            st.caption(tr(f"and {len(S.notes) - 5} more lines like these.", f"还有 {len(S.notes) - 5} 行类似的问题。"))
        if S.source == "type":
            brick_tables()
        if S.pile:
            pile_summary()
            if S.source != "type" and st.toggle(tr("See or change the numbers", "查看或修改数量"), key="see_numbers"):
                brick_tables()
        elif S.source == "type":
            st.info(tr("No plates yet. Click a cell in a table and type a number.", "还没有薄板。请点击表格中的格子并填写数量。"))
    with style.card("bases"):
        st.subheader(tr("Baseplates", "底板"), anchor=False)
        baseplates()
    return [w for w, there in ((tr("your plates", "薄板"), S.pile),
                               (tr("your baseplates", "底板"), S.have_bases == "any" or S.bases)) if not there]


def words():
    """What the LEGO words mean."""
    with st.popover(tr("LEGO words", "乐高用语")):
        st.markdown(tr("""
**Stud:** one of the round bumps on top.

**Plate:** a flat piece, a third as tall as a brick. A 2x4 plate is 2 studs by 4 studs. They make the picture.

**Baseplate:** the large flat piece that you build on.

**Join:** the line where two baseplates meet.
""", """
**凸点**：积木顶上的小圆柱。

**薄板**：扁平的积木，高度是普通砖的三分之一。2x4 薄板就是 2 个凸点乘 4 个凸点。画面由薄板拼成。

**底板**：垫在最下面的大平板。

**接缝**：两块底板相接的地方。
"""))


def random_pile():
    def preset():
        if S.get("preset") in piles.SIZES_OF_PILE:
            S.random_n = piles.SIZES_OF_PILE[S.preset][2]
            S.preset = None
    st.write(tr("For trying the app out: common sizes and colors, with baseplates to match.",
                "用来试用：常见的尺寸和颜色，并配好底板。"))
    a, b = st.columns([1, 1.3], vertical_alignment="bottom")
    n = a.number_input(tr("How many plates in total", "薄板总数"), piles.LEAST, piles.MOST, key="random_n", step=10)
    b.pills(tr("Or choose a size", "或选择大小"), list(piles.SIZES_OF_PILE), key="preset", on_change=preset,
            format_func=spoken(lambda k: f"{piles.pile_word(k)} ({piles.SIZES_OF_PILE[k][2]})"))
    kind = piles.pile_size(n)
    ranges = ", ".join(f"{piles.pile_word(k)} {lo}–{hi}" for k, (lo, hi, _) in piles.SIZES_OF_PILE.items())
    side = boards.recommend([], 1.0, int(n * piles.STUDS_EACH)).cols
    st.info(tr(f"**{n:,} plates is a {piles.pile_word(kind)} pile ({kind}).** It is enough for a picture of about "
               f"{side} x {side} studs. ({ranges})",
               f"**{n:,} 块薄板属于{piles.pile_word(kind)}份 ({kind})。** 够拼约 {side} x {side} 个凸点的画面。（{ranges}）"))
    again = S.loaded and S.loaded[0] == "random"
    st.button(tr("Generate again", "重新生成") if again else tr("Generate a pile", "生成积木"), on_click=use_random,
              type="primary" if not S.pile else "secondary")


def brick_tables():
    """Tables to type in how many plates there are. Sets S.pile."""
    a, b = st.columns([3, 1], gap="medium", vertical_alignment="bottom")
    picked = a.multiselect(tr("Plate sizes. To add one, type it (such as 3x5) and press Enter.",
                              "薄板尺寸。要添加其他尺寸，请输入（例如 3x5）后按回车。"), names_of({**SIZES, **MORE_SIZES}),
                           key="sizes", accept_new_options=True, placeholder=tr("Type a size, such as 3x5", "输入尺寸，例如 3x5"))
    retired = b.toggle(tr("Show retired colors", "显示停产颜色"), key="retired",
                       help=tr("Colors LEGO no longer makes. Useful for older collections.", "乐高已停产的颜色，适合老收藏。"))
    wrong = [t for t in picked if not read_size(t)]
    if wrong:
        st.warning(tr(f"These are not sizes from 1 to {MAX_SIDE} studs: {', '.join(wrong)}. Write them like 3x5.",
                      f"这些不是 1 至 {MAX_SIDE} 个凸点的尺寸：{'、'.join(wrong)}。请按 3x5 的格式填写。"))
    shown = {read_size(t) for t in picked} - {None}
    kept = {k[0] for k in S.pile} - shown
    if kept:
        st.caption(tr(f"{', '.join(names_of(kept))} stay{'s' if len(kept) == 1 else ''} in the table because you have "
                      "plates of that size. Clear those numbers to remove it.",
                      f"{'、'.join(names_of(kept))} 仍在表中，因为你填了这个尺寸的数量。清空数量后即可移除。"))
    by_name = {n: read_size(n) for n in names_of(shown | kept)}
    st.write(tr("Open a color group and type how many plates you have of each size.",
                "展开一个色系，填写每种尺寸各有多少块。"))
    rows_and_columns = (S.version, retired, tuple(by_name), S.lang)
    if S.get("tables_for") != rows_and_columns:          # rebuild from what is typed so far
        S.tables_for = rows_and_columns
        S.start_pile = dict(S.pile)
        S.table_key += 1
    tables_shown.append(True)
    name_col = tr("LEGO color", "乐高颜色")
    pile = {}
    owned_retired = {k[1] for k in S.start_pile if COLORS[k[1]].retired}
    for g in GROUPS:
        names = [n for n in group_colors(g, True) if retired or not COLORS[n].retired or n in owned_retired]
        with st.expander(group_name(g), icon=ICONS[g], expanded=g == GROUPS[0]):
            df = pd.DataFrame({"": [widgets.swatch(n) for n in names],
                               name_col: [label(n) + (tr(" – retired", " – 停产") if COLORS[n].retired else "") for n in names]})
            for s, size in by_name.items():
                df[s] = pd.array([S.start_pile.get((size, n)) for n in names], dtype="Int64")
            ed = st.data_editor(
                df, key=f"t{S.table_key}-{g}", hide_index=True, width="stretch", disabled=["", name_col], placeholder="",
                column_config={"": st.column_config.ImageColumn("", width=58, pinned=True),
                               name_col: st.column_config.TextColumn(
                                   tr("LEGO color, number (common name)", "乐高颜色和编号（通用英文名）"), width=292, pinned=True),
                               **{s: st.column_config.NumberColumn(s, min_value=0, step=1, width=66) for s in by_name}})
            for s, size in by_name.items():
                for n, v in zip(names, ed[s]):
                    if pd.notna(v) and int(v) > 0:
                        pile[size, n] = int(v)
    S.pile = pile


def pile_summary():
    per = {}
    for (size, n), v in S.pile.items():
        per[n] = per.get(n, 0) + v
    chips = "".join(f'<span><i style="background:#{COLORS[n].hex}"></i>{label(n, False)} <b>{v:,}</b></span>'
                    for n, v in sorted(per.items(), key=lambda t: -t[1]))
    total, studs = sum(per.values()), inventory.studs(S.pile)
    head = tr(f"{total:,} plates, covering {studs:,} studs.", f"共 {total:,} 块薄板，可覆盖 {studs:,} 个凸点。")
    if S.loaded and S.source != "type":
        kind, what = S.loaded
        head = {"set": tr("Sample pile", "示例积木") if what == "sample" else piles.set_name(what) if kind == "set" else "",
                "random": tr("Random pile", "随机积木"), "file": what}[kind] + tr(": ", "：") + head
    with st.container(key="pile"):
        st.html(f'<div class="bs-strong">{html.escape(head)}</div><div class="bs-chips">{chips}</div>')
        with st.container(horizontal=True):
            st.download_button(tr("Save this list", "保存清单"), inventory.write_csv(S.pile, S.bases), "my_bricks.csv",
                               on_click="ignore", help=tr("Downloads a file. Next time, use “Open a list” to load it again.",
                                                          "下载一个文件。下次用“打开清单”就能重新载入。"))
            if S.before:
                st.button(tr("Bring back my earlier pieces", "恢复之前的积木"), on_click=undo_pieces,
                          help=tr("Goes back to the bricks and baseplates you had before the last change.",
                                  "恢复到上次更换之前的积木和底板。"))


def baseplates():
    st.radio(tr("Do you already have baseplates?", "你已经有底板了吗？"), ["mine", "any"], key="have_bases", horizontal=True,
             format_func={"mine": tr("Yes, use mine", "有，用我的"), "any": tr("Not yet, any size will do", "还没有，尺寸不限")}.get)
    if S.have_bases == "any":
        st.caption(tr("We'll choose a size that suits your photo and plates, up to 64 x 64 studs, and plan for one baseplate of that "
                      "size. Pick its color.", "我们会按照片和薄板选择合适的尺寸（最大 64 x 64 个凸点），并按一整块底板来规划。请选择底板颜色。"))
        S.base_any = widgets.color_picker("base_color_any", S.base_any)
        return
    for s in list(S.bases):
        what = (s.h, s.w, s.color)
        box = f"bn{S.bases_key}-{S.version}-{what}"
        x, y, z = st.columns([3.2, 1.1, 1], vertical_alignment="center")
        x.html(f'<div class="bs-base"><i style="background:#{COLORS[s.color].hex}"></i><span><b>{s.h} x {s.w}</b><br>'
               f'<small>{label(s.color)}</small></span></div>')
        y.number_input(tr(f"How many {s.h} x {s.w} {label(s.color)}", f"{s.h} x {s.w} {label(s.color)}的数量"), 0, 999, s.count,
                       key=box, label_visibility="collapsed", on_change=change_base, args=(what, box))
        z.button(tr("Remove", "移除"), key=f"rm-{box}", width="stretch", on_click=change_base, args=(what, None))
    if not S.bases:
        st.caption(tr("None yet. Choose a size, a color and how many, then click Add.", "还没有。请选择尺寸、颜色和数量，然后点击“添加”。"))
    with st.expander(tr("Add baseplates", "添加底板"), expanded=not S.bases or S.adding):
        kind = st.segmented_control(tr("Size in studs", "尺寸（凸点数）"), CHOICES["base_kind"],
                                    default="32 x 32", key="base_kind", required=True,
                                    format_func=spoken(lambda k: tr("Other size", "其他尺寸") if k == "other" else k),
                                    help=tr("Count the round bumps along each side.", "数一数每条边上有多少个凸点。"))
        if kind == "other":
            x, y = st.columns(2)
            bw = x.number_input(tr("Width", "宽"), 1, MAX_SIDE, 16, key="base_w")
            bh = y.number_input(tr("Height", "高"), 1, MAX_SIDE, 32, key="base_h")
        else:
            bh = bw = int(kind.split()[0])
        pick = widgets.color_picker("base_color_mine")
        x, y, _ = st.columns([1, 1, 1.4], vertical_alignment="bottom")
        many = x.number_input(tr("How many", "数量"), 1, 99, 1, key="base_n")
        if y.button(tr("Add", "添加"), width="stretch", type="primary"):
            lo, hi = sorted((int(bh), int(bw)))
            kept = {(s.h, s.w, s.color): s.count for s in S.bases}
            kept[lo, hi, pick] = kept.get((lo, hi, pick), 0) + int(many)
            S.bases = [boards.Stock(*k, n) for k, n in kept.items()]
            S.bases_key += 1
            S.adding = True                            # stay open for the next one
            st.rerun()


# ---------------------------------------------------------------- step 3: size
def step_size(p):
    style.heading(tr("How big should it be?", "要拼多大？"),
                  tr("We suggest the largest size that shows your whole photo.", "我们推荐能显示整张照片的最大尺寸。"))
    missing = need_words()
    if missing:
        with style.card("missing"):
            ask_for(missing)
        return missing
    with style.card("size"):
        a, b = st.columns([1, 1], gap="large", vertical_alignment="top" if S.customize else "center")
        with b:
            sizes_panel(p)
        if p.R is not None:
            with a:
                picture_panel(p)
    if p.R is None:
        return [tr("a size that works", "可用的尺寸")]
    if p.many:
        with style.card("join"):
            join_panel(p)
    elif p.mine:
        with style.card("join"):
            st.subheader(tr("Nothing to join", "不需要固定底板"), anchor=False)
            st.write(one_baseplate(p))
    with style.card("look"):
        match_panel(p)
        with st.expander(tr("Adjust the photo", "调整照片")):
            x, y = st.columns(2, gap="large")
            x.slider(tr("Brightness", "亮度"), 0.5, 1.6, step=0.05, key="br")
            x.slider(tr("Contrast", "对比度"), 0.5, 2.0, step=0.05, key="co",
                     help=tr("Higher makes light parts lighter and dark parts darker.", "越高，亮处越亮、暗处越暗。"))
            y.slider(tr("Color strength", "色彩浓度"), 0.0, 2.0, step=0.05, key="sa",
                     help=tr("0 is black and white. Above 1 makes colors stronger.", "0 为黑白，大于 1 颜色更浓。"))
            y.slider(tr("Avoid bright colors where the photo is dull", "照片暗淡处避免鲜艳颜色"), 0.0, 3.0, step=0.25, key="loud",
                     help=tr("Set to 0 to use bright leftover plates freely.", "设为 0 则可随意使用鲜艳的薄板。"))
    if must_rejoin(p):
        return [tr("another way to join the baseplates", "另一种固定底板的方式")]
    return []


def ask_for(missing):
    """Say what is missing, with a button to the step where it can be added."""
    st.write(tr("First add ", "请先添加") + and_list(missing) + tr(".", "。"))
    n = 1 if photo() is None else 2
    st.button(tr(f"Go to {step_names()[n - 1]}", f"前往“{step_names()[n - 1]}”"), key="go_there", on_click=go, args=(n,), type="primary")


def picture_panel(p):
    """The crop box, if there is one, and how the mosaic will look."""
    if p.crop:
        R, C = p.limits
        st.caption(tr("Drag a side or corner to crop. Drag the middle to move the box.", "拖动边或角来裁剪，拖动中间来移动方框。"))
        widgets.cropper(p.img, S.photo["id"], p.box, S.crop_no, "cropper",
                        lambda: crop_moved(R, C, p.aspect, p.studs))
        with st.container(horizontal=True):
            st.button(tr("Whole photo", "整张照片"), on_click=crop_all, args=(R, C, p.aspect, p.studs),
                      help=tr("Crops nothing. If the shapes differ, part of the board stays bare.",
                              "不裁剪。如果形状不同，底板会有一部分留空。"))
            if p.mine:
                st.button(tr("Fill the board", "铺满底板"), on_click=crop_fill, args=(R, C, p.aspect),
                          help=tr("Crops the photo to the shape of your board, so none of it stays bare.",
                                  "把照片裁成底板的形状，让底板不留空。"))
    st.image(look(p), width=int((300 if p.crop else 430) * p.C / max(p.R, p.C)))
    st.caption(tr("About how it will look with your bricks.", "用你的积木拼出来大致的样子。"),
               help=tr("A quick estimate that treats every plate as 1x1. The finished mosaic is a little blockier.",
                       "这是把每块薄板都当作 1x1 的快速估计，实际拼画会稍显块状。"))


def use_more(p):
    """How to use more of the baseplates there are, as a sentence, or ''."""
    key = tuple(tuple(s) for s in p.stock)
    ways = []
    grow = to_grow(key, p.aspect, p.studs) if p.img else None
    if grow:
        n, h, w, R, C = grow
        ways.append(tr(f"add {n} more {h}x{w} for a {C} x {R} board", f"再加 {n} 块 {h}x{w}，可拼 {C} x {R}"))
    found = [(R, C) for R, C, l in board_options(key, p.aspect, p.studs) if R * C > p.R * p.C]
    if found:
        R, C = found[0]
        ways.append(tr(f"turn on “Customize the size or crop” and choose {C} x {R}", f"打开“自定义尺寸或裁剪”并选择 {C} x {R}"))
    return tr("To use more of them, ", "想多用几块，可以") + tr(", or ", "，或").join(ways) + tr(".", "。") if ways else ""


def one_baseplate(p):
    """Why nothing has to be joined, and how to use more baseplates."""
    own = sum(s.count for s in p.stock)
    if own == 1:
        return tr("You have one baseplate, so there's nothing to join.", "你只有一块底板，所以不需要固定。")
    return tr(f"This size uses 1 of your {own} baseplates, so there's nothing to join. ",
              f"这个尺寸只用你 {own} 块底板中的 1 块，所以不需要固定。") + use_more(p)


def sizes_panel(p):
    if p.mine and p.advice is None:
        st.warning(tr(f"These baseplates can't make a rectangle up to {MAX_SIDE} x {MAX_SIDE} studs. Go back to Pieces and add "
                      "another, or choose “any size will do”.",
                      f"这些底板拼不出 {MAX_SIDE} x {MAX_SIDE} 以内的长方形。请回到“积木”添加底板，或选择“尺寸不限”。"))
        return
    what = tr("Your size", "自定义尺寸") if S.customize else tr("Recommended", "推荐尺寸")
    st.html(f'<div class="bs-size"><b>{what}</b><span>{p.cols} × {p.rows} ' + tr("studs", "凸点") + "</span></div>")
    size_facts(p)
    st.toggle(tr("Customize the size or crop", "自定义尺寸或裁剪"), key="customize",
              help=tr("Crop the photo, choose another board, or type your own size.", "裁剪照片、选择其他底板拼法，或自己填写尺寸。"))
    if not S.customize:
        return
    if p.mine and len(p.found) > 1:
        st.radio(tr("Board", "底板拼法"), range(len(p.found)), key="board_choice",
                 format_func=spoken(lambda i: tr(f"{p.found[i][1]} wide x {p.found[i][0]} tall", f"宽 {p.found[i][1]} x 高 {p.found[i][0]}")),
                 captions=[tr(f"{len(l)} baseplate{'s' if len(l) > 1 else ''}", f"{len(l)} 块底板") for _, _, l in p.found],
                 help=tr("The best rectangles your baseplates can make.", "你的底板能拼出的最佳长方形。"))
    x, y = st.columns(2)
    R, C = p.limits
    x.number_input(tr("Picture width in studs", "画面宽度（凸点数）"), 1, C, key="pic_w", on_change=picture_typed, args=(p.aspect,))
    y.number_input(tr("Picture height in studs", "画面高度（凸点数）"), 1, R, key="pic_h", on_change=picture_typed, args=(p.aspect,))
    st.caption(tr(f"Up to {C} x {R} on this board. To go bigger, add baseplates on the Pieces step.",
                  f"这块底板最大 {C} x {R}。想拼更大，请在“积木”一步添加底板。") if p.mine else
               tr(f"Up to {C} x {R}.", f"最大 {C} x {R}。"))


def size_facts(p):
    good, look_out, note = ":green[:material/check_circle:]", ":orange[:material/error:]", ":gray[:material/info:]"
    cm = f"{p.cols * 0.8:.0f} x {p.rows * 0.8:.0f}"
    kept = p.box[2] * p.box[3] if p.box else 1.0
    facts = [(good, tr("Shows your **whole photo**", "显示**整张照片**") if kept > 0.995 else
              tr(f"Shows **{kept:.0%}** of your photo", f"显示照片的 **{kept:.0%}**")),
             (good, tr(f"About {cm} cm", f"约 {cm} 厘米"))]
    if p.layout:
        used, own = len(p.layout), sum(s.count for s in p.stock)
        facts.append((good, tr("Uses your baseplate", "使用你的底板") if own == 1 else
                      tr(f"Uses all {own} of your baseplates", f"使用你全部 {own} 块底板") if used == own else
                      tr(f"Uses {used} of your {own} baseplates", f"使用你 {own} 块底板中的 {used} 块")))
        if 1 < used < own:
            more = use_more(p)
            if more:
                facts.append((note, more))
    if p.picture:
        facts.append((note, tr(f"Your picture and the {p.C} x {p.R} board have different shapes, so the edges of the board stay **bare**",
                               f"画面与 {p.C} x {p.R} 的底板形状不同，所以底板边缘会**留空**") if
                      abs(p.cols / p.rows / (p.C / p.R) - 1) > 0.03 else
                      tr(f"The {p.C} x {p.R} board is bigger than your picture, so its edges stay **bare**",
                         f"{p.C} x {p.R} 的底板比画面大，所以边缘会**留空**")))
    need = p.rows * p.cols
    ratio = p.studs / need
    if ratio < 1:
        n = -(-(need - p.studs) // 8)
        facts.append((look_out, tr(f"**Not enough plates:** {need - p.studs:,} of {need:,} studs will stay bare. Add plates (about {n} "
                                   "of 2x4) or make the picture smaller.",
                                   f"**薄板不够**：{need:,} 个凸点中有 {need - p.studs:,} 个会留空。请增加薄板（约 {n} 块 2x4），或缩小画面。")))
    elif ratio < 1.1:
        facts.append((look_out, tr("You have **just enough plates**, so colors may be off. More plates give a closer match.",
                                   "薄板**刚好够用**，颜色可能不太准。增加薄板会更接近照片。")))
    else:
        facts.append((good, tr("You have enough plates", "薄板数量足够")))
    if need < 400:
        facts.append((note, tr("This is small, so details may be hard to see. More plates or baseplates allow a larger picture.",
                               "这个尺寸偏小，细节可能看不清。增加薄板或底板可以拼得更大。")))
    with st.container(gap="xsmall"):
        for icon, f in facts:
            st.markdown(f"{icon} {f}")


def match_panel(p):
    """Off, Some and Full, side by side."""
    st.subheader(tr("Match brightness to your bricks", "让照片亮度贴合你的积木"), anchor=False)
    photo_is, bricks_are = preview.brightness(mosaic_from(p, 0.0, p.layout))
    if abs(photo_is - bricks_are) < 6:
        st.write(tr("Your bricks are about as bright as this photo, so **Off** is usually fine. The other two make the "
                    "photo use your dark and light plates more evenly.",
                    "你的积木和这张照片亮度相近，通常选**关闭**即可。另外两种会让照片更均匀地用到深色和浅色薄板。"))
    elif bricks_are < photo_is:
        st.write(tr("Your bricks are **darker** overall than this photo. **Some** or **Full** darkens the photo to suit them, "
                    "which often shows more detail but looks darker than the original. Compare the pictures and pick one.",
                    "你的积木整体比这张照片**暗**。选**适中**或**完全**会把照片调暗来配合积木，细节通常更多，但会比原照片暗。请比较下图后选择。"))
    else:
        st.write(tr("Your bricks are **lighter** overall than this photo. **Some** or **Full** lightens the photo to suit them, "
                    "which often shows more detail but looks lighter than the original. Compare the pictures and pick one.",
                    "你的积木整体比这张照片**亮**。选**适中**或**完全**会把照片调亮来配合积木，细节通常更多，但会比原照片亮。请比较下图后选择。"))
    words = {"off": (tr("Off", "关闭"), tr("True to your photo", "忠于照片")), "some": (tr("Some", "适中"), tr("Halfway", "折中")),
             "full": (tr("Full", "完全"), tr("Fitted to your bricks", "完全贴合积木"))}

    def choose(k):
        S.match = k
    cols = st.columns([1, 1, 1, 1], gap="medium")
    cols[0].image(p.img if not p.crop else image.crop_to(p.img, p.rows, p.cols, p.box), caption=tr("Your photo", "你的照片"),
                  width="stretch" if p.cols / p.rows >= p.C / p.R else max(60, int(250 * p.cols * p.R / p.rows / p.C)))
    for col, (k, (name, what)) in zip(cols[1:], words.items()):
        col.image(look(p, FIT[k]), caption=what, width="stretch")
        col.button(("✓ " if S.match == k else "") + name, key=f"match-{k}", on_click=choose, args=(k,), width="stretch",
                   type="primary" if S.match == k else "secondary")


def join_panel(p):
    n = len(p.layout)
    st.subheader(tr(f"How should your {n} baseplates be joined?", f"怎样把 {n} 块底板固定在一起？"), anchor=False)
    st.radio(tr("Join them", "固定方式"), ["plates", "wood", "behind"], key="join", label_visibility="collapsed", format_func={
        "plates": tr("With the picture itself", "用画面本身"), "wood": tr("With a wood or foam board", "用木板或泡沫板"),
        "behind": tr("With LEGO plates behind", "在背面加乐高薄板")}.get, captions=[
            tr("Color plates lie across the joins and lock the baseplates into one piece. Nothing extra to add.",
               "彩色薄板跨过接缝，把底板锁成一整块。不需要额外的东西。"),
            tr("Stick the baseplates onto a board. Works with any baseplates.", "把底板粘在一块板上，适合任何底板。"),
            tr("Clip back plates across the joins. Only if your baseplates have tubes underneath, like regular plates.",
               "在背面跨接缝扣上背板薄板。仅适用于底面像普通薄板一样有圆管的底板。")])
    if S.join == "plates":
        st.write(tr(f"**Strength: {links.level_word(S.level)}.** ", f"**牢固度：{links.level_word(S.level)}。** ") +
                 links.describe(p.every, p.keep))
        with st.expander(tr("Change the strength", "更改牢固度")):
            x, y = st.columns([1.1, 1], gap="large")
            with x:
                st.segmented_control(tr("How strong?", "要多牢固？"), [*links.LEVELS, "custom"], key="level", required=True,
                                     format_func=spoken(links.level_word),
                                     help=tr("Basic: just holds together. Firm: fine for most mosaics. Strong: for moving or hanging it. "
                                             "Stronger leaves less freedom for colors.",
                                             "基本：刚好连在一起。牢固：适合大多数拼画。很牢固：适合搬动或悬挂。越牢固，颜色的选择余地越小。"))
                if S.level == "custom":
                    st.number_input(tr("Put a plate across each join at least every … studs", "每条接缝至少每隔几个凸点放一块薄板"),
                                    1, 16, key="my_every", help=tr("Smaller is stronger.", "数字越小越牢固。"))
                    st.number_input(tr("Stay in one piece even if this many plates come loose", "松脱几块薄板后仍是一整块"), 0, 9,
                                    key="my_loose", help=tr("Larger is stronger.", "数字越大越牢固。"))
                st.caption(tr(f"Connecting the baseplates adds about {timing.in_words(p.connecting)} to the search. If this "
                              f"strength can't be reached, allow up to {fixes.SECONDS} more seconds to look for ways to fix it.",
                              f"连接底板会让搜索多花约 {timing.in_words(p.connecting)}。如果达不到这个牢固度，最多再用 {fixes.SECONDS} 秒寻找解决办法。"))
            with y:
                st.image(render.connection_diagram(p.every, p.keep), width=370)
                st.caption(tr("Orange plates lie across the join between two baseplates. This example join is 16 studs long.",
                              "橙色薄板跨过两块底板之间的接缝。图中接缝长 16 个凸点。"))
        st.caption(tr("Use baseplates of the same thickness, so that plates lie flat across the joins.",
                      "请使用厚度相同的底板，这样薄板才能平整地跨过接缝。"))
    elif S.join == "wood":
        st.write(tr("The PDF shows how big the board should be, where to stick each baseplate, and how to frame it.",
                    "PDF 会说明板的尺寸、每块底板粘在哪里，以及怎样装框。"))
    else:
        back_panel(p)


def set_back(size):
    S.backs = {**S.backs, size: int(S[f"bk-{size_name(size)}"] or 0)}


def back_panel(p):
    """Everything about back plates."""
    st.radio(tr("What's under your baseplates?", "底板的底面是什么样的？"), ["tubes", "flat"], key="under", horizontal=True,
             format_func={"tubes": tr("Tubes", "有圆管"), "flat": tr("Flat", "平的")}.get,
             help=tr("Turn one over. Hollow tubes, like under a regular plate, can grip other plates. Most thin baseplates are flat.",
                     "翻过来看看。像普通薄板那样有空心圆管的，才能扣住其他薄板。大多数薄的底板底面是平的。"))
    if S.under == "flat":
        st.error(tr("**Impossible:** plates can't clip onto flat baseplates. Choose the picture itself, or a board.",
                    "**不可能**：薄板扣不住底面平的底板。请选择“用画面本身”或“用木板或泡沫板”。"))
        return
    st.write(tr("**Back plates you have**, in any color. Don't count plates that you want in the picture.",
                "**你有多少背板薄板？** 颜色不限。想用在画面里的薄板不要算进来。"))
    sizes = sorted({read_size(t) for t in S.back_sizes} - {None} | {k for k, n in S.backs.items() if n})
    for i in range(0, len(sizes), 8):
        for col, size in zip(st.columns(8), sizes[i:i + 8]):
            col.number_input(size_name(size), 0, 999, S.backs.get(size, 0), key=f"bk-{size_name(size)}", on_change=set_back, args=(size,))
    with st.expander(tr("More sizes", "更多尺寸")):
        st.multiselect(tr("Sizes to show. To add one, type it (such as 2x12) and press Enter.",
                          "要显示的尺寸。要添加其他尺寸，请输入（例如 2x12）后按回车。"), names_of({**SIZES, **MORE_SIZES}), key="back_sizes",
                       accept_new_options=True)
    st.checkbox(tr("Leave space for a border", "留出边框空间"), key="space_on",
                help=tr("Back plates stick out past the baseplates, so you can build any border you like on the empty studs.",
                        "背板薄板会伸出底板外，你可以在空出的凸点上搭任何边框。"))
    if S.space_on:
        x, y = st.columns([1, 2.4], vertical_alignment="bottom")
        x.number_input(tr("Width in studs, on every side", "每边的宽度（凸点数）"), 1, backs.MOST_SPACE, key="space")
        R, C = p.R + 2 * S.space, p.C + 2 * S.space
        y.caption(tr(f"Your {p.C} x {p.R} board becomes {C} x {R} studs, about {C * 0.8:.0f} x {R * 0.8:.0f} cm.",
                     f"{p.C} x {p.R} 的底板会变成 {C} x {R} 个凸点，约 {C * 0.8:.0f} x {R * 0.8:.0f} 厘米。") + (
                  tr(" A border this wide may bend.", "这么宽的边框可能会弯。") if S.space > 4 else ""))
    back_result(p)


def back_result(p):
    """What we found out about the back plates."""
    f = p.back
    if f is None or f.asked != (S.space if S.space_on else 0):
        return
    more = tr(", ", "、").join(tr(f"{n} more {size_name(z)}", f"{n} 块 {size_name(z)}") for z, n in f.buy.items())
    if f.status == "possible":
        st.success(tr(f"**Possible.** {len(f.plates)} of your back plates can hold the baseplates together ({links.level_word(f.level)}).",
                      f"**可以。** 用你的 {len(f.plates)} 块背板薄板就能把底板固定在一起（{links.level_word(f.level)}）。"))
    elif f.status == "short" and not any(S.backs.values()):
        st.info(tr(f"Type in how many you have. For this board, {more.replace(' more', ' of')} would be enough. You can also go on now, "
                   "and the PDF will list them as “to get”.",
                   f"请填写你有多少块。这块板有 {more} 就够了。也可以直接继续，PDF 会把它们列为“还缺”。"))
    elif f.status == "short":
        st.warning(tr(f"**Not enough.** Add {more}. You can also go on now, and the PDF will list them as “to get”.",
                      f"**不够。** 还需要 {more}。也可以直接继续，PDF 会把它们列为“还缺”。"))
    elif f.status == "not found":
        st.warning(tr("**Not found:** time ran out before we could be sure, so your plates may not work. ",
                      "**未找到**：时间用完了还没能确定，你的薄板可能不够用。") + (
            tr(f"Adding {more} would work. ", f"再加 {more} 就可以。") if more else
            tr("Search longer, add plates, or choose another way.", "可以搜索更久、增加薄板，或换一种方式。")))
        if S.search_back != p.ask:
            def longer():
                S.search_back = p.ask
            st.button(tr("Search longer", "搜索更久"), on_click=longer)
    else:
        st.error(tr("**Impossible:** these baseplates can't be held from behind. Choose another way.",
                    "**不可能**：这些底板无法从背面固定。请换一种方式。"))
    if f.asked:
        w, side = f.asked, backs.corner(f.asked)
        why = tr(f"For {w}, each corner needs a plate of at least {side}x{side}, and the sides need plates at least {side} studs "
                 "long, all the way around.",
                 f"要留 {w} 个凸点，四个角各需要一块至少 {side}x{side} 的薄板，四边需要排满至少 {side} 个凸点长的薄板。")
        if f.status != "possible":
            st.info(tr("Once the baseplates hold together, we'll check the border space.", "等底板能固定好之后，再检查边框空间。"))
        elif f.space == w:
            st.success(tr(f"**You can leave {w} stud{'s' if w > 1 else ''}** for a border.", f"**可以留出 {w} 个凸点**的边框空间。"))
        elif f.space:
            st.warning(tr(f"**{w} studs won't work with your plates, but {f.space} will.** The plan keeps {f.space}. ",
                          f"**留 {w} 个凸点不行，但 {f.space} 个可以。** 方案会留 {f.space} 个。") + why)
        else:
            st.warning(tr("**No border space:** your back plates can't fill it. The plan leaves it out. ",
                          "**没有边框空间**：你的背板薄板填不满它，方案会省去边框空间。") + why)
    if f.plates:
        with st.expander(tr("See where the back plates go", "查看背板薄板的位置")):
            todo = backing.Plan("behind", p.R, p.C, f.space, f.plates)
            st.image(render.backing_plan(SimpleNamespace(layout=f.layout), todo, 10), width=min(620, todo.outer[1] * 10))
            st.caption(guide.backing_caption(todo))


# ---------------------------------------------------------------- step 4: make
def step_make(p):
    missing = need_words() or ([tr("a size that works", "可用的尺寸")] if p.R is None else [])
    if missing or must_rejoin(p):
        style.heading(tr("Make your mosaic", "生成拼画"))
        with style.card("missing"):
            if missing and p.R is None and not need_words():
                st.write(tr("Your baseplates can't make a board yet. Go to Pieces and add some.", "你的底板还拼不出一块板，请到“积木”添加。"))
            elif missing:
                ask_for(missing)
            else:
                st.write(tr("The way you chose to join the baseplates can't work. Go back to Size and choose another.",
                            "你选择的底板固定方式行不通。请回到“尺寸”一步换一种。"))
                st.button(tr("Go to Size", "前往“尺寸”"), on_click=go, args=(3,), type="primary")
        return
    busy = S.job is not None
    style.heading(tr("Making your mosaic", "正在生成拼画") if busy else tr("Ready to make it?", "准备好了吗？"),
                  tr("You can stop at any time and keep the best one so far.", "随时可以停止，并保留目前最好的结果。") if busy else
                  tr(f"{p.cols} x {p.rows} studs, from your {sum(S.pile.values()):,} plates.",
                     f"{p.cols} x {p.rows} 个凸点，从你的 {sum(S.pile.values()):,} 块薄板中挑选。"))
    with style.card("make"):
        if busy:
            watch(True)
            return
        a, b = st.columns([1, 1.1], gap="large", vertical_alignment="center")
        with a:
            st.image(look(p), width=int(380 * p.C / max(p.R, p.C)))
        with b:
            seconds = S.time_mine and timing.from_text(S.time_mine) or p.suggested
            st.write(tr("We'll try many ways of placing your plates and keep the best one.", "我们会尝试许多种摆法，留下最好的一种。"))
            if st.button(tr("Make my mosaic", "生成我的拼画"), type="primary", width="stretch"):
                w = S.working = mosaic_from(p)
                S.working_title, sec, stop_early = S.photo["name"], seconds, S.early
                start_job(lambda rep, stop: with_fixes(w.solve(sec, rep, stop=stop, settle=stop_early), rep, stop), sec, signature())
                st.rerun()
            st.caption(tr(f"Takes up to about {timing.in_words(seconds)}.", f"最多约需 {timing.in_words(seconds)}。") + (
                tr(" Your current mosaic will be replaced.", "当前的拼画会被替换。") if S.result is not None else ""))
        with st.expander(tr("More options", "更多选项")):
            x, y = st.columns(2, gap="large")
            with x:
                search_time(p)
            with y:
                build_options()


def typed_time(key):
    lang.use(S.lang)
    try:
        timing.from_text(S[key])
        S.time_mine, S.time_error = S[key], None
    except ValueError as e:
        S.time_error = str(e)


def use_suggested():
    S.time_mine = S.time_error = None


def search_time(p):
    # a fresh box for each suggestion, so a late message from the old one can't pass for typing
    key = "time_own" if S.time_mine else f"time_{p.suggested}"
    st.text_input(tr("Search time (HH:MM:SS)", "搜索时间（时:分:秒）"), S.time_mine or timing.to_text(p.suggested), key=key,
                  on_change=typed_time, args=(key,),
                  help=tr("How long to look for a better arrangement: hours, minutes, seconds.", "寻找更好摆法的时间：时、分、秒。"))
    if S.get("time_error"):
        st.error(S.time_error)
    if S.time_mine and S.time_mine != timing.to_text(p.suggested):
        st.button(tr(f"Use the suggested {timing.to_text(p.suggested)}", f"使用建议时间 {timing.to_text(p.suggested)}"),
                  on_click=use_suggested)
    else:
        st.caption(tr("Suggested for your bricks and picture size. Longer rarely looks better.",
                      "根据你的积木和画面尺寸建议。更久通常不会更好看。"))
    st.checkbox(tr("Stop early once it's no longer improving", "不再改进时提前停止"), key="early",
                help=tr("Finishes sooner when nothing better turns up for a while.", "一段时间没有更好的结果时，就提前完成。"))


def build_options():
    st.radio(tr("Studs without a plate", "没有薄板的凸点"), list(BARE), key="bare", format_func={
        "cover": tr("Cover everything possible", "尽量全部覆盖"), "balanced": tr("Balanced", "平衡"),
        "show": tr("Let the baseplate show where it matches", "颜色合适处露出底板")}.get, captions=[
        tr("Leaves a stud bare only when no plate is left that fits.", "只有没有合适的薄板时才留空。"),
        tr("Leaves a stud bare rather than use a badly wrong color.", "宁可留空，也不用差太多的颜色。"),
        tr("Uses the baseplate as a color of its own, which saves plates.", "把底板也当作一种颜色，可节省薄板。")],
        help=tr("What to do where no plate fits well. A bare stud shows the color of the baseplate.",
                "没有合适薄板的地方怎么办。留空的凸点会露出底板的颜色。"))


@st.fragment(run_every=1.0)
def watch(full):
    lang.use(S.lang)
    job = S.job
    if job is None:
        return
    if job["done"]:
        if job["error"]:
            S.job_error = job["error"]
        else:
            S.result, S.title = job["result"], S.working_title
            S.pdf, S.build_no = None, S.build_no + 1
            S.made_from = job["made_from"] or S.made_from
            if S.step == 4:
                S.step = 5
        S.job = None
        st.rerun()
    spent = time.time() - job["t0"]
    u, v = st.columns([3, 1], vertical_alignment="bottom")
    u.progress(min(1.0, max(0.0, job["f"])), f"{job['msg']} · {timing.to_text(spent)} / {timing.to_text(job['seconds'])}")
    if v.button(tr("Stop and keep the best", "停止并保留最好的"), width="stretch"):
        job["stop"].set()
    if job["stop"].is_set():
        st.caption(tr("Stopping as soon as there is a full picture.", "有完整画面后就会停止。"))
    if full and job["plates"]:
        _, mid, _ = st.columns([1, 2, 1])
        mid.image(render.draw(S.working, list(job["plates"]), 8, detail=False), width="stretch")


# ---------------------------------------------------------------- step 5: build
def step_build():
    m = S.result
    if m is None:
        style.heading(tr("Your mosaic", "你的拼画"), tr("It appears here once it's made.", "生成后会显示在这里。"))
        return
    key = S.build_no
    if not S.pdf or S.pdf["build"] != key:
        S.pdf = {"build": key, "view": render.draw(m, scale=16), "png": png(render.draw(m, scale=20)),
                 "save": m.dumps(), "guide": None}
    R, C = m.shape
    style.heading(tr("Your mosaic is ready", "拼画完成了"),
                  tr(f"{C} x {R} studs, about {C * 0.8:.0f} x {R * 0.8:.0f} cm, {len(m.plates):,} plates.",
                     f"{C} x {R} 个凸点，约 {C * 0.8:.0f} x {R * 0.8:.0f} 厘米，共 {len(m.plates):,} 块薄板。"))
    if S.made_from and S.made_from != signature() and S.job is None:
        with style.card("changed"):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.markdown(tr("You've changed something since this was made. Make it again to see the change.",
                            "生成之后你修改过设置。重新生成就能看到变化。"), width="stretch")
                st.button(tr("Make it again", "重新生成"), on_click=go, args=(4,))
    with style.card("result"):
        big, side = st.columns([1.5, 1], gap="large")
        with big:
            st.image(S.pdf["view"], width="stretch")
        with side:
            S.title = st.text_input(tr("Title", "标题"), S.title, key=f"title{key}", max_chars=60,
                                    help=tr("Printed on the cover of the guide.", "印在指南封面上。"))
            st.radio(tr("Paper", "纸张"), ["letter", "A4"], key="paper", horizontal=True, format_func=str.capitalize)
            wanted = (S.title, S.paper, S.lang)
            if S.pdf["guide"] is None or S.pdf["guide"][0] != wanted:      # new title, paper or language
                S.pdf["guide"] = (wanted, guide.build_pdf(m, S.title, S.paper))
            st.download_button(tr("Download the guide (PDF)", "下载拼搭指南 (PDF)"), S.pdf["guide"][1], "building_guide.pdf",
                               on_click="ignore", type="primary", width="stretch",
                               help=tr("Step-by-step pages to print: which plate goes where.", "可打印的分步说明：每块薄板放在哪里。"))
            st.download_button(tr("Download the picture (PNG)", "下载图片 (PNG)"), S.pdf["png"], "mosaic.png", on_click="ignore",
                               width="stretch")
            st.download_button(tr("Save this build", "保存作品"), S.pdf["save"], "my_build.json", on_click="ignore", width="stretch",
                               help=tr("Nothing is kept once you close this page. Open the file later, on the Photo step, to print the "
                                       "guide again or replace a lost piece.",
                                       "关闭网页后不会保留任何内容。以后在“照片”一步打开这个文件，就能再次打印指南或处理丢失的积木。"))
        w, x, y, z = st.columns(4)
        w.metric(tr("Plates used", "用到的薄板"), f"{len(m.plates):,}")
        x.metric(tr("Plates left over", "剩余的薄板"), f"{sum(m.left().values()):,}")
        y.metric(tr("Bare studs", "留空的凸点"), f"{m.bare():,}",
                 help=tr("Studs of the picture without a plate, where the baseplate shows.", "画面中没有薄板、会露出底板的凸点。"))
        if m.gap is not None:
            z.metric(tr("From best possible", "与最优的差距"), "< 0.1%" if m.gap < 0.001 else f"{m.gap:.1%}",
                     help=tr("With these plates and this baseplate layout, no arrangement could match the photo better than this "
                             "by more than this much.", "用这些薄板和这种底板摆法，任何拼法最多也只能比现在好这么多。"))
        if m.ended:
            st.caption(tr(f"Searched for {timing.to_text(m.seconds)}. ", f"搜索用时 {timing.to_text(m.seconds)}。") + {
                "best": tr("It stopped because this is as good as it gets.", "已达到最好，所以停止。"),
                "settled": tr("It stopped early because it was no longer improving.", "不再改进，所以提前停止。"),
                "stopped": tr("You stopped it.", "由你停止。"), "time": tr("It used all the time you gave it.", "用完了设定的时间。")}[m.ended])
    if m.by_plates or m.needs_backing:
        with style.card("joined"):
            if m.by_plates:
                connection(m, key)
            else:
                backing_line(m, key)
    with style.card("lost"):
        lost_piece(m, key)


def connection(m, key):
    rep = m.links().report(m.plates, full=True)
    level = links.level_name(m.every, m.keep)
    name = links.level_word(level)
    if rep.ok:
        st.markdown(":green[:material/check_circle:] " + tr(f"**The baseplates form one piece ({name}).** ", f"**底板连成了一整块（{name}）。** ") + links.describe(m.every, m.keep) + (
            tr(f" As planned, at least {rep.strength} plates would have to come off before it splits.",
               f"按这个拼法，至少要松脱 {rep.strength} 块薄板才会分开。") if rep.strength < 1000 else ""))
        return
    wish = tr(f"the {name} connection", f"“{name}”连接") if level != "custom" else tr("the connection you asked for", "你要求的连接")
    if m.verdict == "impossible":
        st.error(tr(f"**Impossible: {wish} can't be reached.** No arrangement of these plates and baseplates can do it, so "
                    "searching longer won't help. ", f"**不可能：无法达到{wish}。** 这些薄板和底板怎么摆都做不到，搜索更久也没用。") + fixes.why(m, rep))
    else:
        st.warning(tr(f"**Not found: the search ended before reaching {wish}.** It wasn't proven impossible, so searching longer "
                      "might still find it. ", f"**未找到：搜索结束时还没达到{wish}。** 但并未证明不可能，搜索更久也许能找到。") + fixes.why(m, rep))
    u, v = st.columns([1, 1.2], gap="large")
    with u:
        st.image(render.weak_joins(m, rep, 12), caption=tr("Weak joins are red. Numbers are baseplates, as in the guide.",
                                                           "红色是薄弱接缝，数字是底板编号，与指南一致。"))
    with v:
        spots = sorted({(a + 1, b + 1) for a, b, _ in rep.weak})
        st.markdown(tr("**Weak points**", "**薄弱处**"))
        pairs = tr(", ", "、").join(tr(f"{a} and {b}", f"{a} 和 {b}") for a, b in spots[:10])
        st.write((tr(f"The board is in {rep.pieces} separate pieces. ", f"底板分成了 {rep.pieces} 块。") if rep.pieces > 1 else "") +
                 tr("Between baseplates ", "位于底板 ") + pairs +
                 (tr(f", and {len(spots) - 10} more places.", f" 之间，另有 {len(spots) - 10} 处。") if len(spots) > 10 else tr(".", " 之间。")))
        st.markdown(tr("**Ways to fix it**", "**解决办法**"))
        if m.verdict != "impossible":
            more = max(60, int(m.seconds or 0))
            st.write(tr("**Search longer.** Keep improving this plan.", "**搜索更久。** 继续改进这个方案。"))
            if st.button(tr(f"Search {timing.to_text(more)} more", f"再搜索 {timing.to_text(more)}"), key=f"more{key}",
                         disabled=S.job is not None):
                again = replace(m, plates=None, fixes=None)
                S.working, S.working_title = again, S.title
                start_job(lambda rp, stop: with_fixes(again.solve(more, rp, start=m.plates, stop=stop), rp, stop), more)
                st.rerun()
        heads = {"bigger": tr("Use bigger baseplates.", "用更大的底板。"), "plates": tr("Add plates.", "增加薄板。"),
                 "lower": tr("Lower the strength.", "降低牢固度。"), "board": tr("Use a wood or foam board.", "用木板或泡沫板。")}
        for f in m.fixes or []:
            st.write(f"**{heads[f.kind]}** {f.text}" + ("" if f.change is None else (
                tr(" The colors match about as well.", "颜色匹配度差不多。") if f.change < 0.01 else
                tr(f" The colors match about {f.change:.0%} less closely.", f"颜色匹配度约降低 {f.change:.0%}。"))))
            if f.mosaic is not None:
                new = links.level_name(f.mosaic.every, f.mosaic.keep)
                does = tr("Use a board", "使用木板或泡沫板") if f.kind == "board" else \
                    tr(f"Use {links.level_word(new)}", f"使用“{links.level_word(new)}”") if new != "custom" else \
                    tr("Use these numbers", "使用这组数字")
                st.button(does, key=f"fix{key}{f.kind}", on_click=use_result, args=(f.mosaic,))
        if m.fixes is None and st.button(tr("Find ways to fix it", "寻找解决办法"), key=f"find{key}", disabled=S.job is not None):
            S.working, S.working_title = m, S.title
            start_job(lambda rp, stop: with_fixes(m, rp, stop), fixes.SECONDS)
            st.rerun()


def backing_line(m, key):
    todo = backing.plan(m)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(tr("**Baseplates joined by:** ", "**底板固定方式：**") + backing.summary(todo) +
                    tr(". The steps are in the PDF.", "。步骤见 PDF。"))
        if photo() is not None:
            st.button(tr("Change", "更改"), key=f"change{key}", on_click=go, args=(3,),
                      help=tr("Goes back to the Size step.", "回到“尺寸”一步。"))
        if todo.parts:
            st.download_button(tr("Download the back plate list (CSV)", "下载背板薄板清单 (CSV)"), backing.shopping_csv(todo),
                               "back_plates.csv", on_click="ignore")


def lost_piece(m, key):
    if not st.toggle(tr("I lost or broke a piece", "我丢了或弄坏了积木"), key=f"lost{key}",
                     help=tr("Plans the unfinished part again without it.", "不用这块积木，重新规划还没拼的部分。")):
        return
    st.write(tr("Say what is missing and which sections you have finished. The finished sections stay as they are and the "
                "rest is planned again.", "告诉我们缺了什么、哪些分区已拼完。已拼完的分区保持不变，其余重新规划。"))
    kinds = sorted(m.inventory, key=lambda k: (k[1], k[0]))
    sections = range(1, int(m.section_map().max()) + 1)
    for box, choices in ((f"gone{key}", kinds), (f"done{key}", sections)):     # see mend()
        if any(v not in choices for v in S.get(box, [])):
            S[box] = [v for v in S[box] if v in choices]
    kinds = st.multiselect(tr("What is missing?", "缺了什么？"), kinds, key=f"gone{key}", placeholder=tr("Choose pieces", "选择薄板"),
                           format_func=spoken(lambda k: f"{label(k[1])} {size_name(k[0])}"))
    missing = {}
    for k in kinds:
        piece = f"{label(k[1])} {size_name(k[0])}"
        missing[k] = st.number_input(tr(f"How many {piece}?", f"{piece} 缺几块？"), 1, max(1, m.inventory[k]), key=f"n{key}{k}")
    done = st.multiselect(tr("Finished sections", "已拼完的分区"), sections, key=f"done{key}",
                          placeholder=tr("Choose sections", "选择分区"))
    if st.button(tr("Plan the rest again", "重新规划其余部分"), disabled=not missing or S.job is not None):
        S.working, S.working_title = m, S.title
        sec = timing.from_text(S.time_mine) if S.time_mine else \
            timing.suggest(int(m.mask().sum()), len(m.inventory), len({s.color for s in m.stock}) or 1, slowness())
        stop_early = S.early
        start_job(lambda rep, stop: with_fixes(m.replan(missing, done, sec, rep, stop=stop, settle=stop_early), rep, stop), sec)
        st.rerun()


# ---------------------------------------------------------------- the page
def step_names():
    return [tr("Photo", "照片"), tr("Pieces", "积木"), tr("Size", "尺寸"), tr("Make", "生成"), tr("Build", "拼搭")]


def stepper():
    missing = need_words()
    ready = [photo() is not None, bool(S.pile) and (S.have_bases == "any" or bool(S.bases)),
             not missing and (S.step > 3 or S.result is not None), S.result is not None and not missing, False]
    with st.container(key="steps", horizontal=True):
        for i, (name, ok) in enumerate(zip(step_names(), ready), 1):
            off = bool(missing) if i == 4 else S.result is None if i == 5 else False
            why = None if not off else tr("First add ", "请先添加") + and_list(missing) + tr(".", "。") if i == 4 else \
                tr("Make your mosaic first.", "请先生成拼画。")
            st.button(name, key=f"step{i}", on_click=go, args=(i,), type="primary" if i == S.step else "tertiary", disabled=off,
                      help=why, icon=":material/check:" if ok and i != S.step else None)


def bottom(missing):
    """Back and Next."""
    with st.container(key="nav", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        if S.step > 1:
            st.button(tr("Back", "上一步"), key="back", on_click=go, args=(S.step - 1,))
        else:
            st.html("&nbsp;", width=60)
        if missing:
            st.caption(tr("Still needed: ", "还需要：") + and_list(missing), width="content")
        if S.step == 5:
            if S.result is not None:
                st.button(tr("Start a new mosaic", "再拼一幅"), on_click=start_over,
                          help=tr("Keeps your pieces and asks for another photo.", "保留你的积木，重新选择照片。"))
        elif S.step < 4 or S.result is not None and S.job is None:
            name = step_names()[S.step]
            st.button(tr(f"Next: {name}", f"下一步：{name}"), key="next", on_click=go, args=(S.step + 1,),
                      type="primary" if S.step < 4 else "secondary", disabled=bool(missing))
        else:
            st.html("&nbsp;", width=60)


init()
st.set_page_config(page_title=tr("Brickture", "积木成画"))      # on the browser tab
style.words(S.lang)
tables_shown = []
with st.container(key="bar", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    st.html(f'<div class="bs-logo">{tr("Brickture", "积木成画")}</div>', width="content")
    st.segmented_control("Language 语言", list(lang.LANGUAGES), key="lang", format_func=lang.LANGUAGES.get, required=True,
                         label_visibility="collapsed")
top = st.container()
if S.job is not None and S.step != 4:
    with style.card("job"):
        watch(False)
if S.job_error:
    st.error(S.job_error)
widgets.scroll_up(S.step)
todo = []
if S.step == 1:
    todo = step_photo()
elif S.step == 2:
    todo = step_pieces()
elif S.step == 3:
    todo = step_size(make_plan())
elif S.step == 4:
    step_make(make_plan())
else:
    step_build()
if not tables_shown:                           # Streamlit forgets hidden tables: rebuild them next time
    S.tables_for = None
with top:                                      # filled in last, when everything above is known
    stepper()
st.html('<div class="bs-note">' + guide.note().replace("guide", "app").replace("本指南", "本应用") + "</div>")
bottom(todo)
