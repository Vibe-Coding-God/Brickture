"""BrickStash web app.  Start it with:  streamlit run app.py"""
import io
from pathlib import Path

import pandas as pd
import streamlit as st

from brickstash import guide, image, inventory, render
from brickstash.catalog import COLORS, SECTION, SIZES, size_name
from brickstash.mosaic import Mosaic

HERE = Path(__file__).parent
SIZE_BY_NAME = {size_name(s): s for s in SIZES}
STARTER = ["Black", "Dark Bluish Gray", "Light Bluish Gray", "White", "Red", "Blue",
           "Yellow", "Green", "Tan", "Reddish Brown"]
DIMS = list(range(16, 65, 8))
S = st.session_state

st.set_page_config(page_title="BrickStash", page_icon="🧱", layout="wide")


# ---------------------------------------------------------------- helpers
def table_from(inv, colors=None):
    colors = colors or [c for c in COLORS if any(k[1] == c for k in inv)] or STARTER
    df = pd.DataFrame(0, index=pd.Index(colors, name="Color"), columns=list(SIZE_BY_NAME), dtype=int)
    for (s, c), n in inv.items():
        df.loc[c, size_name(s)] = n
    return df


def inventory_from(df):
    return {(SIZE_BY_NAME[s], c): int(n) for c, row in df.iterrows() for s, n in row.items()
            if pd.notna(n) and int(n) > 0}


def set_inventory(inv):
    S.table = S.current = table_from(inv)
    if inv:                                              # start from a size this pile can cover
        S.wide = S.tall = max([d for d in DIMS if d * d * 1.2 <= inventory.studs(inv)], default=16)
    S.table_version = S.get("table_version", 0) + 1      # makes the editor start fresh


def png(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def run(label, work):
    """Run a solve with a progress bar and a live picture."""
    bar, pic = st.progress(0.0, label), st.empty()

    def report(f, msg, plates):
        bar.progress(min(1.0, f), msg)
        if plates:
            pic.image(render.draw(S.working, plates, 8, detail=False), width=420)
    try:
        return work(report)
    finally:
        bar.empty()
        pic.empty()


if "table" not in S:
    set_inventory({})

st.title("BrickStash")
st.write("Turn a photo into a mosaic you can build with the plates you already have.")

# ---------------------------------------------------------------- 1. bricks
st.header("1. Your bricks", divider="gray")
left, right = st.columns([3, 1], gap="large")
with right:
    up = st.file_uploader("Upload a brick list (CSV)", type="csv",
                          help="Either size,color,count or a parts list exported from Rebrickable.")
    if up and S.get("csv_id") != up.file_id:
        S.csv_id = up.file_id
        try:
            inv, S.notes = inventory.read_csv(up.getvalue().decode("utf-8-sig"))
            set_inventory(inv)
        except (inventory.InventoryError, UnicodeDecodeError) as e:
            S.notes = [f"Could not read that file. {e}"]
    if st.button("Use a sample pile", width="stretch"):
        inv, S.notes = inventory.read_csv((HERE / "sample_bricks.csv").read_text())
        set_inventory(inv)
    for n in S.get("notes", [])[:5]:
        st.warning(n)
    if len(S.get("notes", [])) > 5:
        st.caption(f"and {len(S.notes) - 5} more lines like these.")
with left:
    more = st.multiselect("Add colors", [c for c in COLORS if c not in S.table.index],
                          key=f"more{S.table_version}", placeholder="Choose colors to add as rows")
    if more:                          # fold the new rows in, keeping numbers typed so far
        S.table = S.current = pd.concat([S.current, table_from({}, more)])
        S.table_version += 1
        st.rerun()
    edited = st.data_editor(S.table, key=f"editor{S.table_version}", width="stretch",
                            height=min(38 + 35 * len(S.table), 600),
                            column_config={s: st.column_config.NumberColumn(s, min_value=0, step=1, width=56)
                                           for s in SIZE_BY_NAME})
    S.current = edited
    st.caption("How many plates you have of each color (rows) and size (columns).")
inv = inventory_from(edited)
total = inventory.studs(inv)
with right:
    st.metric("Pieces", f"{sum(inv.values()):,}")
    st.metric("Studs they cover", f"{total:,}")
    st.download_button("Save this brick list", inventory.write_csv(inv), "my_bricks.csv", on_click="ignore",
                       disabled=not inv, width="stretch")

# ---------------------------------------------------------------- 2. photo and size
st.header("2. Photo and size", divider="gray")
a, b, c = st.columns([1.1, 1, 1.1], gap="large")
with a:
    photo_file = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp"])
    sample = st.toggle("Use the sample photo", value=False, disabled=photo_file is not None)
    S.setdefault("wide", 32)
    S.setdefault("tall", 32)
    wide = st.select_slider("Width in studs", DIMS, key="wide")
    tall = st.select_slider("Height in studs", DIMS, key="tall")
    ratio = total / (wide * tall)
    st.caption(f"{wide * 0.8:.0f} x {tall * 0.8:.0f} cm. You have {ratio:.1f} studs of bricks for each stud of picture.")
    if inv and ratio < 1:
        st.warning("Not enough bricks to cover this size, so some studs will stay bare.")
    elif inv and ratio < 1.15:
        st.info("This uses nearly every brick, so colors have little choice. A smaller size would look better.")
with b:
    base = st.selectbox("Baseplate color", list(COLORS), index=list(COLORS).index("Light Bluish Gray"))
    with st.expander("Crop"):
        zoom = st.slider("Zoom", 1.0, 4.0, 1.0, 0.05)
        cx = st.slider("Left to right", 0.0, 1.0, 0.5, 0.01)
        cy = st.slider("Top to bottom", 0.0, 1.0, 0.5, 0.01)
    with st.expander("Adjust the photo"):
        br = st.slider("Brightness", 0.5, 1.6, 1.0, 0.05)
        co = st.slider("Contrast", 0.5, 2.0, 1.0, 0.05)
        sa = st.slider("Color strength", 0.0, 2.0, 1.0, 0.05)
        loud = st.slider("Avoid bright colors where the photo is dull", 0.0, 3.0, 1.0, 0.25,
                         help="Set to 0 to use bright leftover bricks freely.")
        fit = st.slider("True to photo ↔ fits my bricks", 0.0, 1.0, 0.0, 0.1,
                        help="Shifts the photo's light and dark areas toward the bricks you have most of.")
    with st.expander("Building options"):
        keep = st.checkbox(f"Keep every plate inside its {SECTION} x {SECTION} section", True,
                           help="Lets you build sections separately. Turn off for a slightly closer match.")
        bare = st.slider("Avoid bare studs", 0, 100, 30,
                         help="Higher covers more of the board, even with poorly matching colors.")
target = None
try:
    src = photo_file if photo_file is not None else (HERE / "sample_photo.jpg" if sample else None)
    if src is not None:
        img = image.crop_to(image.load_photo(src), tall, wide, zoom, cx, cy)
        target = image.to_grid(img, tall, wide, br, co, sa)
except Exception:
    st.error("That photo could not be opened. Try a JPG or PNG.")
with c:
    if target is not None:
        v1, v2 = st.columns(2)
        v1.image(img, caption="Photo")
        v2.image(render.target_image(Mosaic(target, {}, base), 8), caption="In studs, any color")
    else:
        st.info("Add a photo to see a preview.")

# ---------------------------------------------------------------- 3. build
st.header("3. Make the mosaic", divider="gray")
a, b, c = st.columns([1.2, 1, 1.4], gap="large", vertical_alignment="bottom")
effort = a.radio("How long to search", [15, 45, 120], index=1, horizontal=True,
                 format_func=lambda s: f"{s} seconds" if s < 60 else f"{s // 60} minutes")
ready = bool(inv) and target is not None
if not ready:
    b.caption("Add bricks and a photo first.")
if b.button("Make my mosaic", type="primary", disabled=not ready, width="stretch"):
    S.working = Mosaic(target, inv, base, fit, float(bare), keep, loud)
    S.result = run("Starting", lambda rep: S.working.solve(effort, rep))
    S.title = Path(photo_file.name).stem.replace("_", " ").capitalize() if photo_file else "Sample mosaic"
    S.pdf = None
    S.build_no = S.get("build_no", 0) + 1
saved = c.file_uploader("Or open a saved build", type="json")
if saved and S.get("saved_id") != saved.file_id:
    S.saved_id = saved.file_id
    try:
        S.result = Mosaic.loads(saved.getvalue().decode())
        S.title, S.pdf, S.build_no = saved.name.removesuffix(".json"), None, S.get("build_no", 0) + 1
    except (ValueError, UnicodeDecodeError) as e:
        c.error(str(e) if not isinstance(e, UnicodeDecodeError) else "That file could not be read.")

m = S.get("result")
if m is None:
    st.stop()

# ---------------------------------------------------------------- 4. result
st.header("4. Your mosaic", divider="gray")
big, side = st.columns([2, 1], gap="large")
with big:
    st.image(render.draw(m, scale=16), width="stretch")
with side:
    x, y = st.columns(2)
    x.metric("Pieces used", f"{len(m.plates):,}")
    y.metric("Pieces left", f"{sum(m.left().values()):,}")
    x.metric("Bare studs", f"{m.bare():,}")
    if m.gap is not None:
        y.metric("From best possible", "< 0.1%" if m.gap < 0.001 else f"{m.gap:.1%}",
                 help="No arrangement of these bricks could match the photo better than this by more than this much.")
    S.title = st.text_input("Title", S.title, key=f"title{S.build_no}")
    paper = st.radio("Paper", ["letter", "A4"], horizontal=True, format_func=str.capitalize)
    key = (S.title, paper, S.build_no)
    if not S.get("pdf") or S.pdf[0] != key:
        S.pdf = (key, guide.build_pdf(m, S.title, paper), png(render.draw(m, scale=20)))
    st.download_button("Download the building guide (PDF)", S.pdf[1], "building_guide.pdf", on_click="ignore",
                       type="primary", width="stretch")
    st.download_button("Download the picture (PNG)", S.pdf[2], "mosaic.png", on_click="ignore", width="stretch")
    st.download_button("Save this build", m.dumps(), "my_build.json", on_click="ignore", width="stretch",
                       help="Open it later to fix a lost piece or print the guide again.")

if st.toggle("I lost or broke a piece", key=f"lost{S.build_no}"):
    st.write("Say what is missing and which sections you have finished. "
             "The finished sections stay as they are and the rest is planned again.")
    kinds = sorted(m.inventory, key=lambda k: (k[1], k[0]))
    kinds = st.multiselect("What is missing?", kinds, key=f"gone{S.build_no}",
                           format_func=lambda k: f"{k[1]} {size_name(k[0])}", placeholder="Choose pieces")
    missing = {}
    for k in kinds:
        missing[k] = st.number_input(f"How many {k[1]} {size_name(k[0])}?", 1, max(1, m.inventory[k]),
                                     key=f"n{S.build_no}{k}")
    rows, width = m.section_grid()
    done = st.multiselect("Finished sections", range(1, rows * width + 1), key=f"done{S.build_no}")
    if st.button("Plan the rest again", disabled=not missing):
        S.working = m
        S.result = run("Starting", lambda rep: m.replan(missing, done, effort, rep))
        S.pdf, S.build_no = None, S.build_no + 1
        st.rerun()

st.caption("LEGO® is a trademark of the LEGO Group of companies, which does not sponsor, authorize or endorse this app.")
