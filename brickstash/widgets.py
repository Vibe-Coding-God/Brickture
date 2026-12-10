"""Two small interactive pieces the app framework does not have: a crop box and a color picker."""
import base64
import io
from urllib.parse import quote

import streamlit as st

from .catalog import BASEPLATE_COLORS, COLORS, GROUPS, group_colors, group_name, label
from .lang import tr


def swatch(color):
    """A small colored square, as an image address for tables."""
    return "data:image/svg+xml;utf8," + quote(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="64" height="36"><rect x="1" y="1" '
        f'width="62" height="34" rx="5" fill="#{COLORS[color].hex}" stroke="#8a8f96"/></svg>')


# ------------------------------------------------------------------ crop box
_CROP_CSS = """
.w{position:relative;overflow:hidden;user-select:none;border-radius:8px;line-height:0;max-width:460px}
.w img{width:100%;display:block;-webkit-user-drag:none}
.b{position:absolute;box-sizing:border-box;border:2px solid #fff;outline:1px solid rgba(0,0,0,.7);
   box-shadow:0 0 0 9999px rgba(0,0,0,.5);cursor:move;touch-action:none}
.b:focus-visible{border-color:#ffd54a}
.h{position:absolute;width:26px;height:26px;touch-action:none}
.h::after{content:"";position:absolute;inset:6px;background:#fff;border:1px solid #333;border-radius:3px}
.nw{left:-4px;top:-4px;cursor:nwse-resize}.ne{right:-4px;top:-4px;cursor:nesw-resize}
.sw{left:-4px;bottom:-4px;cursor:nesw-resize}.se{right:-4px;bottom:-4px;cursor:nwse-resize}
.n,.s{left:22px;right:22px;width:auto;height:20px;cursor:ns-resize}.n{top:-2px}.s{bottom:-2px}
.e,.o{top:22px;bottom:22px;height:auto;width:20px;cursor:ew-resize}.e{right:-2px}.o{left:-2px}
.n::after,.s::after{inset:7px auto auto 50%;width:26px;margin-left:-13px;height:5px}
.e::after,.o::after{inset:50% auto auto 7px;height:26px;margin-top:-13px;width:5px}
"""
_CROP_HTML = """<div class="w"><img alt="Your photo"><div class="b" tabindex="0" role="application"
 aria-label="Crop box. Arrow keys move it, plus and minus resize it.">
<i class="h n"></i><i class="h s"></i><i class="h e"></i><i class="h o"></i><i class="h nw"></i><i class="h ne"></i><i class="h sw"></i><i class="h se"></i></div></div>"""
_CROP_JS = """
export default function({parentElement, data, setStateValue}) {
  const w = parentElement.querySelector('.w'), img = w.querySelector('img'), box = w.querySelector('.b');
  const S = w._s || (w._s = {});
  S.send = () => setStateValue('box', {x: S.b.x, y: S.b.y, w: S.b.w, h: S.b.h, sig: S.sig});
  const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
  const draw = () => { const b = S.b; box.style.left = b.x*100+'%'; box.style.top = b.y*100+'%';
    box.style.width = b.w*100+'%'; box.style.height = b.h*100+'%'; };
  if (S.photo !== data.photo) img.src = data.src;
  if (S.sig !== data.sig) {            // a new photo, or the app moved the box
    S.b = {...data.box}; S.sig = data.sig; S.photo = data.photo;
    draw();
  }
  if (S.ready) return; S.ready = true;
  let g = null;
  box.onpointerdown = e => {
    const r = w.getBoundingClientRect(), hd = e.target.classList.contains('h') ? e.target.classList[1] : null;
    g = {x: e.clientX, y: e.clientY, b: {...S.b}, W: r.width, H: r.height, hd};
    box.setPointerCapture(e.pointerId); e.preventDefault(); box.focus({preventScroll:true});
  };
  box.onpointermove = e => {
    if (!g) return;
    const dx = (e.clientX-g.x)/g.W, dy = (e.clientY-g.y)/g.H, b = g.b;
    if (!g.hd) { S.b.x = clamp(b.x+dx, 0, 1-b.w); S.b.y = clamp(b.y+dy, 0, 1-b.h); }
    else {                             // drag a side or a corner: the box may take any shape
      const least = 0.05, hd = g.hd;
      if (hd.includes('e')) S.b.w = clamp(b.w+dx, least, 1-b.x);
      if (hd.includes('s')) S.b.h = clamp(b.h+dy, least, 1-b.y);
      if (hd.includes('w') || hd === 'o') { const q = b.x+b.w; S.b.x = clamp(b.x+dx, 0, q-least); S.b.w = q-S.b.x; }
      if (hd.includes('n')) { const q = b.y+b.h; S.b.y = clamp(b.y+dy, 0, q-least); S.b.h = q-S.b.y; }
    }
    draw();
  };
  box.onpointerup = box.onpointercancel = () => { if (g) { g = null; S.send(); } };
  let timer = null;
  box.onkeydown = e => {
    const b = S.b, d = 0.01; let hit = true;
    if (e.key === 'ArrowLeft') b.x = clamp(b.x-d, 0, 1-b.w);
    else if (e.key === 'ArrowRight') b.x = clamp(b.x+d, 0, 1-b.w);
    else if (e.key === 'ArrowUp') b.y = clamp(b.y-d, 0, 1-b.h);
    else if (e.key === 'ArrowDown') b.y = clamp(b.y+d, 0, 1-b.h);
    else if (['+','=','-'].includes(e.key)) {
      const most = Math.min(1/b.w, 1/b.h), low = 0.05/Math.min(b.w, b.h);
      const f = clamp(e.key === '-' ? 0.96 : 1.04, Math.min(1, low), most), bw = b.w*f, bh = b.h*f;
      S.b = {w: bw, h: bh, x: clamp(b.x+(b.w-bw)/2, 0, 1-bw), y: clamp(b.y+(b.h-bh)/2, 0, 1-bh)};
    } else hit = false;
    if (hit) { e.preventDefault(); draw(); clearTimeout(timer); timer = setTimeout(() => S.send(), 350); }
  };
}
"""


def _small_jpeg(img):
    small = img.copy()
    small.thumbnail((920, 920))
    b = io.BytesIO()
    small.save(b, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


@st.cache_data(show_spinner=False, max_entries=4)
def _crop_source(photo_id, _img):
    return _small_jpeg(_img)


def cropper(img, photo_id, box, version, key, on_change):
    """Show the photo with a crop box that can be dragged to any place and shape.

    box: (left, top, width, height) as fractions of the photo, where the box starts. It moves there
    again whenever `version` changes. After the box is dragged, on_change is called; `dragged` then
    says where it is.
    """
    st.components.v2.component("brickstash_crop", html=_CROP_HTML, css=_CROP_CSS, js=_CROP_JS)(
        data={"src": _crop_source(photo_id, img), "photo": photo_id, "sig": f"{photo_id}|{version}",
              "box": dict(zip("xywh", box))}, key=key, on_box_change=on_change)


def dragged(photo_id, key):
    """Where the crop box was dragged to on this photo, or None."""
    b = (st.session_state.get(key) or {}).get("box")
    if not b or not str(b.get("sig", "")).startswith(photo_id + "|"):
        return None
    w, h = (min(1.0, max(0.02, float(b[k]))) for k in "wh")
    return (min(1 - w, max(0.0, float(b["x"]))), min(1 - h, max(0.0, float(b["y"]))), w, h)


# ------------------------------------------------------------------ color picker
_PICK_CSS = """
.p{font-family:var(--st-font,sans-serif);color:var(--st-text-color,#222);font-size:14px}
.t{margin:10px 0 5px;opacity:.75;font-size:13px}.t:first-child{margin-top:0}
.r{display:flex;flex-wrap:wrap;gap:6px}
button{font:inherit;color:inherit;cursor:pointer;display:flex;align-items:center;gap:7px;padding:5px 9px;
 background:var(--st-background-color,#fff);border:1px solid var(--st-border-color,#ccc);border-radius:8px}
button:hover{border-color:var(--st-primary-color,#0b6e4f)}
button.on{border-color:var(--st-primary-color,#0b6e4f);box-shadow:0 0 0 1px var(--st-primary-color,#0b6e4f)}
i{width:24px;height:24px;border-radius:5px;border:1px solid #8a8f96;display:inline-block;flex:none}
i.s{width:14px;height:24px;border-radius:0;border-width:1px 0}i.s:first-child{border-radius:5px 0 0 5px;border-left-width:1px}
i.s.l{border-radius:0 5px 5px 0;border-right-width:1px}span.g{display:flex}
"""
_PICK_JS = """
export default function({parentElement, data, setStateValue}) {
  const p = parentElement.querySelector('.p'); const S = p._s || (p._s = {open: null});
  if (S.pick === undefined) S.pick = data.selected;
  const el = (t, c, txt) => { const e = document.createElement(t); if (c) e.className = c;
    if (txt !== undefined) e.textContent = txt; return e; };
  const color = c => { const b = el('button', c.key === S.pick ? 'on' : ''); b.type = 'button';
    const i = el('i'); i.style.background = c.hex; b.append(i, el('span', '', c.label));
    b.setAttribute('aria-pressed', c.key === S.pick);
    b.onclick = () => { S.pick = c.key; setStateValue('color', c.key); show(); }; return b; };
  const row = list => { const r = el('div', 'r'); r.append(...list); return r; };
  const show = () => { p.replaceChildren(
      el('div', 't', data.words[0]), row(data.common.map(color)),
      el('div', 't', data.words[1]), row(data.groups.map(g => {
        const b = el('button', g.name === S.open ? 'on' : ''); b.type = 'button';
        const s = el('span', 'g'); g.colors.slice(0, 3).forEach((c, n, a) => {
          const i = el('i', 's' + (n === a.length-1 ? ' l' : '')); i.style.background = c.hex; s.append(i); });
        b.append(s, el('span', '', g.name)); b.setAttribute('aria-expanded', g.name === S.open);
        b.onclick = () => { S.open = S.open === g.name ? null : g.name; show(); }; return b; })));
    const g = data.groups.find(g => g.name === S.open);
    if (g) p.append(el('div', 't', g.name), row(g.colors.map(color))); };
  show();
}
"""


def color_picker(key, default=BASEPLATE_COLORS[0]):
    """Common baseplate colors first, then groups that open into exact colors. Returns a color name."""
    def entry(c):
        return {"key": c, "hex": "#" + COLORS[c].hex, "label": label(c)}
    out = st.components.v2.component("brickstash_colors", html='<div class="p"></div>',
                                     css=_PICK_CSS, js=_PICK_JS)(
        data={"common": [entry(c) for c in BASEPLATE_COLORS], "selected": default,
              "words": [tr("Common baseplate colors", "常见底板颜色"), tr("Or choose a color group", "或按色系选择")],
              "groups": [{"name": group_name(g), "colors": [entry(c) for c in group_colors(g)]} for g in GROUPS]},
        key=key, on_color_change=lambda: None)
    return out.color if out.color in COLORS else default


# ------------------------------------------------------------------ back to the top
_UP_JS = """
export default function({parentElement, data}) {
  const at = window.__brickstash_step;
  window.__brickstash_step = data.step;
  if (at !== undefined && at !== data.step)
    document.querySelector('[data-testid="stMain"]')?.scrollTo({top: 0});
}
"""


def scroll_up(step):
    """Show the top of the page whenever `step` changes."""
    st.components.v2.component("brickstash_top", html="<span></span>", js=_UP_JS)(data={"step": step}, key="top", height=1)
