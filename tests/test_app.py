"""The app itself: open every step, in both languages, without a browser."""
from pathlib import Path
import sys
import time
import tomllib

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from brickture import style                                  # noqa: E402


@pytest.fixture
def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()


def press(at, words):
    """Click the button that says this."""
    found = [b for b in at.button if b.label == words]
    assert found, (words, [b.label for b in at.button])
    found[0].click().run()
    fine(at)


def fine(at):
    assert not at.exception, [e.value for e in at.exception]


def text(at):
    return "\n".join(str(getattr(e, "value", "") or getattr(e, "body", "")) for kind in (at.markdown, at.caption, at.info, at.warning, at.error)
                     for e in kind)


def to_step(at, n):
    at.button(key=f"step{n}").click().run()
    fine(at)


def make(at, seconds=8):
    to_step(at, 4)
    at.session_state.time_mine = f"00:00:{seconds:02d}"
    press(at, "Make my mosaic")
    t0 = time.time()
    while at.session_state.job is not None and time.time() - t0 < 90:
        time.sleep(1)
        at.run()
        fine(at)
    assert at.session_state.result is not None and at.session_state.step == 5


def test_empty_steps_say_what_is_missing(app):
    for lang, words in (("en", "First add a photo, your plates and your baseplates."), ("zh", "请先添加照片、薄板和底板。")):
        app.session_state.lang = lang
        app.run()
        for n in (1, 2, 3):
            to_step(app, n)
        assert words in text(app)
        assert app.button(key="step4").disabled and app.button(key="step5").disabled
        assert app.button(key="next").disabled


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_every_step_and_choice(app, lang):
    app.session_state.lang = lang
    app.run()
    press(app, "Try an example" if lang == "en" else "试试示例")
    for key, choices in (("join", ("wood", "behind", "plates")), ("level", ("basic", "strong", "custom", "firm"))):
        for c in choices:
            app.session_state[key] = c
            app.run()
            fine(app)
    for on in (True, False):
        app.session_state.customize = on
        app.run()
        fine(app)
    to_step(app, 2)
    for source in ("type", "file", "random", "set"):
        app.session_state.source = source
        app.run()
        fine(app)
    app.session_state.have_bases = "any"
    for n in (1, 3, 4, 2):
        to_step(app, n)


def test_one_baseplate_says_why_there_is_nothing_to_join(app):
    press(app, "Try an example")
    from brickture.boards import Stock
    app.session_state.bases = [Stock(32, 32, "White", 1), Stock(16, 16, "White", 3)]
    app.run()
    fine(app)
    assert "1 of your 4 baseplates" in text(app) and "48x48" in text(app).replace(" x ", "x")


def test_words_instead_of_a_choice_are_mended(app):
    press(app, "Try an example")
    to_step(app, 1)
    for key, words in (("bare", "尽量全部覆盖"), ("join", "用画面本身"), ("level", "Firm"), ("source", "手动填写"),
                       ("which_set", "Sample pile"), ("have_bases", "有，用我的"), ("board_choice", "48 wide x 48 tall"), ("under", "Tubes")):
        before = app.session_state[key]
        app.session_state[key] = words
        app.run()
        fine(app)
        assert app.session_state[key] == before, key
    for n in (2, 3, 4):
        to_step(app, n)


def test_making_a_mosaic_and_changing_something_after(app):
    press(app, "Try an example")
    app.session_state.join = "wood"
    make(app)
    assert "You've changed something" not in text(app)
    app.session_state.match = "full"
    app.run()
    fine(app)
    assert "You've changed something" in text(app)
    app.session_state.lang = "zh"
    app.run()
    fine(app)
    assert "你修改过设置" in text(app)
    press(app, "再拼一幅")
    assert app.session_state.step == 1 and app.session_state.pile


def test_the_theme_is_the_same_in_both_places():
    theme = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())["theme"]
    assert theme == style.THEME


def test_css_has_matching_braces():
    css = (ROOT / "brickture" / "style.css").read_text()
    assert css.count("{") == css.count("}")
