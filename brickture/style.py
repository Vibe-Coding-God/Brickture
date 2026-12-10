"""How the app looks: colors, type and spacing. Nothing here changes what the app does."""
from pathlib import Path

import streamlit as st
from streamlit import config

THEME = {
    "base": "light", "primaryColor": "#0071e3", "backgroundColor": "#ffffff", "secondaryBackgroundColor": "#f5f5f7",
    "textColor": "#1d1d1f", "borderColor": "#e0e0e6", "baseRadius": "12px", "buttonRadius": "full",
    "font": "-apple-system, BlinkMacSystemFont, 'Helvetica Neue', 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', "
            "'Noto Sans CJK SC', Arial, sans-serif"}

# Streamlit's own words on the upload box are always English, so cover them in Chinese.
UPLOAD_ZH = """
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p { font-size: 0 }
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after { content: "选择文件"; font-size: 14px }
[data-testid="stFileUploaderDropzoneInstructions"] span { font-size: 0 }
[data-testid="stFileUploaderDropzoneInstructions"] span::after { content: "或把文件拖到这里，最大 20MB"; font-size: 13px }
"""


def apply():
    """Use the theme. Normally .streamlit/config.toml has set it already, but hidden folders are easy
    to lose when files are copied."""
    if config.get_option("theme.primaryColor") != THEME["primaryColor"]:
        try:
            for k, v in THEME.items():
                config.set_option(f"theme.{k}", v)
            config.set_option("client.toolbarMode", "minimal")
            config.set_option("server.maxUploadSize", 20)
        except Exception:                     # only looks are at stake
            pass
        else:
            if config.get_option("theme.primaryColor") == THEME["primaryColor"]:
                st.rerun()
    st.html("<style>" + (Path(__file__).parent / "style.css").read_text(encoding="utf-8") + "</style>")


def words(language):
    if language == "zh":
        st.html(f"<style>{UPLOAD_ZH}</style>")


def heading(title, below=""):
    """The title of a step, and a line under it."""
    st.html(f'<div class="bs-head"><h1>{title}</h1>' + (f"<p>{below}</p>" if below else "") + "</div>")


def card(name):
    return st.container(key=f"card-{name}")
