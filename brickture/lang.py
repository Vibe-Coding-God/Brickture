"""English and Chinese.

Each sentence people read is written once, in both languages, where it is used:

    tr("Add a photo first.", "请先添加照片。")

and comes out in the language chosen with `use`. The choice belongs to the current thread, so two
people using the app at once can read different languages.
"""
import threading

LANGUAGES = {"en": "English", "zh": "中文"}
_here = threading.local()


def use(code):
    _here.code = code if code in LANGUAGES else "en"


def current():
    return getattr(_here, "code", "en")


def tr(en, zh):
    return zh if current() == "zh" else en


def plural(n, one, many=None):
    """English only: plural(2, "plate") -> "plates"."""
    return one if n == 1 else many or one + "s"


class Later:
    """Text worked out each time it is shown, so that it follows a change of language."""

    def __init__(self, make):
        self.make = make

    def __str__(self):
        return self.make()
