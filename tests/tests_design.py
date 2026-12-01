#!/usr/bin/env python3
"""
Tests für design.py: Replicate-Tokens, mitgelieferte Schriften, Paletten der App.
Start: python3 tests/tests_design.py
"""
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))   # Elternordner des Pakets lialkit

from lialkit import design as D  # noqa: E402

KEYS = {"bg", "nav", "card", "text", "sec", "ter", "line", "hair", "fill", "fill2", "seg",
        "blue", "blue_hi", "blue_soft", "on_blue", "green", "green_soft", "red", "red_soft",
        "amber", "amber_soft", "flash", "entry", "line2", "shadow", "dark"}


def test_tokens():
    assert D.PRIMARY == "#ea2804" and D.CANVAS == "#f9f7f3" and D.INK == "#202020"
    assert D.RADIUS["md"] == 10 and D.RADIUS["full"] == 9999
    assert sorted(D.SPACE.values()) == [2, 4, 8, 12, 16, 24, 32, 48, 96]
    assert D.TYPE["display-xxl"][0] == "display" and D.TYPE["caption"][0] == "ui"
    assert 500 not in D.UI_WEIGHTS


def test_app_palettes_keep_keys():
    assert set(D.APP_LIGHT) == KEYS and set(D.APP_DARK) == KEYS   # lialkit_qt.T liest diese Schlüssel
    assert D.APP_LIGHT["blue"] == D.PRIMARY and D.APP_DARK["bg"] == D.SURFACE_DEEP


def test_one_accent():
    """Orange ist der einzige Akzent in Zeichnungen und Animationen."""
    assert D.PLOT_ACCENT == D.ANIM["accent"] == D.PRIMARY
    assert D.PLOT_ORIGINAL == D.CHARCOAL


def test_fonts_bundled():
    names = {p.name for p in D.font_files()}
    assert {"Geist-Regular.ttf", "Geist-SemiBold.ttf", "BricolageGrotesque-Bold.ttf",
            "JetBrainsMono-Regular.ttf"} <= names
    for lic in ("OFL-Geist.txt", "OFL-BricolageGrotesque.txt", "OFL-JetBrainsMono.txt"):
        assert (D.FONT_DIR / lic).is_file()


def test_mpl_fonts():
    import matplotlib.font_manager as fm
    assert D.register_mpl_fonts() and D.register_mpl_fonts()          # idempotent
    have = {f.name for f in fm.fontManager.ttflist}
    assert {"Geist", "Bricolage Grotesque", "JetBrains Mono"} <= have
    from lialkit.grafik import plots
    assert plots._FONTS[0] == "Geist" and plots._FONTS[-1] == "DejaVu Sans"   # Rückfall für Griechisch
    assert plots.TITLE["fontfamily"][0] == "Bricolage Grotesque"


def test_qt_fonts():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    fams = D.register_qt_fonts()
    assert {"Geist", "Bricolage Grotesque", "JetBrains Mono"} <= set(fams), fams


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                import traceback
                fails += 1
                print("FAIL", name, repr(e))
                traceback.print_exc()
    print("alle Tests bestanden" if not fails else f"{fails} Test(s) fehlgeschlagen")
    sys.exit(1 if fails else 0)
