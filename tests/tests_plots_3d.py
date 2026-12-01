#!/usr/bin/env python3
"""
Tests für die Zeichnungen SW 1–6 (grafik/plots_3d.py), die Notation aus
Folien/Notizen und die ergänzten Aufgaben. Start: python3 tests/tests_plots_3d.py
"""
import os
import sys


os.environ["MPLBACKEND"] = "Agg"
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))   # Elternordner des Pakets lialkit

from matplotlib.figure import Figure  # noqa: E402

from lialkit import (Line, Matrix, Vector, lu, plot_abbildung_3d, plot_determinante,  # noqa: E402
                     plot_gauss_ebenen, plot_gerade_ebene, plot_inverse, plot_kreuzprodukt,
                     plot_linearkombination, plot_lr, spat, spiegelung_achse_weg)
from lialkit.aufgaben.exercises import aufgabe, loese  # noqa: E402
from lialkit.grafik.plots_3d import _ebene_im_wuerfel, _gleichung, _loesungsmenge_3d  # noqa: E402


def _mpl(fig):
    assert isinstance(fig, Figure) and fig.axes
    fig.canvas.draw()
    return fig


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


# -- Gauss als Ebenen (SW 2) ------------------------------------------------

def test_gauss_drei_faelle():
    # SW 2, Folie 14–16 / Aufgabe 3: Lösungsmenge {(1, 3, −1)}
    Ab = aufgabe("SW2.3").data["A|b"]
    art, x = _loesungsmenge_3d(Ab)
    assert art == "unique" and x == [1.0, 3.0, -1.0]
    _mpl(plot_gauss_ebenen(Ab))
    art, (p, ri) = _loesungsmenge_3d(Matrix([[1, 1, 1, 3], [1, -1, 0, 0], [2, 0, 1, 3]], True))
    assert art == "infinite" and len(ri) == 1
    assert _loesungsmenge_3d(Matrix([[1, 1, 1, 3], [1, 1, 1, 5], [1, -1, 0, 0]], True))[0] == "none"
    for rows in ([[1, 1, 1, 3], [1, -1, 0, 0], [2, 0, 1, 3]], [[1, 1, 1, 3], [1, 1, 1, 5], [1, -1, 0, 0]],
                 [[1, 1, 1, 3], [2, 2, 2, 6], [3, 3, 3, 9]]):
        _mpl(plot_gauss_ebenen(Matrix(rows, True)))
    assert "genau eine" in plot_gauss_ebenen(Ab).axes[0].get_title(loc="left")
    assert raises(ValueError, plot_gauss_ebenen, Matrix([[1, 2, 3], [4, 5, 6]], True))


def test_gauss_hilfen():
    assert _gleichung([6, -1, -1], 4) == "6x − y − z = 4"          # Schreibweise Folie 14
    assert _gleichung([0, 1, 10], -6) == "y + 10z = −6"
    vieleck = _ebene_im_wuerfel([0, 0, 1], 0.0, -1, 1)               # z = 0 schneidet den Würfel im Quadrat
    assert len(vieleck) == 4 and all(abs(p[2]) < 1e-12 for p in vieleck)


# -- SW 1 --------------------------------------------------------------------

def test_gerade_ebene_und_linearkombination():
    ex = aufgabe("SW1.4")
    fig = _mpl(plot_gerade_ebene(ex.data["g"], ex.data["E"]))
    assert "λ = −1/8" in fig.axes[0].get_title(loc="left")         # S = (3/4, 5/8, 13/2)
    _mpl(plot_linearkombination([(4, 1), (1, 2), (-1, 3)], [3, -2, 1], ["a", "b", "c"]))   # Folie 17
    _mpl(plot_linearkombination([(1, 0, 0), (0, 1, 0)], [3, 2], ["e1", "e2"]))              # Notiz SW 6
    assert raises(ValueError, plot_linearkombination, [(1, 0)], [1, 2])


def test_line_notation():
    g = Line((1, 1), (2, 1))                                        # SW1.3: g: r = p + λu
    assert g.u == g.d == Vector([2, 1])
    r = loese("SW1.3")
    assert "\\lambda u" in r.steps[0].detail and "q + \\mu v" in r.steps[0].detail


# -- SW 3 bis 6 ------------------------------------------------------------------

def test_det_lr_inverse_abbildung():
    fig = _mpl(plot_determinante([[4, 3], [8, 7]]))                 # SW4.1b: det B = 4
    assert "= 4" in fig.axes[0].get_title(loc="left")
    _mpl(plot_determinante([[1, 0, 0], [1, 1, 0], [1, 1, 1]]))      # SW4.1d: det D = 1
    _mpl(plot_kreuzprodukt((2, -3, 6), (-1, 4, 8)))                 # SW1.5
    _mpl(plot_lr([[2, 6, 2], [-3, -8, 0], [4, 9, 2]]))              # SW3.1b
    _mpl(plot_lr([[0, 1, 1], [1, 2, 1], [2, 7, 9]]))                # SW3, Folie 21 (Zeilentausch)
    _mpl(plot_inverse([[3, 4], [5, 7]]))                            # SW4.2c
    assert len(plot_inverse([[1, 2], [3, 6]]).axes) == 1            # SW4.3 singulär: nur Hinweg
    _mpl(plot_inverse([[1, 0, 0], [1, 1, 0], [1, 1, 1]]))
    _mpl(plot_abbildung_3d([[1, 1, 0], [0, 1, 0], [0, 0, 2]]))
    _mpl(plot_abbildung_3d([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [[0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 1]]))
    assert raises(ValueError, plot_determinante, [[1, 2, 3, 4]] * 4)


def test_notation_rechenwege():
    steps = lu([[2, 6, 2], [-3, -8, 0], [4, 9, 2]]).steps           # SW 3, Folie 18: E21, E31, E32
    assert [s.title for s in steps if "eliminieren" in s.title][0].endswith("(E21)")
    assert any("(E32)" in s.title for s in steps)
    swap = [s.title for s in lu([[0, 1, 1], [1, 2, 1], [2, 7, 9]]).steps if "tausch" in s.title]
    assert swap == ["Zeilentausch Zeile 1 ↔ Zeile 2"]
    sw = spiegelung_achse_weg(30)                                    # Notiz SW 6: S = R(φ)S_xR(−φ)
    assert sw.steps[0].items[0][0] == r"R(-\varphi)" and dict(sw.highlights).get("S") is not None
    det_schritt = spat([1, 0, 0], [1, 1, 0], [0, 0, 2]).steps[-1]  # SW 4, Folie 22: Spalten a, b, c
    assert det_schritt.detail.startswith(r"\det\begin{pmatrix}1 & 1 & 0")


# -- Ergänzte Aufgaben ------------------------------------------------------------

def test_ergaenzte_aufgaben():
    assert dict(loese("SW1.1a").highlights) == {k: "✓" for k in
                                                ("V1", "V2", "V3", "V4", "S1", "S2", "S3", "S4")}
    for k in ("SW1.1b", "SW1.1c", "SW2.1", "SW2.2"):
        assert raises(ValueError, loese, k) and "Keine Musterlösung" in aufgabe(k).note
    assert dict(loese("SW3.2a").highlights)["x"] == Vector([1, 3, -1])     # = SW2, Folie 16
    x = dict(loese("SW3.2b").highlights)["x"]
    assert Matrix([[1, 1, 2], [-1, -2, 3], [3, -7, 4]]) @ x == Vector([8, 1, 10])
    assert "Matrix B" in aufgabe("SW4.1b").title and "Matrix C" in aufgabe("SW4.2c").title


# -- Manim-Aufträge (ohne Render) ----------------------------------------------------

def test_anim_jobs():
    from lialkit.grafik import anim
    from lialkit.grafik.anim_3d import job_from_determinante, job_from_gauss_ebenen
    assert anim._BUILDERS["gauss_ebenen"] == anim._BUILDERS["det_volumen"] == "_build_3d_scenes"
    assert anim.SCENE_NAMES["det_volumen"] == "DetVolumenScene"
    job = job_from_gauss_ebenen(aufgabe("SW2.3").data["A|b"])
    assert job.vector_labels[2:] == ["S"] and job.vectors[2] == [1.0, 3.0, -1.0]
    assert "S(1, 3, −1)" in job.vector_note
    again = anim.AnimationJob.from_json(job.to_json())
    assert again.matrix == job.matrix and again.scene == "gauss_ebenen"
    linie = job_from_gauss_ebenen(Matrix([[1, 1, 1, 3], [1, -1, 0, 0], [2, 0, 1, 3]], True))
    assert linie.vector_labels[2:] == ["p", "u"]
    assert job_from_gauss_ebenen(Matrix([[1, 1, 1, 3], [1, 1, 1, 5], [1, -1, 0, 0]], True)).vector_labels == ["", ""]
    d = job_from_determinante([[1, 0, 0], [1, 1, 0], [1, 1, 1]])     # SW4.1d: det D = 1
    assert d.vectors[0] == [1.0, 1.0, 1.0] and "det(A) = 1" in d.vector_note
    assert raises(ValueError, job_from_determinante, [[1, 2], [3, 4]])


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as exc:                                   # noqa: BLE001
                failed += 1
                print("FAIL", name, repr(exc))
    print(f"{failed} Test(s) fehlgeschlagen" if failed else "alle Tests bestanden")
    sys.exit(1 if failed else 0)
