#!/usr/bin/env python3
"""Tests für SW 12 (Singulärwertzerlegung I). Aufruf: python3 tests/tests_svd.py"""
import math
import os
import sys
from fractions import Fraction

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

import numpy as np

import lialkit as lk
from lialkit.aufgaben.exercises import aufgabe, liste, loese
from lialkit.grafik import anim
from lialkit.grafik.plots_svd import (plot_bildkompression, plot_singulaerwerte, plot_svd_abbildung,
                                      plot_svd_kugel)
from lialkit.rechnen.core import Matrix
from lialkit.rechnen.eigen import charakteristisches_polynom
from lialkit.rechnen.svd import (_eigenwerte, bildkompression, rang_k_approximation,
                                 singulaerwertzerlegung, testbild)

FAILS = []
F = Fraction
W2, W5, W10 = 1 / math.sqrt(2), 1 / math.sqrt(5), 1 / math.sqrt(10)


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FEHLER:", msg)


def nah(M, erwartet, tol=1e-4):
    a = np.array([[float(x) for x in r] for r in M.rows]) if isinstance(M, Matrix) else np.array(M, float)
    return a.shape == np.shape(erwartet) and np.allclose(a, erwartet, atol=tol)


def zerlegung_ok(r):
    U, S, V = (np.array([[float(x) for x in row] for row in M.rows]) for M in (r.U, r.S, r.V))
    A = np.array([[float(x) for x in row] for row in r.A.rows])
    return (np.allclose(U @ S @ V.T, A) and np.allclose(U.T @ U, np.eye(len(U)))
            and np.allclose(V.T @ V, np.eye(len(V))))


print("Folien 15 bis 19: A = (4 4; −3 3)")
r = singulaerwertzerlegung([[4, 4], [-3, 3]])
check(r.AtA == Matrix([[25, 7], [7, 25]]), "AᵀA (Folie 15)")
check(charakteristisches_polynom(r.AtA).koeffizienten == [1, -50, 576], "λ² − 50λ + 576 (Folie 15)")
check(r.eigenwerte == [32, 18], "λ₁ = 32, λ₂ = 18")
check(nah([r.sigma], [[math.sqrt(32), math.sqrt(18)]]), "σ = 4√2, 3√2 (Folie 16)")
check(r.U == Matrix([[1, 0], [0, -1]]), "U = (1 0; 0 −1) exakt (Folie 17)")
check(nah(r.V, [[W2, W2], [W2, -W2]]), "V = 1/√2 (1 1; 1 −1) (Folie 16)")
check(r.V_tex.count(r"\frac{1}{\sqrt{2}}") == 4, "V symbolisch mit 1/√2")
check(r"\sqrt{32} = 4\sqrt{2}" in r.latex(), "σ₁ = √32 = 4√2 im Rechenweg")
check(r.AAt == Matrix([[32, 0], [0, 18]]), "AAᵀ diagonal (Folie 17)")
check(zerlegung_ok(r), "UΣVᵀ = A, U und V orthogonal")
check(sum(r.summanden[1:], r.summanden[0]) == r.A, "Rang-1-Summe exakt = A")

print("Folien 20 bis 24: A = (3 2 2; 2 3 −2)")
r = singulaerwertzerlegung([[3, 2, 2], [2, 3, -2]])
check(r.AAt == Matrix([[17, 8], [8, 17]]), "AAᵀ (Folie 20)")
check(r.AtA == Matrix([[13, 12, 2], [12, 13, -2], [2, -2, 8]]), "AᵀA (Folie 22)")
check(r.sigma == [5, 3] and r.S == Matrix([[5, 0, 0], [0, 3, 0]]), "Σ = (5 0 0; 0 3 0) (Folie 21)")
check(nah(r.U, [[W2, W2], [W2, -W2]]), "U = 1/√2 (1 1; 1 −1) (Folie 21)")
s18 = 1 / math.sqrt(18)
check(nah(r.V, [[W2, s18, 2 / 3], [W2, -s18, -2 / 3], [0, 4 * s18, -1 / 3]]), "V wie Folie 23")
check([e.w for e in r.v] == [[1, 1, 0], [1, -1, 4], [2, -2, -1]], "v₁, v₂, v₃ ganzzahlig wie Folie")
check(r.V[0][2] == F(2, 3) and r.V[2][2] == F(-1, 3), "v₃ = 1/3 (2, −2, −1) exakt")
check(zerlegung_ok(r), "Kontrolle UΣVᵀ = A (Folie 24)")

print("Aufgabe 1: A = (2 2; 1 1)")
r = loese("SW12.1")
check(r.AtA == Matrix([[5, 5], [5, 5]]) and r.eigenwerte == [10, 0], "AᵀA, λ = 10, 0")
check(r.r == 1 and nah(r.S, [[math.sqrt(10), 0], [0, 0]]), "Σ = (√10 0; 0 0), Rang 1")
check(nah(r.V, [[W2, W2], [W2, -W2]]), "V = 1/√2 (1 1; 1 −1)")
check(nah(r.U, [[2 * W5, W5], [W5, -2 * W5]]), "U = 1/√5 (2 1; 1 −2)")
check(r.summanden == [r.A], "Eine Rang-1-Matrix reicht")

print("Aufgabe 2: A = (1 2; 3 6)")
r = loese("SW12.2")
check(r.AtA == Matrix([[10, 20], [20, 40]]) and r.eigenwerte == [50, 0], "λ = 50, 0")
check(nah(r.V, [[W5, 2 * W5], [2 * W5, -W5]]), "V = 1/√5 (1 2; 2 −1)")
check(nah(r.U, [[W10, 3 * W10], [3 * W10, -W10]]), "U = 1/√10 (1 3; 3 −1)")
u1 = np.array(r.u[0].num)
AAt = np.array([[float(x) for x in row] for row in r.AAt.rows])
check(np.allclose(AAt @ u1, 50 * u1) and abs(np.linalg.norm(u1) - 1) < 1e-12, "u₁ Eigenvektor von AAᵀ, Länge 1")
t = r.teilraeume
check([e.w for e in t["C(A)"]] == [[1, 3]] and [e.w for e in t["N(A^T)"]] == [[3, -1]]
      and [e.w for e in t["C(A^T)"]] == [[1, 2]] and [e.w for e in t["N(A)"]] == [[2, -1]], "vier Teilräume")
check(r.approximation(1) == r.A and r.approximation(0) == Matrix([[0, 0], [0, 0]]), "Approximation k = 0, 1")

print("Aufgabe 3: A = (1 1 0; 0 1 1)")
r = loese("SW12.3")
check(r.AAt == Matrix([[2, 1], [1, 2]]) and r.eigenwerte == [3, 1], "AAᵀ, λ = 3, 1")
check((r.U.m, r.S.shape, r.V.n) == (2, (2, 3), 3), "Grössen U 2×2, Σ 2×3, V 3×3")
check([e.w for e in r.v] == [[1, 2, 1], [1, 0, -1], [1, -1, 1]], "v₁, v₂, v₃ wie Lösung (v₃ korrigiert)")
check(nah(r.U, [[W2, W2], [W2, -W2]]), "U = 1/√2 (1 1; 1 −1)")
h = F(1, 2)
check(r.summanden == [Matrix([[h, 1, h], [h, 1, h]]), Matrix([[h, 0, -h], [-h, 0, h]])],
      "Rang-1-Matrizen wie Lösung 3")
check("Druckfehler" in aufgabe("SW12.3").note, "Hinweis auf Druckfehler in V")

print("Aufgabe 4: A = (2 4; 1 3; 0 0; 0 0)")
r = loese("SW12.4")
check(not r.exakt and r.r == 2, "irrationale Eigenwerte, Rang 2")
check(nah([r.eigenwerte], [[15 + math.sqrt(221), 15 - math.sqrt(221)]], 1e-9), "λ = 15 ± √221")
check(r"15 + \sqrt{221}" in r.latex(), "λ symbolisch im Rechenweg")
check(nah([r.sigma], [[5.46499, 0.36597]], 1e-5), "σ₁ = 5.4650, σ₂ = 0.36597")
check(nah(np.abs(np.array([[float(x) for x in row] for row in r.U.rows])),
          [[0.81742, 0.57605, 0, 0], [0.57605, 0.81742, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]), "|U| wie Lösung")
check(nah(np.abs(np.array([[float(x) for x in row] for row in r.V.rows])),
          [[0.40455, 0.91451], [0.91451, 0.40455]]), "|V| wie Lösung")
check(zerlegung_ok(r) and r.fehler < 1e-12, "UΣVᵀ = A numerisch")

print("Aufgabe 5: symmetrisch")
r = loese("SW12.5")
check(r.U == r.V and r.sigma == [32, 18], "U = V, σ = λ für (25 7; 7 25)")
r = singulaerwertzerlegung([[1, 2], [2, 1]])           # λ = 3, −1: σ = |λ|
check(r.sigma == [3, 1] and r.U != r.V and zerlegung_ok(r), "negativer Eigenwert: σ = |λ|, U ≠ V")

print("Eigenwerte, Randfälle")
check([e[1] for e in _eigenwerte(Matrix([[2, 0, 0], [0, 2, 0], [0, 0, 0]]))] == [2, 2, 0], "doppelter Eigenwert")
r = singulaerwertzerlegung([[1, 0], [0, 1], [0, 0]])
check(r.U == Matrix.identity(3) and r.V == Matrix.identity(2) and zerlegung_ok(r), "doppeltes λ = 1, U ergänzt")
r = singulaerwertzerlegung([[0, 0], [0, 0]])
check(r.r == 0 and zerlegung_ok(r), "Nullmatrix")
r = singulaerwertzerlegung([[1, 2, 0], [2, 0, 2], [0, 2, 1]])
check(zerlegung_ok(r), "3×3 mit irrationalen Werten")

print("Folie 8: Bildkompression")
k = bildkompression(49, 83, 10)
check((k.werte_U, k.werte_V, k.werte_Sigma, k.total, k.original) == (490, 830, 10, 1330, 4067), "490 + 830 + 10 = 1330")
check(round(float(k.faktor), 3) == 0.327 and k.faktor == F(1330, 4067), "Faktor 1330/4067 = 0.327")
try:
    bildkompression(49, 83, 50)
    check(False, "r > min(m, n) abgelehnt")
except ValueError:
    pass
B = testbild()
check(B.shape == (49, 83) and np.linalg.matrix_rank(B) == 49, "Testbild 49×83, Rang 49 (Folie 7)")
fehler = [np.linalg.norm(B - rang_k_approximation(B, k)) for k in (5, 10, 15, 20, 25, 49)]
check(all(a > b for a, b in zip(fehler, fehler[1:])) and fehler[-1] < 1e-9, "Fehler fällt mit k, k = r exakt")

print("Exporte, Aufgaben, Animation")
check(lk.svd is lk.singulaerwertzerlegung and "singulaerwertzerlegung" in lk.__all__, "Exporte")
check(liste("SW12") == ["SW12.1", "SW12.2", "SW12.3", "SW12.4", "SW12.5", "SW12.F15", "SW12.F20"], "Aufgabenliste")
for key in liste("SW12"):
    for kw in ({}, {"weg": False}, {"decimal": True}):
        res = loese(key, **kw)
        check(bool(repr(res) and res.latex() and res._repr_html_()), f"{key} rendert")
job = anim.job_from_svd([[4, 4], [-3, 3]])
check(job.scene == "svd" and anim.SCENE_NAMES["svd"] == "SVDScene"
      and anim._BUILDERS["svd"] == "_build_svd_scenes" and job.vectors[2] == [1.0, 0.0], "Szene svd")
check(anim.AnimationJob.from_json(job.to_json()).vectors == job.vectors, "Auftrag JSON")
try:
    anim.job_from_svd([[1, 2, 3]])
    check(False, "Animation nur 2×2")
except ValueError:
    pass

print("Zeichnungen")
for fig in (plot_svd_abbildung([[4, 4], [-3, 3]]), plot_svd_kugel([[3, 1, 0], [1, 2, 1], [0, 1, 1]]),
            plot_bildkompression(), plot_singulaerwerte(), plot_singulaerwerte(Matrix([[2, 2], [1, 1]]))):
    check(len(fig.axes) >= 2, "Figur hat Felder")
try:
    plot_svd_abbildung([[1, 2, 3], [4, 5, 6]])
    check(False, "Kreisbild nur 2×2")
except ValueError:
    pass
from matplotlib.figure import Figure
figs = {"abbildung": plot_svd_abbildung([[4, 4], [-3, 3]]), "kugel": plot_svd_kugel([[3, 1, 0], [1, 2, 1], [0, 1, 1]]),
        "kompression": plot_bildkompression(), "spektrum": plot_singulaerwerte()}
for name, fig in figs.items():
    check(isinstance(fig, Figure) and len(fig.axes) >= 1, f"{name}: Figure mit Achsen")
for name, fig in figs.items():                                          # App-Karte: höchstens 7.5 Zoll breit
    check(fig.get_figwidth() <= 7.5, f"{name}: Breite {fig.get_figwidth():.2f} Zoll <= 7.5")
check(len(figs["abbildung"].axes) == 4 and len(figs["kugel"].axes) == 2, "vier Felder bzw. zwei 3D-Achsen")
for A in ([[1, 1], [2, 2]], [[0, 0], [0, 0]], [[0, 1], [1, 0]]):        # singulär, Null, Spiegelung
    check(isinstance(plot_svd_abbildung(A), Figure), f"Abbildung rendert für {A}")
check(isinstance(plot_svd_kugel([[1, 0, 0], [0, 1, 0], [0, 0, 0]]), Figure), "Kugel mit Rang 2 rendert")
check(plot_svd_abbildung([[4, 4], [-3, 3]], titel="Test", groesse=2.5)._suptitle.get_text() == "Test", "Titel-Argument")
fig = plot_bildkompression(np.random.default_rng(1).random((6, 9)), ks=(1, 3, 20), groesse=2.0)
check(isinstance(fig, Figure), "Kompression: eigenes Bild, k grösser als Rang")
check(isinstance(plot_singulaerwerte([[1, 2], [2, 1]], k=1), Figure) and isinstance(plot_singulaerwerte(k=None), Figure),
      "Spektrum: kleine Matrix, k = 1 / None")
for bad in (lambda: plot_svd_kugel([[1, 2], [3, 4]]), lambda: plot_svd_abbildung([[1, 2], [3, 4], [5, 6]])):
    try:
        bad()
        check(False, "ungültige Grösse abgelehnt")
    except ValueError:
        pass

print("FEHLER:" if FAILS else "Alles grün.", len(FAILS))
sys.exit(1 if FAILS else 0)
