#!/usr/bin/env python3
"""Tests für SW 11 (Diagonalisierung, Spektralsatz). Aufruf: python3 tests/tests_diagonalisierung.py"""
import os
import sys
import tempfile
from fractions import Fraction as F

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

import lialkit as lk
from lialkit.aufgaben.exercises import liste, loese
from lialkit.grafik import anim
from lialkit.grafik.plots_diagonalisierung import (plot_diagonalisierung, plot_potenzfolge,
                                                   plot_quadratische_form, plot_quadratische_form_3d)
from lialkit.rechnen.core import Matrix, Vector
from lialkit.rechnen.diagonalisierung import (FIBONACCI_A, PAGERANK_A, aehnlich, diagonalisieren,
                                              markov, matrixprodukt_drei_arten, positiv_definit,
                                              potenz, quadratische_form)

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FEHLER:", msg)


print("Folie 8/9: quadratische Form, [1 2; 2 4] semi-definit")
check(quadratische_form([[1, 2], [2, 4]]) == "x₁² + 4x₁x₂ + 4x₂²", "xᵀAx = x₁² + 4x₁x₂ + 4x₂²")
r = positiv_definit([[1, 2], [2, 4]])
check(r.art == "positiv semi-definit" and r.form([-2, 1]) == 0, "semi-definit, x = [−2, 1]ᵀ gibt 0")
check(r.eigenwerte == [5, 0] and r.quadratisch_ergaenzt.startswith("(x₁ + 2x₂)²"), "λ = 5, 0; (x₁ + 2x₂)²")

print("Aufgabe 1 und 2: positiv definit")
check(not positiv_definit([[1, 2], [2, 1]]).ist_positiv_definit, "A₁ nicht positiv definit")
check(positiv_definit([[1, 2], [2, 1]]).oben_links_determinanten == [1, -3], "ac − b² = −3 (Lösung 1)")
r = positiv_definit([[1, -2], [-2, 6]])
check(r.ist_positiv_definit and r.pivots == [1, 2], "Pivots 1, 2 (Lösung 2.1)")
check(r.oben_links_determinanten == [1, 2], "Determinanten 1, 2 (Lösung 2.2)")
check(abs(sum(r.eigenwerte) - 7) < 1e-9 and abs(r.eigenwerte[0] * r.eigenwerte[1] - 2) < 1e-9, "λ₁ + λ₂ = 7, λ₁λ₂ = 2")
check(r.quadratische_form == "x₁² − 4x₁x₂ + 6x₂²" and r.quadratisch_ergaenzt == "(x₁ − 2x₂)² + 2x₂²",
      "xᵀAx = (x₁ − 2x₂)² + 2x₂² (Lösung 2.4)")
check(positiv_definit([[-1, 0], [0, -2]]).art == "negativ definit", "negativ definit")
try:
    positiv_definit([[1, 2], [3, 4]])
    check(False, "nicht symmetrisch: kein ValueError")
except ValueError:
    pass

print("Folie 10: AᵀA positiv definit")
A = Matrix([[1, 1], [1, 2], [1, 2]])
check(positiv_definit(A.T @ A).ist_positiv_definit and loese("SW11.F10").ist_positiv_definit, "AᵀA")

print("Folie 5 und Aufgabe 3: Diagonalisierung")
r = diagonalisieren([[5, 3], [3, 5]])
check(r.eigenwerte == [8, 2] and r.eigenvektoren == [Vector([1, 1]), Vector([1, -1])], "λ = 8, 2 (Folie 5)")
r = diagonalisieren([[2, 1], [6, 1]])
check(r.charakteristisches_polynom == "λ² − 3λ − 4", "λ² − 3λ − 4")
check(r.eigenwerte == [4, -1], "λ₁ = 4, λ₂ = −1")
check(r.eigenvektoren == [Vector([1, 2]), Vector([1, -3])], "x₁ = [1, 2]ᵀ, x₂ = [1, −3]ᵀ")
check(r.V @ r.Lambda @ r.V_inv == r.A and r.V_inv @ r.A @ r.V == r.Lambda, "A = VΛV⁻¹, Λ = V⁻¹AV")
check(abs(r.V_normiert[0][0] - 1 / 5 ** 0.5) < 1e-9 and abs(r.V_normiert[1][1] + 3 / 10 ** 0.5) < 1e-9,
      "V normiert wie Lösung 3")
check("1/√5" in r.steps[2].note and "1/√10" in r.steps[3].note, "Normierung im Rechenweg")

print("Aufgabe 4: keine reellen Eigenwerte")
r = loese("SW11.4")
check(r.komplex and not r.diagonalisierbar and r.charakteristisches_polynom == "λ² − 6/5λ + 1", "λ² − 6/5λ + 1")
check(abs(r.eigenwerte[0] - complex(0.6, 0.8)) < 1e-9, "λ = 3/5 ± 4/5 i")
check("3/5 ± 4/5·√−1" in r.steps[1].note and "TODO" in r.steps[2].note, "Exakte Form und TODO Winkel")

print("Folie 15: Jordan-Form")
r = diagonalisieren([[2, 1], [0, 2]])
check(not r.diagonalisierbar and r.M == Matrix.identity(2) and r.J == Matrix([[2, 1], [0, 2]]), "M = I, J = A")
r = diagonalisieren([[0, 2], [-2, 4]])
check(r.J == Matrix([[2, 1], [0, 2]]) and r.A @ r.M == r.M @ r.J, "AM = MJ")

print("Folie 18, Aufgaben 5 und 6: ähnliche Matrizen")
r = loese("SW11.5")
check(r.aehnlich and r.M == Matrix([[0, 1], [-1, 0]]), "Lösung 5: M = [0 1; −1 0]")
r = aehnlich([[1, 1], [1, 1]], [[1, -1], [-1, 1]])
check(r.aehnlich and lk.inverse(r.M).inverse @ r.A @ r.M == r.B, "M gefunden: B = M⁻¹AM")
for B in ([[2, 0], [0, 4]], [[2, 0], [3, 4]], [[4, 0], [0, 2]], [[0, 2], [-4, 6]]):
    check(aehnlich([[2, 3], [0, 4]], B).aehnlich, f"[2 3; 0 4] ~ {B} (Folie 18)")
check(aehnlich([[2, 1], [0, 2]], [[0, 2], [-2, 4]]).aehnlich, "Jordan-Matrizen ähnlich (Folie 18)")
check(aehnlich([[2, 0], [0, 2]], [[2, 1], [0, 2]]).aehnlich is False, "I·2 nicht ähnlich zu Jordan-Block")
check(aehnlich([[1, 0], [0, 2]], [[1, 0], [0, 3]]).aehnlich is False, "verschiedene Eigenwerte")
check("M = FG" in loese("SW11.6").summary, "Lösung 6: M = FG")

print("Folien 20 bis 25, Aufgabe 7: Potenzen")
r = potenz([[5, 1], [0, 4]], 3)
check(r.formel == [["5^k", "5^k − 4^k"], ["0", "4^k"]], "Aᵏ = [5ᵏ, 5ᵏ − 4ᵏ; 0, 4ᵏ] (Lösung 7)")
check(r.Ak == Matrix([[125, 61], [0, 64]]), "A³")
d = diagonalisieren([[5, 1], [0, 4]])
check(d.eigenvektoren == [Vector([1, 0]), Vector([1, -1])], "x₁ = [1, 0]ᵀ, x₂ = [1, −1]ᵀ (Lösung 7)")
check(potenz([[2, 1], [0, 2]], 2).Ak == Matrix([[4, 4], [0, 4]]), "A² = [4 4; 0 4] (Folie 21)")
r = potenz([[1, 0], [-1, 2]], 100)
check(r.Ak == Matrix([[1, 0], [1 - 2 ** 100, 2 ** 100]]) and r.formel == [["1", "0"], ["1 − 2^k", "2^k"]],
      "A¹⁰⁰ = [1 0; 1 − 2¹⁰⁰, 2¹⁰⁰] (Folie 22, Notizen S. 15)")
check(r.V == Matrix([[0, 1], [1, 1]]) and r.Lambda_k[0][0] == 2 ** 100, "V wie Folie 22 (λ = 2 zuerst)")
r = potenz(FIBONACCI_A, 100, [1, 0])
check(r.uk == Vector([573147844013817084101, 354224848179261915075]), "u₁₀₀ = [F₁₀₁, F₁₀₀]")
check(abs(float(r.uk[1]) - 3.54e20) < 0.01e20, "F₁₀₀ ≈ 3.54 · 10²⁰ (Folie 24)")
check(abs(float(diagonalisieren(FIBONACCI_A).eigenwerte[0]) - (1 + 5 ** 0.5) / 2) < 1e-9, "λ₁ = (1 + √5)/2")
check(abs(diagonalisieren(FIBONACCI_A).eigenvektoren[0][1] - 1) < 1e-9, "x₁ = [λ₁, 1]ᵀ")
r = potenz([[1, 2], [1, 0]], 5, [1, 0])
check(r.c == Vector([F(1, 3), F(1, 3)]), "c₁ = c₂ = 1/3 (Folie 25)")
check(r.formel_u[1] == "1/3·2^k − 1/3·(−1)^k" and r.uk[1] == (2 ** 5 + 1) // 3, "Fₖ = (2ᵏ − (−1)ᵏ)/3")

print("Folien 26/27: Markov")
r = markov(PAGERANK_A, [1, 0, 0, 0])
check(r.stationaer == Vector([F(12, 31), F(4, 31), F(9, 31), F(6, 31)]), "x∞ = [12, 4, 9, 6]/31")
check(all(abs(float(a) - b) < 1e-5 for a, b in zip(r.iterationen[20], [0.38709, 0.12903, 0.29032, 0.19355])), "x₂₀")
check(abs(r.fehler[0] - 1.15) < 0.01 and abs(r.fehler[19] - 1.18e-5) < 0.01e-5, "err k = 1 und k = 20 (Folie 27)")
check(PAGERANK_A @ r.stationaer == r.stationaer, "Ax = x")
try:
    markov([[1, 1], [0, 1]], [1, 0])
    check(False, "keine Markov-Matrix: kein ValueError")
except ValueError:
    pass

print("Aufgabe 8: Matrixprodukt auf drei Arten")
r = matrixprodukt_drei_arten([[1, 0], [2, 1]], [[2, 4], [0, 3]])
check(r.highlights[0][1] == Matrix([[2, 4], [4, 11]]), "AB = [2 4; 4 11]")
check(r.dyaden == [Matrix([[2, 4], [4, 8]]), Matrix([[0, 0], [0, 3]])] and all(D.rank() <= 1 for D in r.dyaden),
      "Rang-1-Summanden (Lösung 8)")

print("Aufgaben, Anzeige, Export")
keys = liste("SW11")
check({"SW11.1a", "SW11.1b", "SW11.2", "SW11.3", "SW11.4", "SW11.5", "SW11.6", "SW11.7", "SW11.8"} <= set(keys),
      "alle Aufgaben des Blatts")
for k in keys:
    res = loese(k)
    check(res.latex() and res._repr_html_() and repr(res), f"{k} zeigt sich an")
check(lk.diagonalisieren is diagonalisieren and "positiv_definit" in lk.info(), "Export und info()")

print("Zeichnungen und Animation")
with tempfile.TemporaryDirectory() as tmp:
    for name, fig in (("q", plot_quadratische_form([[1, -2], [-2, 6]])),
                      ("h", plot_quadratische_form([[1, 2], [2, 1]])),
                      ("s", plot_quadratische_form_3d()),
                      ("e", plot_quadratische_form_3d([[2, -1, 0], [-1, 2, -1], [0, -1, 2]])),
                      ("p", plot_potenzfolge()), ("d", plot_diagonalisierung())):
        path = os.path.join(tmp, name + ".png")
        fig.savefig(path, dpi=40)
        check(os.path.getsize(path) > 2000, f"PNG {name}")
job = anim.job_from_diagonalisierung([[2, 1], [6, 1]])
check(job.scene == "diag" and job.vectors == [[1.0, 2.0], [1.0, -3.0]] and job.vector_labels == ["4", "-1"], "Auftrag diag")
check(anim.SCENE_NAMES["diag"] == "DiagScene" and anim._BUILDERS["diag"] == "_build_diag_scenes", "Szene registriert")
check(anim.AnimationJob.from_json(job.to_json()).vectors == job.vectors, "JSON")
try:
    anim.job_from_diagonalisierung([[2, 1], [0, 2]])
    check(False, "Jordan-Block: kein ValueError")
except ValueError:
    pass

print()
if FAILS:
    print(f"{len(FAILS)} FEHLER")
    sys.exit(1)
print("Alle Tests bestanden.")
