#!/usr/bin/env python3
"""Tests für SW 10 (Eigenwerte, Eigenvektoren, Spektralzerlegung). Aufruf: python3 tests/tests_eigen.py"""
import math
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
from lialkit.grafik.anim_eigen import job_from_eigen
from lialkit.rechnen.core import Matrix, Vector
from lialkit.rechnen.eigen import (charakteristisches_polynom, eigenwert_eigenschaften,
                                   eigenwerte, spektralzerlegung, wurzel_tex)

FAILS = []
R2 = 1 / math.sqrt(2)


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FEHLER:", msg)


def nahv(v, soll, tol=1e-9):
    return v is not None and all(abs(float(a) - b) < tol for a, b in zip(v, soll))


def nahm(M, soll, tol=1e-9):
    return all(abs(float(M[i][j]) - soll[i][j]) < tol for i in range(len(soll)) for j in range(len(soll)))


print("Folien 4, 9, 10: A = (2 1; 1 2)")
e = eigenwerte([[2, 1], [1, 2]])
check(charakteristisches_polynom([[2, 1], [1, 2]]).koeffizienten == [1, -4, 3], "λ² − 4λ + 3")
check(e.eigenwerte == [3, 1], "λ1 = 3, λ2 = 1")
check(e.richtungen == [Vector([1, 1]), Vector([1, -1])], "x1 = (1, 1), x2 = (1, −1)")
check(any("(\\lambda - 3)(\\lambda - 1)" in s.detail for s in e.steps), "Faktorform (λ − 3)(λ − 1)")
check(any("2 \\pm 1" in s.detail for s in e.steps), "pq-Formel 2 ± 1 (Notizen)")
check(any("x1 = -t1" in s.detail or "x1 = t1" in s.detail for s in e.steps), "Gauss-Parameterform")
check(e.symmetrisch and e.diagonalisierbar, "symmetrisch, diagonalisierbar")
Q = Matrix([[2, 1], [1, 2]]) @ Matrix([[0, 1, 1, 0], [0, 0, 1, 1]])
check(Q == Matrix([[0, 2, 3, 1], [0, 1, 3, 2]]), "Raute Q = AP (Folie 4, Notizen)")

print("Folien 11, 12, 14, 17: A = (1 3; 3 1)")
e = eigenwerte([[1, 3], [3, 1]])
check(e.eigenwerte == [4, -2], "λ1 = 4, λ2 = −2")
check(nahv(e.eigenvektoren[0], [R2, R2]) and nahv(e.eigenvektoren[1], [R2, -R2]), "x = 1/√2 (1, ±1)")
check(e.highlights[2][1] == r"\frac{1}{\sqrt{2}}(1, 1)^T", "Schreibweise 1/√2 (1, 1)ᵀ")
check(any("1 \\pm 3" in s.detail for s in e.steps), "λ1,2 = 1 ± 3")
k = e.steps[-1]
check("= -8 = 4 \\cdot (-2)" in k.detail and "= 2 = 4 + (-2)" in k.detail and k.note == "Stimmt.",
      "det = −8 = λ1λ2, spur = 2 = λ1 + λ2")

print("Folien 5: Identität und Spiegelung")
e = eigenwerte([[1, 0], [0, 1]])
check(e.eigenwerte == [1, 1] and e.richtungen == [Vector([1, 0]), Vector([0, 1])], "A = I: λ = 1 doppelt, alle Richtungen")
e = eigenwerte([[1, 0], [0, -1]])
check(e.eigenwerte == [1, -1] and e.richtungen == [Vector([1, 0]), Vector([0, 1])], "Spiegelung: (1,0) und (0,1)")

print("Folien 19–23: Spektralzerlegung von (1 3; 3 1)")
s = spektralzerlegung([[1, 3], [3, 1]])
check(s.Lambda == Matrix([[4, 0], [0, -2]]), "Λ = diag(4, −2)")
check(nahm(s.V, [[R2, R2], [R2, -R2]]), "V = (x1, x2)")
check(s.terme[0] == Matrix([[F(1, 2), F(1, 2)], [F(1, 2), F(1, 2)]]), "x1x1ᵀ = (1/2 1/2; 1/2 1/2) exakt")
check(s.terme[1] == Matrix([[F(1, 2), F(-1, 2)], [F(-1, 2), F(1, 2)]]), "x2x2ᵀ exakt")
check(s.terme[0].scaled(4) + s.terme[1].scaled(-2) == Matrix([[1, 3], [3, 1]]), "4·… − 2·… = A")
check(s.highlights[2][1] == Matrix([[2, 2], [2, 2]]) and s.highlights[3][1] == Matrix([[-1, 1], [1, -1]]),
      "Kontrolle Folie 23: (2 2; 2 2) − (1 −1; −1 1)")
check(nahm(s.V @ s.Lambda @ s.V.T, [[1, 3], [3, 1]]), "VΛVᵀ = A")
check(all(st.note != "ACHTUNG" for st in s.steps), "keine Warnung")
try:
    spektralzerlegung([[1, 4], [2, 3]])
    check(False, "unsymmetrische Matrix muss abgelehnt werden")
except ValueError:
    pass

print("Lösungen 1–6")
e = loese("SW10.1")
check(e.eigenwerte == [1, 0] and e.richtungen == [Vector([1, 1]), Vector([1, -1])], "Lösung 1: λ 1, 0")
check(dict(e.highlights)["Pa"] == Vector([2, 2]) and dict(e.highlights)["Pb"] == Vector([-1, -1]), "Pa, Pb")
check(charakteristisches_polynom([["0.5", "0.5"], ["0.5", "0.5"]]).koeffizienten == [1, -1, 0], "λ² − λ")
e = loese("SW10.2")
check(e.eigenwerte == [1, -1] and e.richtungen == [Vector([1, 1]), Vector([1, -1])], "Lösung 2")
e = loese("SW10.3")
check(e.eigenwerte == [5, -1] and e.richtungen == [Vector([1, 1]), Vector([2, -1])], "Lösung 3: 5, −1; (1,1), (2,−1)")
check(charakteristisches_polynom([[1, 4], [2, 3]]).koeffizienten == [1, -4, -5], "λ² − 4λ − 5")
check(nahv(e.eigenvektoren[1], [2 / math.sqrt(5), -1 / math.sqrt(5)]), "x2 = 1/√5 (2, −1)")
check(eigenwerte([[2, 4], [2, 4]]).eigenwerte == [6, 0], "A + I: 6, 0")
e = loese("SW10.4")
check(e.eigenwerte == [2, -3], "Lösung 4: 2, −3")
# Lösung 4 schreibt x2 = 1/√13 (−3, 2)ᵀ: dieselbe Gerade, Vorzeichen frei
check(e.richtungen[1] == Vector([3, -2]) and e.richtungen[1].parallel_to(Vector([-3, 2])), "x2 ∥ (−3, 2)")
check(Matrix([[-1, 3], [2, 0]]).power(2) == Matrix([[7, -3], [-2, 6]]), "A² = (7 −3; −2 6)")
check(sorted(eigenwerte([[7, -3], [-2, 6]]).eigenwerte) == [4, 9], "A²: 4, 9")
check(dict(e.highlights)[r"\lambda_{1}(A^2)"] == 4, "λ1² = 4 in Reihenfolge von A")
check(charakteristisches_polynom([[-1, 3], [2, 0]]).koeffizienten == [1, 1, -6], "λ² + λ − 6")
e = loese("SW10.5")
h = dict(e.highlights)
check(h["R"] == Matrix([[0, 1], [1, 0]]) and h["Px"] == Vector([2, 2]) and h["Rx"] == Vector([3, 1]),
      "R = 2P − I, Px = (2,2), Rx = (3,1)")
s = loese("SW10.6")
check(s.eigenwerte == [2, 4], "Lösung 6 aufsteigend: λ1 = 2, λ2 = 4")
check(nahv(s.eigenvektoren[0], [R2, -R2]) and nahv(s.eigenvektoren[1], [R2, R2]), "x1 = 1/√2(1,−1), x2 = 1/√2(1,1)")
check(s.terme[0] == Matrix([[F(1, 2), F(-1, 2)], [F(-1, 2), F(1, 2)]]) and
      s.terme[1] == Matrix([[F(1, 2), F(1, 2)], [F(1, 2), F(1, 2)]]), "Rang-1-Matrizen der Lösung")
check(all(t.rank() == 1 for t in s.terme), "Rang 1")
check(liste("SW10") == [f"SW10.{i}" for i in range(1, 7)], "sechs Aufgaben")

print("Eigenschaften (Folie 16, Aufgaben 3, 4)")
r = eigenwert_eigenschaften([[-1, 3], [2, 0]])
check(all("ACHTUNG" not in (st.note or "") for st in r.steps), "A+I, A², A⁻¹, Aᵀ nachgerechnet")
r = eigenwert_eigenschaften([[1, 2, 3], [0, 4, 5], [0, 0, 6]], k=3)
check(any(st.title == "Dreiecksmatrix" for st in r.steps), "Dreiecksmatrix erkannt")
check(eigenwerte([[1, 2, 3], [0, 4, 5], [0, 0, 6]]).eigenwerte == [6, 4, 1], "Dreieck: Diagonale")
r = eigenwert_eigenschaften([[1, 1], [1, 1]])
check(any("nicht invertierbar" in st.note for st in r.steps), "λ = 0: keine Inverse")

print("3×3 und Sonderfälle")
e = eigenwerte([[2, 1, 0], [1, 2, 1], [0, 1, 2]])
check(charakteristisches_polynom([[2, 1, 0], [1, 2, 1], [0, 1, 2]]).koeffizienten == [-1, 6, -10, 4], "−λ³ + 6λ² − 10λ + 4")
check(e.eigenwerte_tex == ["2 + \\sqrt{2}", "2", "2 - \\sqrt{2}"], "Wurzelform 2 ± √2")
check(abs(e.eigenwerte[0] - (2 + math.sqrt(2))) < 1e-12 and e.eigenwerte[1] == 2, "Werte")
check(nahv(e.eigenvektoren[0], [0.5, R2, 0.5]) and nahv(e.eigenvektoren[2], [0.5, -R2, 0.5]), "numerische EV")
check(e.steps[-1].note == "Stimmt.", "Spur und det mit irrationalen λ")
s = spektralzerlegung([[2, 1, 0], [1, 2, 1], [0, 1, 2]])
check(nahm(s.V @ s.Lambda @ s.V.T, [[2, 1, 0], [1, 2, 1], [0, 1, 2]]), "3×3 irrational: VΛVᵀ = A")
e = eigenwerte([[2, 1, 1], [1, 2, 1], [1, 1, 2]])
check(e.eigenwerte == [4, 1, 1], "λ = 4, 1, 1")
check(abs(sum(float(a) * float(b) for a, b in zip(e.eigenvektoren[1], e.eigenvektoren[2]))) < 1e-12,
      "doppelter EW: Gram-Schmidt orthogonal")
s = spektralzerlegung([[2, 1, 1], [1, 2, 1], [1, 1, 2]])
check(s.terme[0] == Matrix([[F(1, 3)] * 3] * 3), "x1x1ᵀ = 1/3·𝟙𝟙ᵀ exakt")
check(sum((t.scaled(w) for t, w in zip(s.terme[1:], s.eigenwerte[1:])), s.terme[0].scaled(4)) ==
      Matrix([[2, 1, 1], [1, 2, 1], [1, 1, 2]]), "Summe exakt = A")
e = eigenwerte([[2, 0, 0], [0, 3, 4], [0, 4, 9]])
check(e.eigenwerte == [11, 2, 1] and e.richtungen[0] == Vector([0, 1, 2]), "11, 2, 1")
e = eigenwerte([[1, 2], [2, 2]])
check(e.eigenwerte_tex[0] == r"\frac{3}{2} + \frac{\sqrt{17}}{2}", "(3 ± √17)/2")
e = eigenwerte([[1, 1], [0, 1]])
check(not e.diagonalisierbar and e.V is None and e.warnings, "Scherung: nicht diagonalisierbar")
e = eigenwerte([[0, -1], [1, 0]])
check(all(isinstance(w, complex) for w in e.eigenwerte) and e.warnings, "Drehung: komplex")
e = eigenwerte([[-1, -3, 2], [1, 3, 1], [-1, -2, -2]])   # 3×3 ohne rationale Nullstelle, zwei komplexe λ
check(sum(isinstance(w, complex) for w in e.eigenwerte) == 2 and e.eigenwerte_tex[1].endswith(r"\,i"),
      "3×3 komplex numerisch")
check(wurzel_tex(8) == r"2\sqrt{2}" and wurzel_tex(F(5, 4)) == r"\frac{\sqrt{5}}{2}", "Wurzel vereinfachen")
e = eigenwerte([[1, 3], [3, 1]])
check("1/√2" in e._repr_html_() and "(A - \\lambda I)" not in repr(e), "Anzeige HTML/Text")
check(r"\frac{1}{\sqrt{2}}(1, 1)^T" in e.latex(), "LaTeX enthält Wurzelform")

print("Zeichnungen und Animation")
out = tempfile.mkdtemp()
for name, fig in (("eigen", lk.plot_eigen([[2, 1], [1, 2]])),
                  ("eigen_komplex", lk.plot_eigen([[0, -1], [1, 0]])),
                  ("eigen3d", lk.plot_eigen_3d([[3, 1, 0], [1, 3, 1], [0, 1, 3]])),
                  ("spektral2", lk.plot_spektralzerlegung([[1, 3], [3, 1]])),
                  ("spektral3", lk.plot_spektralzerlegung([[2, 1, 1], [1, 2, 1], [1, 1, 2]])),
                  ("projrefl", lk.plot_projektion_reflexion((1, 3), (-3, 1)))):
    p = os.path.join(out, name + ".png")
    fig.savefig(p)
    check(os.path.getsize(p) > 5000, f"Zeichnung {name}")
job = job_from_eigen([[2, 1], [1, 2]])
check(job.scene == "eigen" and anim.SCENE_NAMES["eigen"] == "EigenScene", "Szene registriert")
check(anim._BUILDERS["eigen"] == "_build_eigen_scenes" and callable(anim._build_eigen_scenes), "Builder")
check(nahv(job.vectors[0], [R2, R2]) and job.vector_labels == ["λ₁ = 3", "λ₂ = 1"], "Auftrag: Eigenrichtungen")
check(anim.AnimationJob.from_json(job.to_json()).vectors == job.vectors, "JSON")
check(job_from_eigen([[0, -1], [1, 0]]).vectors == [], "Drehung: keine Eigenrichtung")

print("alle Tests bestanden" if not FAILS else f"{len(FAILS)} Fehler")
sys.exit(1 if FAILS else 0)
