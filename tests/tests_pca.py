#!/usr/bin/env python3
"""Tests für SW 13 (SVD II, PCA, Pseudoinverse). Aufruf: python3 tests/tests_pca.py"""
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
from lialkit.rechnen import pca
from lialkit.rechnen.core import Matrix

FAILS = []
F = Fraction
BAKT = pca.SW13_BEISPIEL


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FEHLER:", msg)


def fl(M):
    return np.array([[float(x) for x in r] for r in M.rows])


# Aufgabe 1: Zentrierung
z = pca.zentrierte_datenmatrix(BAKT)
check(z.mittel == [F(5, 2), F(5, 2)], "Schwerpunkt (2.5, 2.5)")
check(z.X == Matrix([[F(x) - F(5, 2) for x in r] for r in BAKT]), "X = MX̃ = X̃ − Mittelwerte")
check(z.Mittel.rows[0] == z.Mittel.rows[9] == [F(5, 2), F(5, 2)], "Spalten von (1/m)11ᵀX̃ = Mittelwerte")
check(z.M == z.M.T and z.M @ z.M == z.M, "M symmetrisch und idempotent")
check(all(sum(z.X.rows[i][j] for i in range(10)) == 0 for j in range(2)), "Spaltensummen 0")
check(pca.zentrierende_matrix(3).rows[0] == [F(2, 3), F(-1, 3), F(-1, 3)], "M für m = 3")

# Aufgabe 2: Kovarianzmatrix (Aufgabentext Aufgabe 3: C = (5/2 13/6; 13/6 5/2))
k = pca.kovarianzmatrix(BAKT)
check(k.C == Matrix([[F(5, 2), F(13, 6)], [F(13, 6), F(5, 2)]]), "C = (5/2 13/6; 13/6 5/2)")
check(k.varianzen == [F(5, 2), F(5, 2)] and k.kovarianzen[(1, 2)] == F(13, 6), "Varianzen, Kovarianz")
check(abs(k.korrelation - np.corrcoef(np.array(BAKT, float).T)[0, 1]) < 1e-12, "Korrelation wie numpy")
check(pca.kovarianzmatrix(z.X, zentriert=True).C == k.C, "zentriert=True gibt dasselbe C")

# Aufgabe 3: C = VΛVᵀ
e = pca.eigenwertzerlegung_symmetrisch(k.C)
check(sorted(float(x) for x in e.sigma[:2]) == sorted([14 / 3, 1 / 3]) or
      np.allclose(sorted(e.sigma[:2]), [1 / 3, 14 / 3]), "λ = 14/3, 1/3")
check(np.allclose(fl(e.V) @ np.diag([14 / 3, 1 / 3]) @ fl(e.V).T, fl(k.C)), "VΛVᵀ = C")
try:
    pca.eigenwertzerlegung_symmetrisch([[1, 2], [3, 4]])
    check(False, "nicht symmetrisch wird abgelehnt")
except ValueError:
    pass

# Aufgabe 4: SVD der zentrierten Daten
p = pca.hauptkomponentenanalyse(BAKT)
check(np.allclose(p.sigma, [math.sqrt(42), math.sqrt(3)]), "σ = √42, √3")
check(p.lam == [F(14, 3), F(1, 3)] and np.allclose(p.anteil, [14 / 15, 1 / 15]), "λ = σ²/(m−1), 93.3 %")
Xn = fl(p.X)
check(np.allclose(fl(p.U) @ fl(p.S) @ fl(p.V).T, Xn), "X = UΣVᵀ")
check(np.allclose(fl(p.scores), Xn @ fl(p.V)), "Scores = XV")
check(np.allclose(fl(p.U).T @ fl(p.U), np.eye(2)), "Spalten von U orthonormal")
check(p.k == 1 and p.reduziert(1).shape == (10, 1), "k = 1 genügt für 90 %")
check(np.allclose(fl(p.rekonstruktion(2)), Xn), "alle Komponenten rekonstruieren X")
sc = fl(p.scores)
check(abs(np.cov(sc.T)[0, 1]) < 1e-9, "Scores unkorreliert")
rng = np.random.default_rng(1)
Z = np.round(rng.normal(size=(12, 3)) * [3, 1, 0.3], 1)
q = pca.hauptkomponentenanalyse(Z.tolist())
check(np.allclose(q.lam, np.linalg.eigvalsh(np.cov(Z.T))[::-1], atol=1e-3), "3 Variablen: λ wie numpy")
try:
    pca.hauptkomponentenanalyse([[1, 2]])
    check(False, "ein Sample wird abgelehnt")
except ValueError:
    pass

# Folie 8: kompakte SVD
d = pca.reduzierte_svd([[1, 1], [-1, -1]])
check(d.r == 1 and d.U.shape == (2, 1) and d.S.rows == [[2]] and d.V.shape == (2, 1), "Folie 8: σ = 2, Rang 1")
check(np.allclose(fl(d.U) @ fl(d.S) @ fl(d.V).T, [[1, 1], [-1, -1]]), "A = UᵣΣᵣVᵣᵀ")
check((d.werte_voll, d.werte_kompakt) == (4, 5), "Speicher (m+n+1)r = 5")

# Aufgaben 5, 6 und Folie 20: Pseudoinverse
a5 = pca.pseudoinverse([[1], [2]])
check(a5.P == Matrix([[F(1, 5), F(2, 5)]]) and all(a5.bedingungen), "A⁺ = (1/5 2/5)")
f20 = pca.pseudoinverse([[1, 1], [-1, -1]])
check(f20.P == Matrix([[F(1, 4), F(-1, 4)], [F(1, 4), F(-1, 4)]]) and all(f20.bedingungen), "Folie 20: A⁺ = ¼(1 −1; 1 −1)")
g = pca.pseudoinverse_grenzwert([[1, 1], [2, 2]])
check(g.P == Matrix([[F(1, 10), F(1, 5)], [F(1, 10), F(1, 5)]]), "Aufgabe 6: A⁺ = (1/10)(1 2; 1 2)")
fehler = [t[2] for t in g.tabelle]
check(all(x > y for x, y in zip(fehler, fehler[1:])) and fehler[-1] < 1e-6, "Grenzwert nähert sich A⁺")
for A in ([[1, 2], [3, 4], [5, 6]], [[2, 4], [1, 3], [0, 0]], [[1, 2, 3], [2, 4, 6]], [[3, 0], [0, 5]]):
    r = pca.pseudoinverse(A)
    check(all(r.bedingungen) and np.allclose(fl(r.P), np.linalg.pinv(fl(r.A))), f"pinv {A}")
try:
    pca.pseudoinverse([[0, 0], [0, 0]])
    check(False, "Nullmatrix wird abgelehnt")
except ValueError:
    pass
b = pca.regression_pseudoinverse([[1, 0], [1, 1], [1, 2]], [1, 2, 4]).b
check(b == Matrix([[F(5, 6)], [F(3, 2)]]), "Regression b̂ = (5/6, 3/2)")
sing = pca.regression_pseudoinverse([[1, 1], [1, 1], [1, 1]], [1, 2, 3])
check(np.allclose(fl(sing.b).ravel(), [1, 1]), "singuläres XᵀX: Lösung kleinster Norm")

# Aufgaben, Export, Anzeige
check(liste("SW13") == ["SW13.1", "SW13.2", "SW13.3", "SW13.4", "SW13.5", "SW13.6", "SW13.F20", "SW13.F5", "SW13.F8"],
      "Aufgabenliste SW13")
for key in liste("SW13"):
    if aufgabe(key).method == "frage":
        continue
    r = loese(key)
    check(r.steps and r.latex() and r.html() if hasattr(r, "html") else r.steps, f"{key} rechnet")
check("Keine Musterlösung" in aufgabe("SW13.1").note, "Hinweis: keine Musterlösung")
check(lk.pca is lk.hauptkomponentenanalyse and "pseudoinverse" in lk.__all__, "Exporte")

print("alle ok" if not FAILS else f"{len(FAILS)} Fehler")
sys.exit(1 if FAILS else 0)
