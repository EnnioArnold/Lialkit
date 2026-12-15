#!/usr/bin/env python3
"""Tests für SW 13: Zeichnungen zu PCA und Pseudoinverse. Aufruf: python3 tests/tests_pca_plots.py"""
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

import numpy as np
from matplotlib.figure import Figure

from lialkit.grafik import plots_pca as P
from lialkit.rechnen.core import Matrix

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FEHLER:", msg)


def wirft(f, msg):
    try:
        f()
    except ValueError:
        return
    check(False, msg)


rng = np.random.default_rng(5)
Xt = rng.multivariate_normal([4, 3], [[2.2, 1.4], [1.4, 1.2]], 30)     # Rohdaten
X = Xt - Xt.mean(0)

print("Alle Funktionen rendern")
for name, f in (("zentrierung", lambda: P.plot_pca_zentrierung(Xt)),
                ("hauptachsen", lambda: P.plot_pca_hauptachsen(X)),
                ("projektion", lambda: P.plot_pca_projektion(X)),
                ("projektion k=2", lambda: P.plot_pca_projektion(X, k=2)),
                ("scores", lambda: P.plot_pca_scores(X)),
                ("iris", lambda: P.plot_pca_iris()),
                ("pseudoinverse singulär", lambda: P.plot_pseudoinverse([[1, 1], [2, 2]])),
                ("pseudoinverse regulär", lambda: P.plot_pseudoinverse([[2, 1], [0, 1]])),
                ("pseudoinverse Null", lambda: P.plot_pseudoinverse([[0, 0], [0, 0]])),
                ("pseudoinverse Matrix", lambda: P.plot_pseudoinverse(Matrix([[2, 1], [0, 1]])))):
    fig = f()
    check(isinstance(fig, Figure) and len(fig.axes) >= 1, f"{name}: Figure mit Achsen")
check(len(P.plot_pca_iris().axes) == 2, "iris: Streudiagramm und Scree-Plot")
check(len(P.plot_pca_zentrierung(Xt).axes) == 2, "zentrierung: zwei Felder")
check(isinstance(P.plot_pca_zentrierung(Xt, groesse=3.0), Figure), "groesse als Argument")
check(isinstance(P.plot_pca_hauptachsen(Xt), Figure), "nicht zentrierte Daten werden zentriert")
check(isinstance(P.plot_pca_hauptachsen(Matrix([[1, 2], [2, 4], [3, 5], [4, 9]])), Figure), "Matrix als Eingabe")
check(isinstance(P.plot_pca_hauptachsen([[1, 1], [2, 2], [3, 3]]), Figure), "kollineare Daten (λ₂ = 0)")
check(sorted(P.__all__) == sorted(n for n in dir(P) if n.startswith("plot_")), "__all__ vollständig")

print("Breite für die App-Karte (höchstens 7.5 Zoll)")
for name, fig in (("zentrierung", P.plot_pca_zentrierung(Xt)), ("hauptachsen", P.plot_pca_hauptachsen(X)),
                  ("projektion", P.plot_pca_projektion(X)), ("scores", P.plot_pca_scores(X)),
                  ("iris", P.plot_pca_iris()), ("pseudoinverse", P.plot_pseudoinverse([[1, 1], [2, 2]]))):
    check(fig.get_figwidth() <= 7.5, f"{name}: Breite {fig.get_figwidth():.2f} Zoll <= 7.5")

print("Rechnung hinter den Zeichnungen")
lam, V, C = P._hauptachsen(X)
check(np.allclose(C, X.T @ X / (len(X) - 1)) and np.allclose(C @ V, V * lam), "C v = λ v")
check(lam[0] >= lam[1] >= 0 and np.allclose(V.T @ V, np.eye(2)), "λ absteigend, V orthogonal")
check(np.isclose(lam.sum(), np.trace(C)), "Σλ = Spur C")
check(np.allclose(P._zentriert(Xt), (np.eye(30) - np.ones((30, 30)) / 30) @ Xt), "X = M X̃")
check(np.allclose(P._zentriert(Xt).mean(0), 0), "Schwerpunkt im Ursprung")
E = P._ellipse(V, lam, 1)                                               # Punkte x mit xᵀC⁻¹x = 1
check(np.allclose(np.einsum("ij,ij->j", E, np.linalg.solve(C, E)), 1), "1σ-Ellipse: xᵀC⁻¹x = 1")
U, s, Vt = np.linalg.svd(X, full_matrices=False)
check(np.allclose(U * s, X @ Vt.T) and np.allclose(s ** 2 / (len(X) - 1), lam), "UΣ = XV, λ = σ²/(m−1)")
Z = X @ V
check(abs(np.corrcoef(Z.T)[0, 1]) < 1e-10, "Scores dekorreliert")
d1, g1 = P._iris_daten()
d2, g2 = P._iris_daten()
check(d1.shape == (150, 4) and np.array_equal(d1, d2) and np.array_equal(g1, g2), "Iris: 150×4, fester Seed")
check(np.bincount(g1).tolist() == [50, 50, 50], "Iris: drei Gruppen zu je 50")
for A in ([[1, 1], [2, 2]], [[2, 1], [0, 1]], [[3, 0], [0, 0.5]]):
    A = np.array(A, float)
    Ua, sa, Vta = np.linalg.svd(A)
    r = int(np.sum(sa > 1e-9))
    Ap = Vta.T @ np.diag([1 / x if j < r else 0 for j, x in enumerate(sa)]) @ Ua.T
    check(np.allclose(Ap, np.linalg.pinv(A)), f"A⁺ = VΣ⁺Uᵀ = pinv für {A.tolist()}")

print("Ungültige Eingaben")
wirft(lambda: P.plot_pca_hauptachsen(np.arange(10.0)), "1D-Daten bei hauptachsen")
wirft(lambda: P.plot_pca_zentrierung(np.arange(10.0)), "1D-Daten bei zentrierung")
wirft(lambda: P.plot_pca_scores(np.arange(10.0)), "1D-Daten bei scores")
wirft(lambda: P.plot_pca_projektion(np.arange(10.0)), "1D-Daten bei projektion")
wirft(lambda: P.plot_pca_hauptachsen(rng.random((10, 3))), "3 Variablen bei hauptachsen")
wirft(lambda: P.plot_pca_hauptachsen([[1, 2], [3, 4]]), "weniger als 3 Samples")
wirft(lambda: P.plot_pca_hauptachsen([[1, 2], [3, np.nan], [5, 6]]), "nan in den Daten")
wirft(lambda: P.plot_pca_hauptachsen(np.ones((5, 2))), "keine Streuung")
wirft(lambda: P.plot_pca_projektion(X, k=3), "k = 3")
wirft(lambda: P.plot_pca_projektion(X, k=0), "k = 0")
wirft(lambda: P.plot_pseudoinverse(np.eye(3)), "3×3 bei pseudoinverse")
wirft(lambda: P.plot_pseudoinverse([[1, 2, 3], [4, 5, 6]]), "2×3 bei pseudoinverse")
wirft(lambda: P.plot_pseudoinverse([[1, np.inf], [0, 1]]), "inf in A")
wirft(lambda: P.plot_pca_scores("abc"), "Text statt Zahlen")

print("FEHLER:" if FAILS else "Alles grün.", len(FAILS))
sys.exit(1 if FAILS else 0)
