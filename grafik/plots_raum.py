#!/usr/bin/env python3
"""
Räumliche Zeichnungen zu SW 7 bis 9: Körper vor und nach einer homogenen
4×4-Matrix, das F auf dem Würfel (SW7 Aufgabe 8), die Projektion von b auf
eine Gerade oder Ebene C(A) im R³ (SW8) und die Regressionsebene durch eine
Punktwolke mit zwei Einflussgrössen (SW9).

Gestaltung wie in plots.py (Tokens aus design.py): das Gegebene in Charcoal
bzw. Tinte, das Ergebnis (Bild, Projektion) in Orange, Hilfslinien Ash gestrichelt.
"""

from __future__ import annotations

from .. import design as D
from ..rechnen.core import Matrix
from ..rechnen.homogen_3d import abbilden_3d, drehung_3d, f_wuerfel
from ..rechnen.multiple_regression import mehrfachregression
from ..rechnen.regression import _spaltenmatrix, kleinste_quadrate
from .plots import GREY, INK, ORIGINAL, RED, _finish, _style_3d, _swiss

#: Einheitswürfel als Linienzug durch alle zwölf Kanten (Spalten = Punkte).
WUERFEL = Matrix([[0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0],
                  [0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1]])


def _xyz(P: Matrix):
    return [[float(v) for v in r] for r in P.rows[:3]]


def _gleich(ax, punkte):
    """Gleiche Massstäbe auf allen drei Achsen (sonst sieht senkrecht schief aus)."""
    import numpy as np
    P = np.array(punkte, dtype=float)
    lo, hi = P.min(axis=0), P.max(axis=0)
    mitte, r = (lo + hi) / 2, max((hi - lo).max() / 2, 1.0) * 1.1
    for setz, m in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mitte):
        setz(m - r, m + r)
    ax.set_box_aspect((1, 1, 1))


def _pfeil3(ax, start, ziel, farbe, name="", lw=2.0, ls="-"):
    import numpy as np
    s, z = np.array(start, float), np.array(ziel, float)
    ax.quiver(*s, *(z - s), color=farbe, lw=lw, arrow_length_ratio=0.08, linestyle=ls)
    if name:
        ax.text(*z, " " + name, color=farbe, fontsize=11, fontweight="bold")


@_swiss
def plot_homogen_3d(M=None, P=None, titel: str = "", groesse: float = 5.5):
    """
    Folien 25/26: ein Körper (Standard: Einheitswürfel) vor (Charcoal) und nach
    (Orange) der homogenen 4×4-Matrix M, z. B. drehung_3d("z", 45) oder
    verschiebung_3d(1, 2, 3) @ drehung_3d("x", 90). P sind die Punkte 3×n.
    """
    import matplotlib.pyplot as plt

    M = drehung_3d("z", 45) if M is None else (M if isinstance(M, Matrix) else Matrix(M))
    if M.shape != (4, 4):
        raise ValueError("M muss eine 4×4-Matrix in homogenen Koordinaten sein")
    P = WUERFEL if P is None else (P if isinstance(P, Matrix) else Matrix(P))
    Q = abbilden_3d(M, P)
    fig = plt.figure(figsize=(groesse, groesse))
    ax = fig.add_subplot(projection="3d")
    _style_3d(ax, titel or "Würfel vorher und nachher")
    for B, farbe, lw, name in ((P, ORIGINAL, 1.6, "Original"), (Q, RED, 2.4, "Bild")):
        ax.plot(*_xyz(B), color=farbe, lw=lw, label=name)
    alle = list(zip(*_xyz(P))) + list(zip(*_xyz(Q))) + [(0, 0, 0)]
    _gleich(ax, alle)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_f_wuerfel(groesse: float = 6.0, **kwargs):
    """SW7 Aufgabe 8: das F auf den sechs Würfelseiten, je zwei gegenüberliegende in einer Farbe."""
    import matplotlib.pyplot as plt

    r = f_wuerfel(**kwargs)
    farben = (D.PLOT_COLORS[2], D.PLOT_COLORS[1], D.PLOT_COLORS[0])
    fig = plt.figure(figsize=(groesse, groesse))
    ax = fig.add_subplot(projection="3d")
    _style_3d(ax, "SW7 Aufgabe 8: F auf dem Würfel")
    for k, (name, _, Q) in enumerate(r.seiten):
        ax.plot(*_xyz(Q), color=farben[k // 2], lw=1.8)
    k = float(r.kante)
    _gleich(ax, [(0, 0, 0), (k, k, k)])
    ax.view_init(elev=32, azim=-60)
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_projektion_raum(A, b, titel: str = "", groesse: float = 6.0):
    """
    SW8 Folien 13 bis 17, Aufgaben 2a und 3a: b (Charcoal) wird auf C(A)
    projiziert. A ist ein Vektor a (Gerade) oder eine 3×2-Matrix (Ebene durch
    a₁, a₂, hell gefüllt). Gezeichnet: die Spalten, b, p = Ax̂ (Orange) und
    e = b − p (grau gestrichelt) mit dem rechten Winkel bei p.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    A = _spaltenmatrix(A)
    if A.m != 3 or A.n > 2:
        raise ValueError("Gezeichnet wird im R³: A ist ein Vektor oder eine 3×2-Matrix")
    r = kleinste_quadrate(A, b)
    a = [np.array([float(v) for v in A.column(j)]) for j in range(A.n)]
    bb, pp = (np.array([float(v) for v in x]) for x in (r.b, r.p))
    fig = plt.figure(figsize=(groesse, groesse))
    ax = fig.add_subplot(projection="3d")
    _style_3d(ax, titel or ("Projektion auf die Ebene C(A)" if A.n == 2 else "Projektion auf die Gerade durch a"))
    if A.n == 2:
        s, t = np.meshgrid(np.linspace(-0.4, 1.4, 6), np.linspace(-0.4, 1.4, 6))
        k = max(np.abs(pp).max() / max(np.linalg.norm(a[0]), np.linalg.norm(a[1]), 1e-9), 1.0)
        ebene = [k * (s * a[0][i] + t * a[1][i]) for i in range(3)]
        ax.plot_surface(*ebene, color=D.STONE, alpha=0.35, linewidth=0)
    else:
        g = np.array([-0.3, 1.0 + np.linalg.norm(pp) / np.linalg.norm(a[0])])
        ax.plot(*(np.outer(g, a[0]).T), color=GREY, lw=1, ls=":")
    for j, v in enumerate(a):
        _pfeil3(ax, (0, 0, 0), v, GREY, f"a{'₁₂'[j]}" if A.n == 2 else "a", lw=1.4)
    _pfeil3(ax, (0, 0, 0), bb, ORIGINAL, "b", lw=2.4)
    _pfeil3(ax, (0, 0, 0), pp, RED, "p", lw=2.4)
    ax.plot(*zip(pp, bb), color=GREY, lw=1.6, ls="--")
    ax.text(*((pp + bb) / 2), " e", color=GREY, fontsize=11)
    e = bb - pp
    if np.linalg.norm(e) > 1e-9 and np.linalg.norm(pp) > 1e-9:   # Winkelhaken bei p
        u, w = -pp / np.linalg.norm(pp), e / np.linalg.norm(e)
        h = 0.08 * max(np.linalg.norm(bb), 1)
        ax.plot(*zip(pp + h * u, pp + h * (u + w), pp + h * w), color=GREY, lw=1)
    _gleich(ax, [(0, 0, 0), bb, pp, *a])
    ax.view_init(elev=22, azim=-58)
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_regressionsebene(X, y, titel: str = "", groesse: float = 6.0):
    """
    SW9 (Folie 12, Aufgabe 3): bei zwei Einflussgrössen ist das Modell
    ŷ = b̂₀ + b̂₁x₁ + b̂₂x₂ eine Ebene. Punkte (Orange), Ebene (hell) und die
    Residuen eᵢ = yᵢ − ŷᵢ als senkrechte graue Striche.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    r = mehrfachregression(X, y)
    if r.X.n != 3:
        raise ValueError("Die Ebene gibt es nur bei genau zwei Einflussgrössen")
    x1 = np.array([float(v) for v in r.X.column(1)])
    x2 = np.array([float(v) for v in r.X.column(2)])
    ys, yh = (np.array([float(v) for v in w]) for w in (r.y, r.yhat))
    b0, b1, b2 = (float(v) for v in r.b)
    fig = plt.figure(figsize=(groesse, groesse))
    ax = fig.add_subplot(projection="3d")
    vz = lambda c: f"{'−' if c < 0 else '+'} {abs(c):.4g}"   # noqa: E731
    ebene = f"ŷ = {b0:.4g}".replace("-", "−") + f" {vz(b1)}·x₁ {vz(b2)}·x₂"
    _style_3d(ax, titel or f"{ebene},  R² = {float(r.r2):.4f}")
    pad1, pad2 = 0.1 * np.ptp(x1) or 0.5, 0.1 * np.ptp(x2) or 0.5
    g1, g2 = np.meshgrid(np.linspace(x1.min() - pad1, x1.max() + pad1, 8),
                         np.linspace(x2.min() - pad2, x2.max() + pad2, 8))
    ax.plot_surface(g1, g2, b0 + b1 * g1 + b2 * g2, color=D.STONE, alpha=0.35, linewidth=0)
    for a, b, c, d in zip(x1, x2, ys, yh):
        ax.plot([a, a], [b, b], [c, d], color=GREY, lw=1.2, ls="--")
    ax.scatter(x1, x2, yh, color=INK, s=14, depthshade=False, label="ŷ auf der Ebene")
    ax.scatter(x1, x2, ys, color=RED, s=36, depthshade=False, label="Daten y")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_zlabel("y")
    ax.view_init(elev=20, azim=-62)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    return _finish(fig)


__all__ = ["WUERFEL", "plot_homogen_3d", "plot_f_wuerfel", "plot_projektion_raum",
           "plot_regressionsebene"]
