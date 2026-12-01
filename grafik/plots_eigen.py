#!/usr/bin/env python3
"""
Zeichnungen zu SW 10: Eigenwerte, Eigenvektoren und Spektralzerlegung.

Gestaltung wie in plots.py (Tokens aus design.py): das Gegebene grau, das Bild
unter A in Tinte, die Eigenrichtungen im Akzent — sie sind die Geraden, die A
auf sich selbst abbildet (Folie 4).
"""

from __future__ import annotations

import math

from .. import design as D
from ..rechnen.core import Matrix, Vector
from ..rechnen.eigen import eigenwerte, spektralzerlegung
from .plots import GREY, INK, RED, _finish, _style_2d, _style_3d, _swiss
from .plots_abbildung import _grenzen, _pfeil


def _np(A):
    import numpy as np
    A = A if isinstance(A, Matrix) else Matrix(A)
    return A, np.array([[float(v) for v in r] for r in A.rows])


def _reelle_paare(e):
    """(Index, λ als float, Eigenvektor als Liste) für alle reellen Eigenwerte mit Vektor."""
    return [(i, float(w), [float(c) for c in x]) for i, (w, x) in
            enumerate(zip(e.eigenwerte, e.eigenvektoren))
            if x is not None and not isinstance(w, complex)]


def _lam(w: float) -> str:
    return f"{w:.4g}".replace("-", "−")


_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def _i(k: int) -> str:
    """Index tiefgestellt: 1 → ₁."""
    return str(k).translate(_SUB)


def _eigengerade(ax, x, weite, name=""):
    ax.plot([-weite * x[0], weite * x[0]], [-weite * x[1], weite * x[1]],
            color=RED, lw=1.3, ls="--", alpha=0.8, zorder=2)
    if name:
        ax.annotate(name, xy=(0.8 * weite * x[0], 0.8 * weite * x[1]), xytext=(6, -12),
                    textcoords="offset points", color=RED, fontsize=10)


@_swiss
def plot_eigen(A, titel: str = "", groesse: float = 5.0, anzahl: int = 24):
    """
    Folie 4 und 7 in zwei Bildern (2×2-Matrix):

    links das Einheitsquadrat (grau) und sein Bild, die Raute (Tinte), mit den
    Eigenrichtungen (Akzent, gestrichelt): x und A x = λ x liegen auf derselben Geraden;
    rechts der »Eigenvektor-Stern«: viele Einheitsvektoren x (grau) und ihre
    Bilder A x (Tinte). Nur auf den Eigenrichtungen zeigen beide in dieselbe
    (oder bei λ < 0 die entgegengesetzte) Richtung.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    A, M = _np(A)
    if M.shape != (2, 2):
        raise ValueError("plot_eigen zeichnet 2×2-Matrizen; für 3×3 gibt es plot_eigen_3d")
    e = eigenwerte(A)
    paare = _reelle_paare(e)
    fig, (links, rechts) = plt.subplots(1, 2, figsize=(2 * groesse, groesse))

    # links: Einheitsquadrat → Raute (Punktmatrix wie Folie 4)
    P = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], dtype=float)
    Q = M @ P
    _style_2d(links, titel or "Einheitsquadrat und Bild unter A")
    links.fill(P[0], P[1], color=D.SURFACE_BONE, lw=0, zorder=2)
    links.plot(P[0], P[1], color=GREY, lw=1.6, label="Einheitsquadrat", zorder=3)
    links.fill(Q[0], Q[1], color=D.HERO_GLOW, alpha=0.18, lw=0, zorder=2)
    links.plot(Q[0], Q[1], color=INK, lw=1.8, label="Bild A·P", zorder=4)
    xs, ys = list(P[0]) + list(Q[0]), list(P[1]) + list(Q[1])
    weite = max(map(abs, xs + ys)) * 1.15 + 0.5
    for i, w, x in paare:
        _eigengerade(links, x, weite)
        _pfeil(links, (x[0], x[1]), GREY, "")
        _pfeil(links, (w * x[0], w * x[1]), RED, f"λ{_i(i + 1)}x{_i(i + 1)}  (λ{_i(i + 1)} = {_lam(w)})")
        xs += [w * x[0], x[0]]
        ys += [w * x[1], x[1]]
    _grenzen(links, xs, ys)
    links.legend(loc="lower right", fontsize=9)

    # rechts: Eigenvektor-Stern
    _style_2d(rechts, "Eigenvektor-Stern: x (grau) und A x (Tinte)")
    t = np.linspace(0, 2 * math.pi, 400)
    kreis = np.vstack([np.cos(t), np.sin(t)])
    bild = M @ kreis
    rechts.plot(*kreis, color=GREY, lw=1.0, zorder=2)
    rechts.plot(*bild, color=INK, lw=1.4, zorder=3)          # Bild des Einheitskreises
    phi = np.linspace(0, 2 * math.pi, anzahl, endpoint=False)
    X = np.vstack([np.cos(phi), np.sin(phi)])
    Y = M @ X
    kw = dict(angles="xy", scale_units="xy", scale=1, width=0.004, headwidth=4, headlength=5)
    rechts.quiver(np.zeros(anzahl), np.zeros(anzahl), X[0], X[1], color=GREY, alpha=0.7, zorder=3, **kw)
    rechts.quiver(X[0], X[1], Y[0] - X[0], Y[1] - X[1], color=INK, alpha=0.18, zorder=2,
                  width=0.002, headwidth=0, headlength=0, angles="xy", scale_units="xy", scale=1)
    rechts.quiver(np.zeros(anzahl), np.zeros(anzahl), Y[0], Y[1], color=INK, alpha=0.75, zorder=4, **kw)
    weite2 = float(np.abs(bild).max()) * 1.15 + 0.3
    for i, w, x in paare:
        _eigengerade(rechts, x, weite2, f"x{_i(i + 1)}")
        rechts.quiver([0, 0], [0, 0], [x[0], w * x[0]], [x[1], w * x[1]], color=RED, zorder=6,
                      width=0.008, headwidth=3.5, headlength=4.5, angles="xy",
                      scale_units="xy", scale=1)
    if not paare:
        rechts.set_title("Keine reelle Eigenrichtung: jede Richtung dreht sich",
                         fontsize=12, loc="left", pad=12)
    _grenzen(rechts, list(bild[0]) + [-1, 1], list(bild[1]) + [-1, 1])
    fig.tight_layout()
    return _finish(fig)


def _kugel(n: int = 26):
    import numpy as np
    u, v = np.meshgrid(np.linspace(0, 2 * math.pi, n), np.linspace(0, math.pi, n // 2 + 1))
    return np.array([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])


def _bild_3d(ax, M, farbe, alpha):
    import numpy as np
    K = _kugel()
    B = np.einsum("ij,jkl->ikl", M, K)
    ax.plot_wireframe(*B, color=farbe, linewidth=0.5, alpha=alpha, rstride=1, cstride=1)
    return B


def _gleiche_achsen(ax, weite):
    for setze in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setze(-weite, weite)
    ax.set_box_aspect([1, 1, 1])


@_swiss
def plot_eigen_3d(A, titel: str = "", groesse: float = 6.0):
    """
    3×3: die Einheitskugel (grau) und ihr Bild unter A (Tinte). Die
    Eigenvektoren sind als Achsen eingezeichnet (Akzent), je von −λ·x bis λ·x.
    Bei symmetrischem A ist das Bild ein Ellipsoid, dessen Hauptachsen genau
    die Eigenvektoren mit den Halbachsen |λi| sind (Folie 14).
    """
    import matplotlib.pyplot as plt
    import numpy as np

    A, M = _np(A)
    if M.shape != (3, 3):
        raise ValueError("plot_eigen_3d zeichnet 3×3-Matrizen")
    e = eigenwerte(A)
    fig = plt.figure(figsize=(groesse, groesse))
    ax = fig.add_subplot(111, projection="3d")
    kopf = titel or ("Einheitskugel → Ellipsoid, Achsen = Eigenvektoren" if e.symmetrisch
                     else "Einheitskugel und Bild unter A, Eigenrichtungen")
    _style_3d(ax, kopf)
    _bild_3d(ax, np.eye(3), GREY, 0.25)
    B = _bild_3d(ax, M, INK, 0.35)
    weite = max(1.0, float(np.abs(B).max())) * 1.1
    for i, w, x in _reelle_paare(e):
        x = np.array(x)
        a, b = -abs(w) * x if w else -x, abs(w) * x if w else x
        ax.plot(*zip(a, b), color=RED, lw=2.4)
        ax.plot(*zip(-weite * x, weite * x), color=RED, lw=0.8, ls="--", alpha=0.6)
        ax.text(*(weite * x), f"x{_i(i + 1)}  λ{_i(i + 1)} = {_lam(w)}", color=RED, fontsize=10)
    _gleiche_achsen(ax, weite)
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_spektralzerlegung(A, titel: str = "", groesse: float = 4.0, absteigend: bool = True):
    """
    Folie 22/23 als Bild: A = λ1 x1 x1ᵀ + λ2 x2 x2ᵀ (+ λ3 x3 x3ᵀ).

    Erstes Feld: Einheitskreis/-kugel (grau) und Bild unter A (Tinte). Danach
    je ein Summand: eine Rang-1-Matrix drückt alles auf die Gerade durch xi,
    das Bild ist eine Strecke der halben Länge |λi| (Akzent). Die Summe der
    Strecken ergibt wieder das ganze Bild.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    s = spektralzerlegung(A, absteigend=absteigend)
    _, M = _np(s.A)
    n = M.shape[0]
    if n not in (2, 3):
        raise ValueError("Gezeichnet werden 2×2- und 3×3-Matrizen")
    teile = [("A", M)] + [
        (("= " if i == 0 else "+ ") + f"λ{_i(i + 1)} x{_i(i + 1)} x{_i(i + 1)}ᵀ   (λ{_i(i + 1)} = {_lam(float(w))})",
         float(w) * np.array([[float(c) for c in r] for r in T.rows]))
        for i, (w, T) in enumerate(zip(s.eigenwerte, s.terme))]
    fig = plt.figure(figsize=(groesse * len(teile), groesse + 0.4))
    weite = max(1.0, max(abs(float(w)) for w in s.eigenwerte)) * 1.15
    for k, (name, T) in enumerate(teile):
        if n == 2:
            ax = fig.add_subplot(1, len(teile), k + 1)
            _style_2d(ax, name)
            t = np.linspace(0, 2 * math.pi, 300)
            kreis = np.vstack([np.cos(t), np.sin(t)])
            ax.plot(*kreis, color=GREY, lw=1.0)
            bild = T @ kreis
            ax.plot(*bild, color=INK if k == 0 else RED, lw=1.8 if k == 0 else 3.0)
            if k:
                x = [float(c) for c in s.eigenvektoren[k - 1]]
                _eigengerade(ax, x, weite, f"x{_i(k)}")
            ax.set_xlim(-weite, weite)
            ax.set_ylim(-weite, weite)
        else:
            ax = fig.add_subplot(1, len(teile), k + 1, projection="3d")
            _style_3d(ax, name)
            _bild_3d(ax, np.eye(3), GREY, 0.15)
            if k == 0:
                _bild_3d(ax, T, INK, 0.4)
            else:                       # Rang 1: die Kugel wird zur Strecke ±|λ|·x
                x = np.array([float(c) for c in s.eigenvektoren[k - 1]])
                w = abs(float(s.eigenwerte[k - 1]))
                ax.plot(*zip(-weite * x, weite * x), color=RED, lw=0.8, ls="--")
                ax.plot(*zip(-w * x, w * x), color=RED, lw=3.2)
            _gleiche_achsen(ax, weite)
    if titel:
        fig.suptitle(titel, fontsize=13, x=0.02, ha="left")
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_projektion_reflexion(*vektoren, richtung=(1, 1), namen=None, reflexion: bool = True,
                              titel: str = "", groesse: float = 5.5):
    """
    Aufgaben 1 und 5: Projektion P und Reflexion R = 2P − I an der Geraden
    durch den Ursprung in Richtung `richtung` (Standard x2 = x1).

    Je Vektor x (Akzent): Px = x∥ (Tinte, Eigenwert 1) und, mit
    `reflexion=True`, Rx = x∥ − x⊥ (Tinte gestrichelt). Grau: das Lot x → Px → Rx.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    vektoren = vektoren or ((1, 3),)
    namen = namen or (["x"] if len(vektoren) == 1 else [chr(ord("a") + i) for i in range(len(vektoren))])
    r = np.array([float(c) for c in richtung])
    r = r / np.linalg.norm(r)
    P = np.outer(r, r)
    R = 2 * P - np.eye(2)
    fig, ax = plt.subplots(figsize=(groesse, groesse))
    _style_2d(ax, titel or ("Projektion P und Reflexion R = 2P − I" if reflexion else "Projektion P"))
    xs, ys = [], []
    for v, name in zip(vektoren, namen):
        x = np.array([float(c) for c in Vector(v)])
        p, q = P @ x, R @ x
        ax.plot([x[0], p[0]], [x[1], p[1]], color=GREY, lw=1.1, ls="--", zorder=2)
        _pfeil(ax, tuple(x), D.PLOT_ORIGINAL, name)
        _pfeil(ax, tuple(p), RED, f"P{name}")
        xs += [x[0], p[0]]
        ys += [x[1], p[1]]
        if reflexion:
            ax.plot([p[0], q[0]], [p[1], q[1]], color=GREY, lw=1.1, ls="--", zorder=2)
            ax.annotate("", xy=tuple(q), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.4, ls="--",
                                        shrinkA=0, shrinkB=0, mutation_scale=11))
            ax.annotate(f"R{name}", xy=tuple(q), xytext=(5, -12), textcoords="offset points",
                        color=RED, fontsize=11, fontweight="bold")
            xs.append(q[0])
            ys.append(q[1])
    weite = max(map(abs, xs + ys + [1])) * 1.3
    ax.plot([-weite * r[0], weite * r[0]], [-weite * r[1], weite * r[1]], color=GREY, lw=1.4,
            zorder=1, label="Gerade (Eigenvektor zu λ = 1)")
    _grenzen(ax, xs + [-1, 1], ys + [-1, 1])
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return _finish(fig)
