#!/usr/bin/env python3
"""
Zeichnungen zu SW 11 (Diagonalisierung, Spektralsatz).

2D: die quadratische Form xᵀAx = 1 als Ellipse/Hyperbel mit Hauptachsen
(Eigenvektoren), die Folge Aᵏx entlang der Eigenrichtungen und die
Diagonalisierung A = VΛV⁻¹ als Basiswechsel-Gitter.
3D: die Fläche z = xᵀAx (Schüssel bei positiv definit, Sattel bei indefinit)
und für 3×3 das Ellipsoid xᵀAx = 1.

Gestaltung wie in plots.py: Akzent (Lavendel) für Eigenvektoren, Tinte für das
Ergebnis, grau für Hilfslinien.
"""

from __future__ import annotations

from ..rechnen.core import Matrix, Vector
from ..rechnen.diagonalisierung import diagonalisieren, positiv_definit
from .. import design as D
from .plots import COLORS, GREY, INK, RED, _finish, _style_2d, _style_3d, _swiss
from matplotlib.colors import LinearSegmentedColormap

# Replicate: Creme → Orange (Schüssel), Charcoal → Creme → Orange (Sattel)
_KARTE_PD = LinearSegmentedColormap.from_list("lk_pd", [D.SURFACE_BONE, D.HERO_PINK, D.PRIMARY])
_KARTE_INDEF = LinearSegmentedColormap.from_list("lk_indef", [D.CHARCOAL, D.SURFACE_BONE, D.PRIMARY])
from .plots_abbildung import _pfeil

BLAU = COLORS[2]
_TIEF = "₀₁₂₃₄₅₆₇₈₉"


def _np(A):
    import numpy as np
    A = A if isinstance(A, Matrix) else Matrix(A)
    return np.array([[float(v) for v in r] for r in A.rows])


@_swiss
def plot_quadratische_form(A, titel: str = "", groesse: float = 5.5):
    """
    Folie 8, Aufgaben 1/2: die Kurve xᵀAx = 1 (Tinte). Positiv definit ist sie
    eine Ellipse, indefinit eine Hyperbel (dazu xᵀAx = −1 grau gestrichelt).
    Die Hauptachsen sind die Eigenvektoren xᵢ (Akzent), bei λᵢ > 0 mit der
    Halbachse 1/√λᵢ.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    r = positiv_definit(A)
    M = _np(r.A)
    if M.shape != (2, 2):
        raise ValueError("Gezeichnet wird xᵀAx = 1 in der Ebene (2×2)")
    lam, X = np.linalg.eigh(M)
    lam, X = lam[::-1], X[:, ::-1]                       # λ₁ ≥ λ₂ wie in den Lösungen
    pos = lam[lam > 1e-9]
    w = 1.6 / np.sqrt(pos.min()) if len(pos) else 2.0
    w = min(max(w, 2.0), 6.0)
    g = np.linspace(-w, w, 400)
    xx, yy = np.meshgrid(g, g)
    q = M[0, 0] * xx ** 2 + (M[0, 1] + M[1, 0]) * xx * yy + M[1, 1] * yy ** 2
    fig, ax = plt.subplots(figsize=(groesse, groesse))
    _style_2d(ax, titel or f"$x^TAx = 1$  ({r.art})")
    ax.contour(xx, yy, q, levels=[1], colors=[INK], linewidths=2)
    if (lam < -1e-9).any():
        ax.contour(xx, yy, q, levels=[-1], colors=[GREY], linewidths=1.3, linestyles="--")
    for i in range(2):
        d = X[:, i] * (1 if X[0, i] + X[1, i] >= 0 else -1)
        ax.plot([-2 * w * d[0], 2 * w * d[0]], [-2 * w * d[1], 2 * w * d[1]], color=GREY, lw=0.9, ls=":", zorder=1)
        ende = d / np.sqrt(lam[i]) if lam[i] > 1e-9 else d
        _pfeil(ax, tuple(ende), RED, f"x{'₁₂'[i]}")
    ax.set_xlim(-w, w)
    ax.set_ylim(-w, w)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.text(0.02, 0.02, "$x^TAx$ = " + r.quadratische_form
            + "".join(f"\nλ{'₁₂'[i]} = {lam[i]:.4g}" for i in range(2)), transform=ax.transAxes,
            fontsize=10, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85))
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_quadratische_form_3d(*matrizen, titel: str = "", groesse: float = 4.8):
    """
    Je Matrix ein Teilbild: 2×2 als Fläche z = xᵀAx (positiv definit: Schüssel,
    indefinit: Sattel, semi-definit: Rinne), 3×3 als Ellipsoid xᵀAx = 1 mit den
    Hauptachsen (nur positiv definit). Ohne Argument: A₂ (Schüssel) und A₁
    (Sattel) aus Aufgabe 1.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    matrizen = matrizen or ([[1, -2], [-2, 6]], [[1, 2], [2, 1]])
    fig = plt.figure(figsize=(groesse * len(matrizen), groesse))
    for k, A in enumerate(matrizen, 1):
        r = positiv_definit(A)
        M = _np(r.A)
        ax = fig.add_subplot(1, len(matrizen), k, projection="3d")
        if M.shape == (2, 2):
            g = np.linspace(-1.5, 1.5, 41)
            xx, yy = np.meshgrid(g, g)
            z = M[0, 0] * xx ** 2 + 2 * M[0, 1] * xx * yy + M[1, 1] * yy ** 2
            ax.plot_surface(xx, yy, z, cmap=_KARTE_PD if r.ist_positiv_definit else _KARTE_INDEF,
                            alpha=0.75, linewidth=0, antialiased=True)
            ax.contour(xx, yy, z, levels=[1], colors=[INK], offset=z.min(), linewidths=1.5)
            ax.scatter([0], [0], [0], color=INK, s=20)
            _style_3d(ax, titel or f"$z = x^TAx$: {r.art}")
            ax.set_zlabel("$x^TAx$")
        elif M.shape == (3, 3):
            if not r.ist_positiv_definit:
                raise ValueError("Ein Ellipsoid xᵀAx = 1 gibt es nur für positiv definite A")
            lam, X = np.linalg.eigh(M)
            u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 40), np.linspace(0, np.pi, 20))
            kugel = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])
            e = np.einsum("ij,jkl->ikl", X @ np.diag(1 / np.sqrt(lam)), kugel)
            ax.plot_surface(*e, color=RED, alpha=0.18, linewidth=0)
            ax.plot_wireframe(*e, color=RED, linewidth=0.3, alpha=0.5)
            for i in range(3):
                a = X[:, i] / np.sqrt(lam[i])
                ax.plot([-a[0], a[0]], [-a[1], a[1]], [-a[2], a[2]], color=INK, lw=1.8)
                ax.text(*a, f" λ = {lam[i]:.3g}", color=INK, fontsize=9)
            m = float(np.abs(e).max())
            ax.set_xlim(-m, m)
            ax.set_ylim(-m, m)
            ax.set_zlim(-m, m)
            ax.set_box_aspect([1, 1, 1])
            _style_3d(ax, titel or "Ellipsoid $x^TAx = 1$")
        else:
            raise ValueError("Gezeichnet werden 2×2 (Fläche) und 3×3 (Ellipsoid)")
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_potenzfolge(A=((1, 2), (1, 0)), x0=(1, 0), k: int = 5, titel: str = "",
                     groesse: float = 5.5):
    """
    Folien 23 bis 25: die Punkte uₖ = Aᵏu₀ (Tinte, nummeriert) und die
    Eigenrichtungen (Akzent). Der Anteil zum betragsgrössten Eigenwert wächst
    am schnellsten, die Folge legt sich an dessen Eigenvektor an.
    Standard: A = [1 2; 1 0], u₀ = [1, 0]ᵀ von Folie 25.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    A = A if isinstance(A, Matrix) else Matrix(A)
    r = diagonalisieren(A)
    if A.n != 2 or r.komplex:
        raise ValueError("Gezeichnet wird eine 2×2-Matrix mit reellen Eigenwerten")
    u = [x0 if isinstance(x0, Vector) else Vector(x0)]
    for _ in range(k):
        u.append(A @ u[-1])
    P = np.array([[float(v) for v in p] for p in u])
    fig, ax = plt.subplots(figsize=(groesse, groesse))
    _style_2d(ax, titel or "$u_k = A^k u_0$")
    w = float(np.abs(P).max()) * 1.15 + 0.5
    for i, x in enumerate(r.eigenvektoren):
        d = np.array([float(v) for v in x])
        d = d / np.linalg.norm(d)
        lam = r.eigenwerte[min(i, len(r.eigenwerte) - 1)]
        ax.plot([-w * d[0], w * d[0]], [-w * d[1], w * d[1]], color=RED if i == 0 else BLAU,
                lw=1.3, ls="--", label=f"x{_TIEF[i + 1]}, λ{_TIEF[i + 1]} = {float(lam):.4g}", zorder=1)
    ax.plot(P[:, 0], P[:, 1], color=GREY, lw=1, zorder=2)
    ax.plot(P[:, 0], P[:, 1], "o", color=INK, ms=6, zorder=3)
    for i, p in enumerate(P):
        ax.annotate(f"u{i}".translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")), p,
                    xytext=(6, -12) if i % 2 else (-16, 6), textcoords="offset points", fontsize=10, color=INK)  # abwechselnd, sonst überlappen u₀/u₁
    ax.set_xlim(-w, w)
    ax.set_ylim(-w, w)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_diagonalisierung(A=((2, 1), (6, 1)), titel: str = "", groesse: float = 3.6):
    """
    Folie 12 als Basiswechsel: Ax = VΛV⁻¹x in drei Schritten. (1) Gitter der
    Eigenbasis x₁, x₂ im Standardbild, (2) V⁻¹: in Eigenkoordinaten ist es das
    Einheitsgitter, (3) Λ streckt die Achsen um λ₁, λ₂, (4) V: zurück, das ist
    A angewandt auf das Gitter aus (1). Standard: Aufgabe 3.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    r = diagonalisieren(A)
    if not r.diagonalisierbar or r.A.n != 2:
        raise ValueError("Gezeichnet wird eine diagonalisierbare 2×2-Matrix")
    V = _np(r.V)
    L = _np(r.Lambda)
    Vi = np.linalg.inv(V)
    t = np.linspace(-1, 1, 5)

    def gitter(T):
        linien = []
        for s in t:
            linien.append(T @ np.array([[s, s], [-1, 1]]))
            linien.append(T @ np.array([[-1, 1], [s, s]]))
        return linien

    stufen = [(V, "Eigenbasis x₁, x₂", ("x₁", "x₂")),
              (np.eye(2), "V⁻¹: Eigenkoordinaten", ("e₁", "e₂")),
              (L, "Λ: Streckung um λ₁, λ₂", ("λ₁e₁", "λ₂e₂")),
              (V @ L, "V: zurück, = A·Gitter", ("λ₁x₁", "λ₂x₂"))]
    fig, axes = plt.subplots(2, 2, figsize=(groesse * 2.1, groesse * 2.2))
    for ax, (T, kopf, namen) in zip(axes.flat, stufen):
        _style_2d(ax, kopf)
        for li in gitter(T):
            ax.plot(li[0], li[1], color=GREY, lw=0.8, alpha=0.7, zorder=1)
        for i in range(2):
            _pfeil(ax, tuple(T[:, i]), RED if i == 0 else BLAU, namen[i])
        m = float(np.abs(np.hstack(gitter(T))).max()) * 1.15
        ax.set_xlim(-m, m)
        ax.set_ylim(-m, m)
    fig.suptitle(titel or "A = VΛV⁻¹ (Folie 12)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _finish(fig)
