#!/usr/bin/env python3
"""
Zeichnungen zu SW 12 (Singulärwertzerlegung I).

plot_svd_abbildung   Folie 11: Einheitskreis → Vᵀ → Σ → U → Ellipse (vier Felder)
plot_svd_kugel       Einheitskugel → Ellipsoid mit Halbachsen σᵢuᵢ (3×3)
plot_bildkompression Folie 6: Rang-k-Approximation, k = 5, 10, 15, 20, 25 und Original
plot_singulaerwerte  Spektrum σ₁ ≥ σ₂ ≥ … (wie schnell die Werte abfallen)

Gestaltung wie plots.py: Akzent für das Gegebene (vᵢ, Kreis), Tinte für das
Ergebnis (σᵢuᵢ, Ellipse), grau gestrichelt für Hilfslinien.
"""

from __future__ import annotations

from ..rechnen.svd import rang_k_approximation, singulaerwertzerlegung, testbild
from .. import design as D
from .plots import COLORS, GREY, INK, RED, _finish, _style_2d, _style_3d, _swiss

PFEILE = (INK, D.CHARCOAL, D.BODY)   # Richtungen in Grautönen, Orange bleibt dem Bild
from .plots_abbildung import _pfeil


def _np(M):
    import numpy as np
    return np.array([[float(x) for x in r] for r in M.rows])


@_swiss
def plot_svd_abbildung(A, titel: str = "", groesse: float = 3.6):
    """
    Folie 11 für eine 2×2-Matrix: x auf dem Einheitskreis mit v₁, v₂ (Akzent),
    nach Vᵀ (vᵢ → eᵢ), nach Σ (Achsenellipse σ₁e₁, σ₂e₂), nach U (Ellipse
    mit Halbachsen σ₁u₁ = Av₁, σ₂u₂ = Av₂, Tinte).
    """
    import matplotlib.pyplot as plt
    import numpy as np

    r = singulaerwertzerlegung(A)
    if (r.m, r.n) != (2, 2):
        raise ValueError("Gezeichnet wird eine 2×2-Matrix (Abbildung der Ebene)")
    U, S, V = _np(r.U), _np(r.S), _np(r.V)
    t = np.linspace(0, 2 * np.pi, 200)
    kreis = np.vstack([np.cos(t), np.sin(t)])
    stufen = [("x auf dem Einheitskreis", np.eye(2), V, ("v₁", "v₂")),
              ("nach $V^T$: Drehung/Spiegelung", V.T, np.eye(2), ("e₁", "e₂")),
              ("nach Σ: Streckung", S @ V.T, S, ("σ₁e₁", "σ₂e₂")),
              (r"nach $U$: $Ax = U\Sigma V^T x$", U @ S @ V.T, U @ S, ("σ₁u₁", "σ₂u₂"))]
    weite = max(1.0, float(np.abs(S).max())) * 1.3
    fig, axs = plt.subplots(1, 4, figsize=(groesse * 4, groesse + 0.4))
    for k, (ax, (kopf, M, pfeile, namen)) in enumerate(zip(axs, stufen)):
        _style_2d(ax, kopf)
        bild = M @ kreis
        farbe = D.PLOT_ORIGINAL if k == 0 else RED
        ax.fill(*bild, color=farbe, alpha=0.08, lw=0)
        ax.plot(*bild, color=farbe, lw=1.8)
        for j in range(2):
            if np.linalg.norm(pfeile[:, j]) > 1e-9:
                _pfeil(ax, tuple(pfeile[:, j]), PFEILE[j], namen[j])
        ax.set_xlim(-weite, weite)
        ax.set_ylim(-weite, weite)
    fig.suptitle(titel or "Jede lineare Abbildung: Drehung – Streckung – Drehung (Folie 11)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _finish(fig)


@_swiss
def plot_svd_kugel(A, titel: str = "", groesse: float = 4.8):
    """
    Links die Einheitskugel mit v₁, v₂, v₃ (Akzent), rechts das Bild A·Kugel:
    ein Ellipsoid mit den Halbachsen σᵢuᵢ = Avᵢ (Tinte). Für 3×3-Matrizen.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    r = singulaerwertzerlegung(A)
    if (r.m, r.n) != (3, 3):
        raise ValueError("Gezeichnet wird eine 3×3-Matrix (Kugel → Ellipsoid)")
    Af, V, U = _np(r.A), _np(r.V), _np(r.U)
    s = [float(x) for x in r.sigma]
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 40), np.linspace(0, np.pi, 20))
    kugel = np.stack([np.cos(a) * np.sin(b), np.sin(a) * np.sin(b), np.cos(b)])
    ell = np.einsum("ij,jkl->ikl", Af, kugel)
    weite = max(1.0, max(s)) * 1.15
    fig = plt.figure(figsize=(groesse * 2, groesse))
    for k, (flaeche, achsen, namen, farbe, kopf) in enumerate((
            (kugel, V, ["v₁", "v₂", "v₃"], D.PLOT_ORIGINAL, "Einheitskugel, vᵢ"),
            (ell, U * s, ["σ₁u₁", "σ₂u₂", "σ₃u₃"], RED, "Ellipsoid A·Kugel, σᵢuᵢ = Avᵢ"))):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        _style_3d(ax, kopf)
        ax.plot_wireframe(*flaeche, color=farbe, alpha=0.18, lw=0.5, rstride=2, cstride=2)
        lim0 = 1.15 if k == 0 else weite
        for j in range(3):
            v = achsen[:, j]
            ax.plot([0, v[0]], [0, v[1]], [0, v[2]], color=PFEILE[j], lw=2.2)
            lage = v / max(np.linalg.norm(v), 1e-9) * max(np.linalg.norm(v) * 1.08, 0.35 * lim0)  # kurze Achsen: Name nicht im Zentrum
            ax.text(*lage, namen[j], color=PFEILE[j], fontsize=11, fontweight="bold")
        lim = 1.15 if k == 0 else weite
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect([1, 1, 1])
    fig.suptitle(titel or "σ = " + ", ".join(f"{x:.4g}" for x in s), x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_bildkompression(bild=None, ks=(5, 10, 15, 20, 25), groesse: float = 2.6):
    """
    Folie 6: das Bild (Standard: testbild(), 49×83) mit k Singulärwerten
    rekonstruiert, Aₖ = σ₁u₁v₁ᵀ + … + σₖuₖvₖᵀ, und das Original zum Vergleich.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    A = testbild() if bild is None else np.asarray(bild, dtype=float)
    m, n = A.shape
    rg = np.linalg.matrix_rank(A)
    felder = [(rang_k_approximation(A, k), f"{k} von {rg} Singulärwerten") for k in ks]
    felder.append((A, "Original"))
    spalten = 3
    zeilen = -(-len(felder) // spalten)
    fig, axs = plt.subplots(zeilen, spalten, figsize=(groesse * spalten * max(1, n / m) * 0.75,
                                                      groesse * zeilen))
    for ax in np.ravel(axs):
        ax.axis("off")
    for ax, (B, kopf) in zip(np.ravel(axs), felder):
        ax.imshow(B, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(kopf, fontsize=10.5)
    fig.suptitle(f"{m}×{n}-Graustufenbild: " + r"$A \approx \sum_{i=1}^{k} \sigma_i u_i v_i^T$ (Folie 6)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_singulaerwerte(A=None, k: int | None = 10, groesse: float = 4.5):
    """
    Singulärwert-Spektrum σ₁ ≥ σ₂ ≥ … ≥ 0 (Standard: testbild()); die ersten k
    (Approximation) in Tinte, der Rest grau. Rechts der Anteil Σᵢ≤ₖ σᵢ² / Σ σᵢ².
    """
    import matplotlib.pyplot as plt
    import numpy as np

    A = testbild() if A is None else np.asarray(
        [[float(x) for x in r] for r in A.rows] if hasattr(A, "rows") else A, dtype=float)
    s = np.linalg.svd(A, compute_uv=False)
    i = np.arange(1, len(s) + 1)
    k = len(s) if k is None else min(k, len(s))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(groesse * 2.2, groesse))
    _style_2d(ax, "Singulärwerte σᵢ")
    ax.set_aspect("auto")
    ax.vlines(i, 0, s, color=[INK if j <= k else GREY for j in i], lw=1.6)
    ax.plot(i, s, "o", color=RED, ms=3.5, zorder=3)
    ax.set_xlabel("i")
    _style_2d(bx, "Erfasster Anteil Σσᵢ² (Energie)")
    bx.set_aspect("auto")
    anteil = np.cumsum(s ** 2) / np.sum(s ** 2)
    bx.plot(i, anteil, color=INK, lw=1.8)
    bx.axvline(k, color=GREY, ls="--", lw=1.2)
    bx.annotate(f"k = {k}: {anteil[k - 1]:.1%}", xy=(k, anteil[k - 1]), xytext=(8, -16),
                textcoords="offset points", color=INK, fontsize=10)
    bx.set_ylim(min(anteil) * 0.98, 1.005)
    bx.set_xlabel("k")
    fig.tight_layout()
    return _finish(fig)
