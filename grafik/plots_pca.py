#!/usr/bin/env python3
"""
Zeichnungen zu SW 13 (PCA und Pseudoinverse).

plot_pca_zentrierung  Rohdaten X̃ mit Schwerpunkt → zentrierte Daten X = M X̃
plot_pca_hauptachsen  Kovarianz-Ellipse (1σ, 2σ), Hauptachsen vᵢ mit Länge √λᵢ
plot_pca_projektion   Projektion auf die erste Hauptachse, erhaltene Varianz
plot_pca_scores       Scores UΣ = XV im Hauptachsensystem (dekorreliert)
plot_pca_iris         3 synthetische Gruppen, 4 Variablen: PC1 gegen PC2 und Scree-Plot
plot_pseudoinverse    Einheitskreis unter A und unter A⁺ = VΣ⁺Uᵀ (auch singulär)

Reine Zeichenfunktionen auf numpy-Daten (Spalten = Variablen, m Zeilen = Samples);
gerechnet wird mit np.linalg. Gestaltung wie plots_svd.py: Daten in Charcoal,
Hervorgehobenes (Schwerpunkt, Projektion, Bild) in Orange, Text in Tinte,
Gruppen zusätzlich über Marker-Form unterscheidbar (Farbe nie allein).
"""

from __future__ import annotations

__all__ = ["plot_pca_zentrierung", "plot_pca_hauptachsen", "plot_pca_projektion",
           "plot_pca_scores", "plot_pca_iris", "plot_pseudoinverse"]

from .. import design as D
from .plots import GREY, INK, RED, TITLE, _finish, _style_2d, _swiss
from .plots_svd import _LW, PFEILE, _achse, _halo, _zahl

_TOL = 1e-12


def _daten(X, spalten: int = 2, name: str = "X"):
    """X als float-Array (m, spalten); Matrix aus dem Kit, Listen und Arrays gehen."""
    import numpy as np
    try:
        a = (np.array([[float(x) for x in r] for r in X.rows]) if hasattr(X, "rows")
             else np.asarray(X, dtype=float))
    except (TypeError, ValueError):
        raise ValueError(f"{name} muss eine Zahlentabelle sein (Zeilen = Samples)") from None
    if a.ndim != 2 or a.shape[1] != spalten:
        raise ValueError(f"{name} braucht {spalten} Spalten (Variablen) und m Zeilen (Samples), "
                         f"erhalten: Form {a.shape}")
    if a.shape[0] < 3:
        raise ValueError(f"{name} braucht mindestens 3 Samples")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} enthält nan oder inf")
    return a


def _zentriert(a):
    """X = M X̃ mit M = I − (1/m)·11ᵀ: Spaltenmittel abziehen."""
    return a - a.mean(axis=0)


def _hauptachsen(X):
    """(λ absteigend, V, C) aus C = XᵀX/(m−1); Vorzeichen: grösste Komponente von vᵢ positiv."""
    import numpy as np
    C = X.T @ X / (X.shape[0] - 1)
    lam, V = np.linalg.eigh(C)
    lam, V = np.clip(lam[::-1], 0.0, None), V[:, ::-1].copy()
    for j in range(V.shape[1]):
        if V[np.argmax(np.abs(V[:, j])), j] < 0:
            V[:, j] *= -1
    if lam.sum() < _TOL:
        raise ValueError("Die Daten haben keine Streuung (alle Samples gleich)")
    return lam, V, C


def _ellipse(V, lam, c, t=None):
    """Punkte der c-σ-Kovarianz-Ellipse: V diag(c·√λ) (cos t, sin t)."""
    import numpy as np
    t = np.linspace(0, 2 * np.pi, 240) if t is None else t
    return V @ (c * np.sqrt(lam)[:, None] * np.vstack([np.cos(t), np.sin(t)]))


def _rahmen(ax, *punktmengen, rand: float = 1.18, mind: float = 1.0):
    """Quadratische Grenzen um alle Punkte (Ursprung inklusive), gleiche Skala auf beiden Achsen."""
    import numpy as np
    w = max([mind] + [float(np.abs(p).max()) for p in punktmengen]) * rand
    ax.set_xlim(-w, w)
    ax.set_ylim(-w, w)
    return w


def _kopf(ax, titel: str, formel: str = ""):
    ax.set_title(titel, loc="left", pad=26 if formel else 12, **TITLE)
    if formel:
        ax.text(0, 1.03, formel, transform=ax.transAxes, va="bottom", fontsize=10.5, color=D.BODY)


def _schluessel(fig, text: str, x: float = 0.03, y: float = 0.015):
    fig.text(x, y, text, fontsize=9, color=D.BODY, ha="left", va="bottom", linespacing=1.5)


def _punkte(ax, P, **kw):
    """Samples: gefüllte Kreise in Charcoal mit Seitenfarbe als Rand."""
    kw = {"color": D.PLOT_ORIGINAL, "ms": 5.5, "mec": D.PLOT_BG, "mew": 0.7, "zorder": 4, **kw}
    ax.plot(*P, "o", **kw)


@_swiss
def plot_pca_zentrierung(X_tilde, groesse: float = 4.2):
    """
    Links die Rohdaten X̃ (m Zeilen = Samples, 2 Spalten = Variablen) mit
    Schwerpunkt x̄ und Pfeil −x̄ zum Ursprung, rechts X = M X̃ mit Schwerpunkt im
    Ursprung (M = I − 𝟙𝟙ᵀ/m). Gleiche Skala links und rechts.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import FancyArrowPatch

    Xt = _daten(X_tilde, 2, "X_tilde")
    m = Xt.shape[0]
    M = np.eye(m) - np.ones((m, m)) / m
    X = M @ Xt
    mu = Xt.mean(axis=0)
    fig, axs = plt.subplots(1, 2, figsize=(groesse * 1.75, groesse + 0.9))             # 7.35 Zoll breit
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.26, top=0.77, wspace=0.42)
    for ax in axs:
        _style_2d(ax)
        ax.set_xlabel("x₁")
        ax.set_ylabel("x₂", rotation=0, labelpad=10)
    # gemeinsame Grenzen: Rohdaten, Ursprung und zentrierte Daten passen in dasselbe Quadrat
    lo, hi = np.minimum(Xt.min(0), 0), np.maximum(Xt.max(0), 0)
    mitte, w = (lo + hi) / 2, float((hi - lo).max()) / 2 * 1.2 + 1e-9
    for ax, c in zip(axs, (mitte, mitte * 0)):
        ax.set_xlim(c[0] - w, c[0] + w)
        ax.set_ylim(c[1] - w, c[1] + w)
    a, b = axs
    _kopf(a, "Rohdaten", r"$\tilde{X}$: m Samples, Schwerpunkt $\bar{x}$")
    _punkte(a, Xt.T)
    a.plot(*mu, "D", color=RED, ms=9, mec=INK, mew=1.1, zorder=7)
    a.annotate("Schwerpunkt x̄", xy=mu, xytext=(10, 10), textcoords="offset points", fontsize=10.5,
               fontweight="bold", color=INK, path_effects=_halo(), zorder=8)
    a.plot(0, 0, "+", color=INK, ms=9, mew=1.4, zorder=6)
    if np.linalg.norm(mu) > 1e-9 * w:
        a.add_patch(FancyArrowPatch(tuple(mu), (0, 0), arrowstyle="-|>", mutation_scale=13, color=INK,
                                    lw=1.6, shrinkA=7, shrinkB=2, zorder=6, ls="-"))
        a.annotate("−x̄", xy=mu / 2, xytext=(-8, 8) if mu[0] * mu[1] >= 0 else (8, 8),
                   textcoords="offset points", fontsize=11, fontweight="bold", color=INK,
                   ha="center", path_effects=_halo(), zorder=8)
    b.set_ylabel("")                                         # Platz für den Pfeil M
    _kopf(b, "Zentriert", r"$X = M\tilde{X}$: Schwerpunkt im Ursprung")
    _punkte(b, X.T)
    b.plot(0, 0, "D", color=RED, ms=9, mec=INK, mew=1.1, zorder=7)
    b.annotate("Schwerpunkt = 0", xy=(0, 0), xytext=(10, 10), textcoords="offset points", fontsize=10.5,
               fontweight="bold", color=INK, path_effects=_halo(), zorder=8)
    fig.canvas.draw()
    pa, pb = a.get_position(), b.get_position()
    y = (pa.y0 + pa.y1) / 2
    fig.add_artist(FancyArrowPatch((pa.x1 + 0.008, y), (pb.x0 - 0.05, y), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.3))
    fig.text((pa.x1 + pb.x0) / 2 - 0.02, y + 0.015, "M", ha="center", va="bottom", fontsize=11,
             fontweight="bold", color=INK)
    fig.suptitle("Zentrieren: den Schwerpunkt in den Ursprung schieben", x=0.03, y=0.985, ha="left",
                 fontsize=12.5, **TITLE)
    _schluessel(fig, f"● Sample (m = {m})    ◆ Schwerpunkt    + Ursprung    x̄ = ({_zahl(mu[0])}, {_zahl(mu[1])})\n"
                "gleiche Skala in beiden Feldern")
    return _finish(fig)


@_swiss
def plot_pca_hauptachsen(X, groesse: float = 4.8):
    """
    Zentrierte 2D-Daten X, Kovarianz-Ellipse (1σ gestrichelt-fein, 2σ) aus
    C = XᵀX/(m−1) und die Hauptachsen v₁, v₂ als Pfeile der Länge √λᵢ.
    Beschriftet: λᵢ und der erklärte Anteil λᵢ/(λ₁+λ₂).
    """
    import matplotlib.pyplot as plt
    import numpy as np

    X = _zentriert(_daten(X))
    lam, V, C = _hauptachsen(X)
    anteil = lam / lam.sum()
    fig, ax = plt.subplots(figsize=(groesse + 1.6, groesse + 0.9))
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.2, top=0.8)
    _style_2d(ax)
    _kopf(ax, "Hauptachsen und Kovarianz-Ellipse", r"$C = X^T X/(m-1)$,  $C\,v_i = \lambda_i v_i$")
    e1, e2 = _ellipse(V, lam, 1), _ellipse(V, lam, 2)
    _rahmen(ax, X.T, e2)
    _punkte(ax, X.T, ms=4.6)
    ax.fill(*e2, color=RED, alpha=0.05, lw=0, zorder=1)
    ax.plot(*e2, color=GREY, lw=1.3, ls=(0, (4, 3)), zorder=3)
    ax.plot(*e1, color=RED, lw=2.0, zorder=3)
    for c, v in ((1, V[:, 1]), (2, V[:, 1])):                  # Ellipsen-Namen auf der kurzen Achse
        p = -c * np.sqrt(lam[1]) * v
        ax.annotate(f"{c}σ", xy=p, xytext=tuple(-v * 11), textcoords="offset points", ha="center",
                    va="center", fontsize=10, color=INK, fontweight="bold", path_effects=_halo(), zorder=6)
    for j in range(2):
        _achse(ax, V[:, j] * np.sqrt(lam[j]), PFEILE[j], f"v{'₁₂'[j]}", _LW[j] + 0.4, abstand=13)
    ax.plot(0, 0, "D", color=RED, ms=6, mec=INK, mew=1.0, zorder=7)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂", rotation=0, labelpad=10)
    ax.text(0.97, 0.04, "\n".join(f"λ{'₁₂'[j]} = {_zahl(lam[j])}  →  {anteil[j]:.1%}" for j in range(2)),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5, fontweight="bold", color=INK,
            linespacing=1.5, path_effects=_halo(), zorder=8)
    _schluessel(fig, "Pfeillänge vᵢ = √λᵢ (1σ)    durchgezogen: 1σ-Ellipse, gestrichelt: 2σ\n"
                "Anteil = λᵢ/(λ₁+λ₂)", x=0.1)
    return _finish(fig)


@_swiss
def plot_pca_projektion(X, k: int = 1, groesse: float = 4.8):
    """
    Daten und ihre Projektion auf die ersten k Hauptachsen (k = 1: auf die Gerade
    durch 0 in Richtung v₁). Lotstrecken dünn, projizierte Punkte orange (Raute);
    im Titel der erhaltene Varianzanteil (λ₁+…+λₖ)/(λ₁+λ₂).
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if k not in (1, 2):
        raise ValueError("k muss 1 oder 2 sein (zwei Variablen)")
    X = _zentriert(_daten(X))
    lam, V, _ = _hauptachsen(X)
    anteil = float(lam[:k].sum() / lam.sum())
    Vk = V[:, :k]
    P = X @ Vk @ Vk.T                                         # Projektion XVₖVₖᵀ
    fig, ax = plt.subplots(figsize=(groesse + 1.2, groesse + 0.8))
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.2, top=0.8)
    _style_2d(ax)
    _kopf(ax, f"Projektion auf PC1{' und PC2' if k == 2 else ''}: {anteil:.1%} der Varianz erhalten",
          r"$X V_k V_k^T$: Lot auf die Hauptachse" if k == 1 else r"$X V V^T = X$: nichts geht verloren")
    w = _rahmen(ax, X.T)
    if k == 1:
        d = V[:, 0] * w * 1.6
        ax.plot(*np.c_[-d, d], color=INK, lw=1.1, zorder=2)
    for x, p in zip(X, P):
        ax.plot(*np.c_[x, p], color=GREY, lw=0.8, zorder=2)
    _punkte(ax, X.T, color="none", mec=D.CHARCOAL, mew=1.1, ms=5.5)
    ax.plot(*P.T, "D", color=RED, ms=5.2, mec=INK, mew=0.8, zorder=5)
    _achse(ax, V[:, 0] * np.sqrt(lam[0]), INK, "v₁", 2.4, abstand=13)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂", rotation=0, labelpad=10)
    verloren = 1 - anteil
    ax.text(0.97, 0.04, f"verloren: {verloren:.1%}", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10.5, fontweight="bold", color=INK, path_effects=_halo(), zorder=8)
    _schluessel(fig, "○ Sample    ◆ projizierter Punkt    dünne Linie: Lot (verlorener Rest)", x=0.1)
    return _finish(fig)


@_swiss
def plot_pca_scores(X, groesse: float = 4.4):
    """
    Scores UΣ = XV: die Daten im Hauptachsensystem (PC1 waagrecht, PC2 senkrecht).
    Dort sind die Variablen dekorreliert; die Streuung entlang PCi ist λᵢ.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    X = _zentriert(_daten(X))
    m = X.shape[0]
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    for j in range(2):                                         # gleiche Vorzeichen wie _hauptachsen
        if Vt[j, np.argmax(np.abs(Vt[j]))] < 0:
            Vt[j] *= -1
            U[:, j] *= -1
    Z = X @ Vt.T                                               # = UΣ
    lam = s ** 2 / (m - 1)
    if lam.sum() < _TOL:
        raise ValueError("Die Daten haben keine Streuung (alle Samples gleich)")
    anteil = lam / lam.sum()
    korr = lambda A: float(np.corrcoef(A.T)[0, 1]) if A[:, 0].std() > 0 and A[:, 1].std() > 0 else 0.0
    fig, ax = plt.subplots(figsize=(groesse + 2.2, groesse * 0.8 + 1.0))
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.2, top=0.78)
    _style_2d(ax)
    _kopf(ax, "Scores im Hauptachsensystem", r"$U\Sigma = XV$: Koordinaten bezüglich $v_1, v_2$")
    e2 = _ellipse(np.eye(2), lam, 2)
    wx = max(float(np.abs(Z[:, 0]).max()), float(e2[0].max())) * 1.12
    wy = max(float(np.abs(Z[:, 1]).max()) * 1.2, wx * 0.3)         # gleiche Skala, aber nur so hoch wie nötig
    ax.set_xlim(-wx, wx)
    ax.set_ylim(-wy, wy)
    _punkte(ax, Z.T, ms=4.8)
    ax.plot(*_ellipse(np.eye(2), lam, 1), color=RED, lw=1.8, zorder=3)
    ax.plot(*_ellipse(np.eye(2), lam, 2), color=GREY, lw=1.2, ls=(0, (4, 3)), zorder=3)
    ax.plot(0, 0, "D", color=RED, ms=6, mec=INK, mew=1.0, zorder=7)
    ax.set_xlabel(f"PC1 ({anteil[0]:.1%} der Varianz)")
    ax.set_ylabel(f"PC2 ({anteil[1]:.1%})", rotation=90, labelpad=6)
    r_ = lambda A: f"{(korr(A) if abs(korr(A)) >= 5e-3 else 0.0):+.2f}".replace("+0.00", "0.00")
    ax.text(0.97, 0.04, f"r(x₁, x₂) = {r_(X)}\nr(PC1, PC2) = {r_(Z)}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5, fontweight="bold",
            color=INK, linespacing=1.5, path_effects=_halo(), zorder=8)
    _schluessel(fig, "r = Korrelation vorher (x₁, x₂) und nachher (PC1, PC2)    "
                "1σ-Ellipse, gestrichelt 2σ", x=0.1)
    return _finish(fig)


def _iris_daten():
    """Drei synthetische, iris-ähnliche Gruppen zu je 50 Samples, 4 Variablen (fester Seed 13)."""
    import numpy as np
    rng = np.random.default_rng(13)
    R = np.array([[1, .2, .7, .6], [.2, 1, .1, .2], [.7, .1, 1, .8], [.6, .2, .8, 1]])
    mu = np.array([[5.0, 3.4, 1.5, 0.25], [5.9, 2.8, 4.3, 1.3], [6.6, 3.0, 5.5, 2.0]])
    sd = np.array([[.35, .38, .17, .10], [.50, .31, .47, .20], [.60, .32, .55, .27]])
    X = np.vstack([rng.multivariate_normal(mu[g], np.outer(sd[g], sd[g]) * R, 50) for g in range(3)])
    return X, np.repeat(np.arange(3), 50)


@_swiss
def plot_pca_iris(groesse: float = 5.0):
    """
    PCA an 3 synthetischen, iris-ähnlichen Gruppen (4 Variablen, 3×50 Samples, Seed 13;
    kein Download). Oben PC1 gegen PC2 (Gruppen mit Farbe und Marker-Form), darunter
    der Scree-Plot: erklärte Varianz je PC und kumulativ.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    Xt, g = _iris_daten()
    X = _zentriert(Xt)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    for j in range(4):
        if Vt[j, np.argmax(np.abs(Vt[j]))] < 0:
            Vt[j] *= -1
    Z = X @ Vt.T
    lam = s ** 2 / (X.shape[0] - 1)
    anteil = lam / lam.sum()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(groesse * 1.45, groesse * 1.75),   # 7.25 Zoll breit, untereinander
                                 gridspec_kw=dict(height_ratios=[1.15, 1]))
    fig.subplots_adjust(left=0.1, right=0.975, bottom=0.115, top=0.86, hspace=0.52)
    _style_2d(ax)
    _kopf(ax, "PC1 gegen PC2", r"Scores $U\Sigma = XV$, Gruppe nach Farbe und Form")
    stil = [dict(marker="o", mfc=INK, mec=D.PLOT_BG, ms=6.0, label="Gruppe A"),
            dict(marker="s", mfc=RED, mec=D.PLOT_BG, ms=5.8, label="Gruppe B"),
            dict(marker="^", mfc="none", mec=D.CHARCOAL, mew=1.3, ms=6.4, label="Gruppe C")]
    for j, kw in enumerate(stil):
        ax.plot(*Z[g == j, :2].T, ls="", zorder=4, **{"mew": 0.7, **kw})
    ax.set_xlim(Z[:, 0].min() - 0.4, Z[:, 0].max() + 0.4)
    ax.set_ylim(Z[:, 1].min() - 0.4, Z[:, 1].max() + 0.4)
    ax.set_xlabel(f"PC1 ({anteil[0]:.1%})")
    ax.set_ylabel(f"PC2 ({anteil[1]:.1%})")
    ax.legend(loc="upper left", fontsize=10, handletextpad=0.3, borderaxespad=0.2, labelcolor=INK)
    _style_2d(bx)
    _kopf(bx, "Scree-Plot", "erklärte Varianz λᵢ/Σλ")
    bx.set_aspect("auto")
    i = np.arange(1, 5)
    bx.bar(i, anteil, width=0.55, color=[RED] + [D.PLOT_ORIGINAL] * 3, zorder=3)
    for x, p in zip(i, anteil):
        bx.text(x, p + 0.02, f"{p:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold",
                color=INK, path_effects=_halo(), zorder=6)
    bx.plot(i, np.cumsum(anteil), "-o", color=INK, lw=1.4, ms=4.5, mec=D.PLOT_BG, zorder=5)
    bx.annotate(f"kumulativ: {anteil[:2].sum():.1%} bei PC2", xy=(2, anteil[:2].sum()), xytext=(8, -6),
                textcoords="offset points", fontsize=10, color=INK, va="top", path_effects=_halo())
    bx.set_xticks(i, [f"PC{j}" for j in i])
    bx.set_ylim(0, 1.1)
    bx.set_xlim(0.4, 4.6)
    bx.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.suptitle("PCA: 4 Variablen auf wenige Hauptkomponenten", x=0.03, y=0.985, ha="left",
                 fontsize=12.5, **TITLE)
    _schluessel(fig, "Synthetische, iris-ähnliche Daten (3×50 Samples, nur zentriert, nicht standardisiert)\n"
                "Balken: je PC, Linie: kumulativ", x=0.03)
    return _finish(fig)


@_swiss
def plot_pseudoinverse(A, groesse: float = 4.6):
    """
    2×2-Matrix A (auch singulär, z. B. (1 1; 2 2)): links der Einheitskreis und sein
    Bild unter A (Ellipse oder Strecke), rechts das Bild unter A⁺ = VΣ⁺Uᵀ mit den
    Kehrwerten 1/σᵢ (σᵢ = 0 bleibt 0). Dazu der Rang r; gestrichelt rechts
    A⁺A·Kreis, die Projektion auf den Zeilenraum C(Aᵀ).
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import FancyArrowPatch

    try:
        A = (np.array([[float(x) for x in r] for r in A.rows]) if hasattr(A, "rows")
             else np.asarray(A, dtype=float))
    except (TypeError, ValueError):
        raise ValueError("A muss eine Zahlentabelle sein") from None
    if A.shape != (2, 2):
        raise ValueError("Gezeichnet wird eine 2×2-Matrix (Abbildung der Ebene)")
    if not np.all(np.isfinite(A)):
        raise ValueError("A enthält nan oder inf")
    U, s, Vt = np.linalg.svd(A)
    V = Vt.T
    tol = 2 * np.finfo(float).eps * max(float(s[0]), 1e-300)   # wie np.linalg.matrix_rank/pinv
    r = int(np.sum(s > tol * 1e3)) if s[0] > 0 else 0
    sp = np.array([1 / x if j < r else 0.0 for j, x in enumerate(s)])
    Aplus = V @ np.diag(sp) @ U.T                              # A⁺ = V Σ⁺ Uᵀ
    if not np.allclose(Aplus, np.linalg.pinv(A), atol=1e-9 * max(1.0, float(sp.max()))):
        raise RuntimeError("A⁺ aus der SVD weicht von np.linalg.pinv ab")
    t = np.linspace(0, 2 * np.pi, 240)
    kreis = np.vstack([np.cos(t), np.sin(t)])
    w = np.arange(12) * 2 * np.pi / 12
    punkte = np.vstack([np.cos(w), np.sin(w)])
    gitter = []
    for c in (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75):
        h = np.sqrt(1 - c * c)
        u = np.linspace(-h, h, 40)
        gitter += [np.vstack([np.full_like(u, c), u]), np.vstack([u, np.full_like(u, c)])]
    fig, axs = plt.subplots(1, 2, figsize=(groesse * 1.6, groesse + 1.5))                # 7.36 Zoll breit
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.3, top=0.8, wspace=0.42)
    felder = [(A, "A: Einheitskreis → Bild", rf"$Ax = U\Sigma V^T x$,  Rang $r = {r}$",
               [(V[:, j], s[j] * U[:, j], f"σ{'₁₂'[j]}u{'₁₂'[j]}") for j in range(r)]),
              (Aplus, "A⁺: Einheitskreis → Bild", r"$A^{+} = V\Sigma^{+}U^T$:  $v_i/\sigma_i$ statt $\sigma_i u_i$",
               [(U[:, j], V[:, j] / s[j], f"v{'₁₂'[j]}/σ{'₁₂'[j]}") for j in range(r)])]
    grenzen = [max(1.5, float(s[0]) * 1.4), max(1.5, (1 / float(s[r - 1]) if r else 1.0) * 1.4)]
    for k, (ax, (M, kopf, formel, pfeile)) in enumerate(zip(axs, felder)):
        _style_2d(ax)
        _kopf(ax, kopf, formel)
        ax.set_xlim(-grenzen[k], grenzen[k])
        ax.set_ylim(-grenzen[k], grenzen[k])
        farbe = RED
        ax.plot(*kreis, color=GREY, lw=1.0, ls=(0, (3, 3)), zorder=2)   # Einheitskreis als Massstab
        bild = M @ kreis
        rang_M = int(np.linalg.matrix_rank(M)) if np.abs(M).max() > 0 else 0
        if rang_M == 2:
            ax.fill(*bild, color=farbe, alpha=0.08, lw=0, zorder=2)
        for gl in gitter:
            ax.plot(*(M @ gl), color=GREY, lw=0.6, alpha=0.8, zorder=2)
        ax.plot(*bild, color=farbe, lw=2.4 if rang_M == 2 else 3.4, zorder=3,
                solid_capstyle="round")                                 # Strecke: dicker
        P = M @ punkte
        ax.plot(*P, "o", color=farbe, ms=3.6, mec=D.PLOT_BG, mew=0.8, zorder=4)
        ax.plot(*P[:, 0], "D", color=INK, ms=6.5, mec=D.PLOT_BG, mew=1.0, zorder=7)
        ax.plot(*P[:, 3], "^", color=INK, ms=7.5, mec=D.PLOT_BG, mew=1.0, zorder=7)
        if k == 1 and r:                                                # A⁺A·Kreis: Projektion
            ax.plot(*(Aplus @ A @ kreis), color=INK, lw=1.2, ls=(0, (4, 3)), zorder=6)
        for j, (_, vec, name) in enumerate(pfeile):
            _achse(ax, vec, PFEILE[j], name, _LW[j])
        if k == 0:                                                      # Richtungen ohne Bild: v ↦ 0
            for j in range(r, 2):
                ax.annotate(f"v{'₁₂'[j]} ↦ 0", xy=tuple(V[:, j]), xytext=tuple(V[:, j] * 18),
                            textcoords="offset points", ha="center", va="center", fontsize=10.5,
                            fontweight="bold", color=INK, path_effects=_halo(),
                            arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, ls=":"), zorder=8)
    zeilen_s = "\n".join(f"σ{'₁₂'[j]} = {_zahl(s[j]) if j < r else '0'}" for j in range(2))
    axs[0].text(0, -0.13, f"Rang r = {r}\n{zeilen_s}", transform=axs[0].transAxes, ha="left", va="top",
                fontsize=10.5, fontweight="bold", color=INK, linespacing=1.4)
    kehr = "\n".join(f"1/σ{'₁₂'[j]} = {_zahl(1 / s[j])}" if j < r else f"σ{'₁₂'[j]} = 0  →  1/σ{'₁₂'[j]} := 0"
                     for j in range(2))
    axs[1].text(0, -0.13, f"Rang r = {r}\n{kehr}", transform=axs[1].transAxes, ha="left", va="top",
                fontsize=10.5, fontweight="bold", color=INK, linespacing=1.4)
    fig.canvas.draw()
    pa, pb = axs[0].get_position(), axs[1].get_position()
    y = (pa.y0 + pa.y1) / 2
    fig.add_artist(FancyArrowPatch((pa.x1 + 0.008, y), (pb.x0 - 0.05, y), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.3))
    fig.text((pa.x1 + pb.x0) / 2 - 0.02, y + 0.015, "Σ⁺", ha="center", va="bottom", fontsize=11,
             fontweight="bold", color=INK)
    fig.suptitle("Pseudoinverse A⁺ = VΣ⁺Uᵀ: σᵢ > 0 wird zu 1/σᵢ, σᵢ = 0 bleibt 0",
                 x=0.03, y=0.985, ha="left", fontsize=12, **TITLE)
    zahlen = lambda M: "(" + "; ".join(" ".join(_zahl(x if abs(x) > 1e-12 else 0.0) for x in z) for z in M) + ")"
    _schluessel(fig, f"A = {zahlen(A)}    A⁺ = {zahlen(Aplus)}  (stimmt mit np.linalg.pinv überein)\n"
                "grau gestrichelt: Einheitskreis, schwarz gestrichelt: A⁺A·Kreis", x=0.03)
    return _finish(fig)
