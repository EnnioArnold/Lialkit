#!/usr/bin/env python3
"""
Zeichnungen zu SW 12 (Singulärwertzerlegung I).

plot_svd_abbildung   Folie 11: Einheitskreis → Vᵀ → Σ → U → Ellipse (vier Felder)
plot_svd_kugel       Einheitskugel → Ellipsoid mit Halbachsen σᵢuᵢ (3×3)
plot_bildkompression Folie 6: Rang-k-Approximation, k = 5, 10, 15, 20, 25 und Original
plot_singulaerwerte  Spektrum σ₁ ≥ σ₂ ≥ … (wie schnell die Werte abfallen)

Gestaltung wie plots.py: Original/Eingabe in Charcoal, Bild/Ergebnis in Orange,
Pfeile in Tinte (dick = 1. Achse, dünn = 2. Achse). Orange ist nur Linie und
Fläche; Text bleibt Tinte (Kontrast ≥ 4.5:1). Jede Information hat einen
zweiten Träger neben der Farbe (Marker-Form, Linienstil, Beschriftung).
Beschriftungen tragen einen Halo in Seitenfarbe und liegen nie auf dem Pfeil.
"""

from __future__ import annotations

from ..rechnen.svd import rang_k_approximation, singulaerwertzerlegung, testbild
from .. import design as D
from .plots import GREY, INK, RED, TITLE, _finish, _style_2d, _style_3d, _swiss

PFEILE = (INK, D.CHARCOAL, D.BODY)   # Richtungen in Grautönen, Orange bleibt dem Bild
_LW = (2.4, 1.7, 1.7)                # 1. Achse dick, übrige dünner: Rang nicht nur über Grauton


def _np(M):
    import numpy as np
    return np.array([[float(x) for x in r] for r in M.rows])


def _halo(w: float = 3.0):
    """Seitenfarbener Rand: Text und Pfeile bleiben auf Gitter und Flächen lesbar."""
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=w, foreground=D.PLOT_BG)]


def _achse(ax, vec, farbe, name: str, lw: float = 2.0, abstand: float = 14):
    """Pfeil 0 → vec mit Halo; der Name steht hinter der Spitze (in Pfeilrichtung), nie auf dem Pfeil."""
    import numpy as np
    vec = np.asarray(vec, dtype=float)
    laenge = float(np.linalg.norm(vec))
    if laenge < 1e-9:
        return
    ax.annotate("", xy=tuple(vec), xytext=(0, 0), zorder=5, arrowprops=dict(
        arrowstyle="-|>,head_length=0.55,head_width=0.22", color=farbe, lw=lw,
        shrinkA=0, shrinkB=0, mutation_scale=11, path_effects=_halo(lw + 2.4)))
    d = vec / laenge * abstand
    ax.annotate(name, xy=tuple(vec), xytext=tuple(d),
                textcoords="offset points", ha="center", va="center", zorder=6,
                color=farbe, fontsize=10.5, fontweight="bold", linespacing=1.15,
                path_effects=_halo(3.2))


def _zahl(x: float) -> str:
    return f"{x:.3g}"


@_swiss
def plot_svd_abbildung(A, titel: str = "", groesse: float = 3.6):
    """
    Folie 11 für eine 2×2-Matrix in vier Schritten mit gleichen Achsen:
    x auf dem Einheitskreis mit v₁, v₂ → nach Vᵀ (vᵢ → eᵢ) → nach Σ
    (σ₁e₁, σ₂e₂) → nach U (Halbachsen σ₁u₁ = Av₁, σ₂u₂ = Av₂).
    Das Gitter im Kreis wird mitverformt, Marker (◆ bei (1, 0), ▲ bei (0, 1))
    zeigen Drehung/Spiegelung, die Achsenlängen sind mit σᵢ beschriftet.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.ticker import MaxNLocator

    r = singulaerwertzerlegung(A)
    if (r.m, r.n) != (2, 2):
        raise ValueError("Gezeichnet wird eine 2×2-Matrix (Abbildung der Ebene)")
    U, S, V = _np(r.U), _np(r.S), _np(r.V)
    sig = np.diag(S)
    t = np.linspace(0, 2 * np.pi, 240)
    kreis = np.vstack([np.cos(t), np.sin(t)])
    w = np.arange(12) * 2 * np.pi / 12                       # Punkte auf dem Kreis
    punkte = np.vstack([np.cos(w), np.sin(w)])
    gitter = []                                              # Gitter im Kreis: x = c und y = c
    for c in (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75):
        h = np.sqrt(1 - c * c)
        u = np.linspace(-h, h, 40)
        gitter += [np.vstack([np.full_like(u, c), u]), np.vstack([u, np.full_like(u, c)])]
    stufen = [("1  Einheitskreis", r"$x$ mit $\|x\|=1$", np.eye(2), ("v₁", "v₂")),
              ("2  Drehung/Spiegelung", r"$V^T x$  ($v_i \mapsto e_i$)", V.T, ("e₁", "e₂")),
              ("3  Streckung", r"$\Sigma V^T x$", S @ V.T, ("σ₁e₁", "σ₂e₂")),
              ("4  Drehung/Spiegelung", r"$U\Sigma V^T x = Ax$", U @ S @ V.T, ("σ₁u₁", "σ₂u₂"))]
    # Felder 1–2 (Drehungen) und 3–4 (nach der Streckung) haben je gleiche Achsen, sonst wäre der Kreis winzig
    weite = [1.5, 1.5, max(1.5, float(sig.max()) * 1.4), max(1.5, float(sig.max()) * 1.4)]
    fig = plt.figure(figsize=(groesse * 2 + 0.2, groesse * 2.1))      # 7.4 × 7.56 Zoll: passt in die App-Karte
    gs = fig.add_gridspec(2, 2, left=0.075, right=0.985, bottom=0.115, top=0.865, wspace=0.3, hspace=0.66)
    axs = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
    for k, (ax, (kopf, formel, M, namen)) in enumerate(zip(axs, stufen)):
        _style_2d(ax)
        ax.set_title(kopf, loc="left", pad=26, **TITLE)
        ax.text(0, 1.03, formel, transform=ax.transAxes, va="bottom", fontsize=10.5, color=D.BODY)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5]))
        farbe = D.PLOT_ORIGINAL if k == 0 else RED
        if k >= 2:                                           # Einheitskreis als Massstab, gestrichelt
            ax.plot(*kreis, color=GREY, lw=1.0, ls=(0, (3, 3)), zorder=2)
        bild = M @ kreis
        ax.fill(*bild, color=farbe, alpha=0.08, lw=0, zorder=2)
        for g in gitter:
            ax.plot(*(M @ g), color=GREY, lw=0.6, alpha=0.8, zorder=2)
        ax.plot(*bild, color=farbe, lw=2.2, zorder=3)
        P = M @ punkte
        ax.plot(*P, "o", color=farbe, ms=3.6, mec=D.PLOT_BG, mew=0.8, zorder=4)
        ax.plot(*P[:, 0], "D", color=INK, ms=6.5, mec=D.PLOT_BG, mew=1.0, zorder=7)
        ax.plot(*P[:, 3], "^", color=INK, ms=7.5, mec=D.PLOT_BG, mew=1.0, zorder=7)
        for j in range(2):
            _achse(ax, (M @ V)[:, j], PFEILE[j], namen[j], _LW[j])
        if k >= 2:
            ax.text(0.04, 0.04, f"σ₁ = {_zahl(sig[0])}\nσ₂ = {_zahl(sig[1])}", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=10.5, fontweight="bold", color=INK, zorder=8,
                    path_effects=_halo())
        ax.set_xlim(-weite[k], weite[k])
        ax.set_ylim(-weite[k], weite[k])
    fig.canvas.draw()                                        # Seitenverhältnis festlegen, dann Pfeile dazwischen
    pos = [ax.get_position() for ax in axs]
    pfeil = dict(transform=fig.transFigure, arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.3)
    for i, name in ((0, "Vᵀ"), (2, "U")):                      # waagrecht in der Zeile: 1 → 2 und 3 → 4
        a, b = pos[i], pos[i + 1]
        y = (a.y0 + a.y1) / 2
        fig.add_artist(FancyArrowPatch((a.x1 + 0.008, y), (b.x0 - 0.045, y), **pfeil))
        fig.text((a.x1 + b.x0) / 2 - 0.018, y + 0.012, name, ha="center", va="bottom", fontsize=11,
                 fontweight="bold", color=INK)
    xm = (pos[0].x1 + pos[1].x0) / 2                          # Zickzack: von Feld 2 nach unten zu Feld 3
    fig.add_artist(FancyArrowPatch((pos[1].x0 - 0.03, pos[1].y0 - 0.052), (pos[2].x1 + 0.03, pos[2].y1 + 0.093),
                                   connectionstyle="arc3,rad=-0.25", **pfeil))
    fig.text(xm + 0.01, (pos[1].y0 + pos[2].y1) / 2 + 0.02, "Σ", ha="left", va="center", fontsize=11,
             fontweight="bold", color=INK)
    fig.suptitle(titel or "Jede lineare Abbildung: Drehung – Streckung – Drehung (Folie 11)",
                 x=0.03, y=0.985, ha="left", fontsize=12, **TITLE)
    fig.text(0.03, 0.012, "◆ Punkt (1, 0)    ▲ Punkt (0, 1)    gestrichelt: Einheitskreis als Massstab\n"
             "Pfeile: dick = 1. Achse, dünn = 2. Achse    Achsen: Felder 1–2 und 3–4 je gleich",
             fontsize=9, color=D.BODY, ha="left", va="bottom", linespacing=1.5)
    return _finish(fig)


@_swiss
def plot_svd_kugel(A, titel: str = "", groesse: float = 4.8):
    """
    Links die Einheitskugel mit v₁, v₂, v₃, rechts das Bild A·Kugel: ein
    Ellipsoid mit den Halbachsen σᵢuᵢ = Avᵢ. Flächen transparent, dünnes
    Gitter, die drei Hauptkreise (in den vᵢvⱼ-Ebenen) betonen die Verformung.
    Für 3×3-Matrizen.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import FancyArrowPatch

    r = singulaerwertzerlegung(A)
    if (r.m, r.n) != (3, 3):
        raise ValueError("Gezeichnet wird eine 3×3-Matrix (Kugel → Ellipsoid)")
    Af, V, U = _np(r.A), _np(r.V), _np(r.U)
    s = [float(x) for x in r.sigma]
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 48), np.linspace(0, np.pi, 25))
    kugel = np.stack([np.cos(a) * np.sin(b), np.sin(a) * np.sin(b), np.cos(b)])
    t = np.linspace(0, 2 * np.pi, 120)
    # Hauptkreise: cos t·vᵢ + sin t·vⱼ; das Bild unter A ist cos t·σᵢuᵢ + sin t·σⱼuⱼ
    kreise = [V[:, [i]] * np.cos(t) + V[:, [j]] * np.sin(t) for i, j in ((0, 1), (0, 2), (1, 2))]
    fig = plt.figure(figsize=(groesse * 1.5, groesse * 1.9))   # 7.2 × 8.9 Zoll: Kugel oben, Ellipsoid darunter
    achsen3 = []
    for k, (M, achsen, namen, farbe, kopf, lim) in enumerate((
            (np.eye(3), V, ["v₁", "v₂", "v₃"], D.PLOT_ORIGINAL, "Einheitskugel mit vᵢ", 1.2),
            (Af, U * s, ["σ₁u₁", "σ₂u₂", "σ₃u₃"], RED, "Ellipsoid A·Kugel: σᵢuᵢ = Avᵢ",
             max(1.0, max(s)) * 1.05))):
        ax = fig.add_subplot(2, 1, k + 1, projection="3d")
        achsen3.append(ax)
        ax.computed_zorder = False                           # Zeichenreihenfolge selbst bestimmen
        _style_3d(ax, kopf)
        ax.view_init(elev=22, azim=-58)
        flaeche = np.einsum("ij,jkl->ikl", M, kugel)
        ax.plot_surface(*flaeche, color=farbe, alpha=0.1, linewidth=0, antialiased=True, shade=False, zorder=1)
        ax.plot_wireframe(*flaeche, color=farbe, alpha=0.3, lw=0.35, rstride=3, cstride=3, zorder=2)
        for c in kreise:
            ax.plot(*(M @ c), color=farbe, lw=1.1, alpha=0.95, zorder=3)
        for j in range(3):
            v = achsen[:, j]
            laenge = float(np.linalg.norm(v))
            if laenge < 1e-9:
                continue
            ax.plot(*zip(-v, v), color=PFEILE[j], lw=0.8, ls=(0, (3, 3)), alpha=0.7, zorder=4)  # ganze Achse
            ax.quiver(0, 0, 0, *v, color=PFEILE[j], lw=_LW[j] + 0.3, arrow_length_ratio=0.1,
                      zorder=5)
            tip = v / laenge * (laenge + 0.16 * lim)          # kurze Achsen: Name nicht im Zentrum
            txt = ax.text(*tip, namen[j], color=PFEILE[j], fontsize=11, fontweight="bold",
                          ha="center", va="center", zorder=6)
            txt.set_path_effects(_halo(3.2))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect([1, 1, 1], zoom=1.0)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.1, top=0.91, hspace=0.26)
    fig.canvas.draw()
    p, q = achsen3[0].get_position(), achsen3[1].get_position()
    x = 0.07                                                  # Pfeil links, ausserhalb der Zeichnung
    fig.add_artist(FancyArrowPatch((x, p.y0 + 0.07), (x, q.y1 - 0.06), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=14, color=INK, lw=1.4))
    fig.text(x + 0.015, (p.y0 + q.y1) / 2, "A", ha="left", va="center", fontsize=12,
             fontweight="bold", color=INK)
    fig.suptitle(titel or "Kugel → Ellipsoid: " + " ≥ ".join(f"σ{'₁₂₃'[j]} = {_zahl(s[j])}" for j in range(3)),
                 x=0.03, y=0.985, ha="left", fontsize=12.5, **TITLE)
    fig.text(0.03, 0.012, "Pfeillänge = σᵢ (unten) bzw. 1 (oben)    gestrichelt: ganze Achse (±)\n"
             "Linie: Hauptkreis in der vᵢvⱼ-Ebene    Pfeile: dick = 1. Achse", fontsize=9, linespacing=1.5,
             color=D.BODY, ha="left", va="bottom")
    return _finish(fig)


@_swiss
def plot_bildkompression(bild=None, ks=(5, 10, 15, 20, 25), groesse: float = 2.6):
    """
    Folie 6: das Bild (Standard: testbild(), 49×83) mit k Singulärwerten
    rekonstruiert, Aₖ = σ₁u₁v₁ᵀ + … + σₖuₖvₖᵀ, und das Original zum Vergleich.
    Unter jedem Bild: Speicher (m + 1 + n)·k im Verhältnis zu m·n (Balken und
    Zahl) und der relative Fehler ‖A − Aₖ‖/‖A‖ (Frobenius).
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle

    A = testbild() if bild is None else np.asarray(bild, dtype=float)
    m, n = A.shape
    s = np.linalg.svd(A, compute_uv=False)
    rg = int(np.linalg.matrix_rank(A))
    total = float(np.sum(s ** 2))
    felder = []
    for k in ks:
        Ak = rang_k_approximation(A, k)
        k = max(0, min(int(k), len(s)))
        faktor = (m + 1 + n) * k / (m * n)
        fehler = float(np.sqrt(np.sum(s[k:] ** 2) / total)) if total > 0 else 0.0
        felder.append((Ak, f"k = {k}", f"von {rg}", faktor, f"Speicher {faktor:.0%}  ·  Fehler {fehler:.1%}"))
    felder.append((A, "Original", f"{m}×{n}", 1.0, f"{m * n} Werte  ·  Fehler 0 %"))
    spalten = 2                                               # 3 Zeilen × 2 Spalten, Breite 7.28 Zoll bei groesse = 2.6
    zeilen = -(-len(felder) // spalten)
    breite = groesse * 2.8
    bh = min(breite * 0.46 * m / n, breite * 0.7)             # Bildhöhe in Zoll (Spalte ≈ 0.46 Breite)
    hoehe = zeilen * (bh + 0.85) + 0.8
    fig, axs = plt.subplots(zeilen, spalten, figsize=(breite, hoehe), squeeze=False)
    fig.subplots_adjust(left=0.03, right=0.97, top=1 - 0.85 / hoehe, bottom=0.55 / hoehe,
                        hspace=0.8 / bh, wspace=0.08)
    for ax in np.ravel(axs):
        ax.axis("off")
    for ax, (B, kopf, zusatz, faktor, text) in zip(np.ravel(axs), felder):
        ax.axis("on")
        ax.imshow(B, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(D.STONE)
            sp.set_linewidth(0.8)
        ax.set_title(kopf, loc="left", pad=6, fontsize=12.5, **TITLE)
        ax.text(1, 1.03, zusatz, transform=ax.transAxes, ha="right", va="bottom", fontsize=10, color=D.BODY)
        ax.text(0, -0.5 / 72 / bh, text, transform=ax.transAxes, ha="left", va="top", fontsize=10, color=INK)
        y0, hb = -0.3 / bh, 0.07 / bh                           # Balken: 0.3 Zoll unter dem Bild, 0.07 Zoll dick
        ax.add_patch(Rectangle((0, y0 - hb), 1, hb, transform=ax.transAxes, clip_on=False,
                               fc=D.HAIRLINE_SOLID, ec="none"))
        ax.add_patch(Rectangle((0, y0 - hb), min(faktor, 1.0), hb, transform=ax.transAxes, clip_on=False,
                               fc=RED if faktor < 1 else D.PLOT_ORIGINAL, ec="none"))
    fig.suptitle(f"{m}×{n}-Graustufenbild: " + r"$A \approx \sum_{i=1}^{k} \sigma_i u_i v_i^T$ (Folie 6)",
                 x=0.03, y=1 - 0.12 / hoehe, ha="left", va="top", fontsize=12.5, **TITLE)
    return _finish(fig)


@_swiss
def plot_singulaerwerte(A=None, k: int | None = 10, groesse: float = 4.5):
    """
    Singulärwert-Spektrum σ₁ ≥ σ₂ ≥ … ≥ 0 (Standard: testbild()); die ersten k
    (Approximation) mit gefüllten, der Rest mit offenen Markern. Rechts der
    kumulative Anteil Σᵢ≤ₖ σᵢ² / Σ σᵢ² mit Linien bei 90 % und 95 % und dem
    kleinsten k, das sie erreicht (Ellbogen der Kurve).
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    A = testbild() if A is None else np.asarray(
        [[float(x) for x in r] for r in A.rows] if hasattr(A, "rows") else A, dtype=float)
    s = np.linalg.svd(A, compute_uv=False)
    i = np.arange(1, len(s) + 1)
    k = len(s) if k is None else max(1, min(k, len(s)))
    anteil = np.cumsum(s ** 2) / np.sum(s ** 2)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(groesse * 1.6, groesse * 1.75))   # 7.2 × 7.9 Zoll: untereinander
    fig.subplots_adjust(left=0.1, right=0.975, bottom=0.14, top=0.93, hspace=0.5)
    # links: Spektrum
    _style_2d(ax)
    ax.set_title("Singulärwerte σᵢ", loc="left", pad=14, **TITLE)
    ax.set_aspect("auto")
    ax.vlines(i, 0, s, color=[INK if j <= k else D.STONE for j in i], lw=1.5, zorder=2)
    ax.plot(i[:k], s[:k], "o", color=RED, ms=5, mec=D.PLOT_BG, mew=0.8, zorder=4)
    ax.plot(i[k:], s[k:], "o", mfc=D.PLOT_BG, mec=D.CHARCOAL, mew=1.0, ms=4, zorder=3)
    if k < len(s):
        ax.axvline(k + 0.5, color=GREY, ls="--", lw=1.1, zorder=1)
        ax.text(k + 1.2, s[0] * 0.55, f"verworfen\nσₖ₊₁ = {_zahl(s[k])}", color=D.BODY, fontsize=10, va="center")
    ax.annotate(f"σ₁ = {_zahl(s[0])}", xy=(1, s[0]), xytext=(9, -2), textcoords="offset points",
                color=INK, fontsize=10.5, fontweight="bold", va="center", path_effects=_halo())
    ax.set_xlim(0, len(s) + 1)
    ax.set_ylim(0, s[0] * 1.1)
    ax.set_xlabel("Index i")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    # rechts: kumulativer Anteil, Ellbogen
    _style_2d(bx)
    bx.set_title("Erfasster Anteil Σσᵢ² (Energie)", loc="left", pad=14, **TITLE)
    bx.set_aspect("auto")
    unten = max(0.0, min(anteil[0], 0.9) - 0.06)
    bx.fill_between(i, anteil, unten, color=RED, alpha=0.07, lw=0, zorder=1)
    bx.plot(i, anteil, color=INK, lw=1.9, zorder=3)
    for p, stil in ((0.90, (0, (1, 2.5))), (0.95, (0, (4, 3)))):
        bx.axhline(p, color=D.CHARCOAL, lw=1.1, ls=stil, zorder=2)
        kp = int(np.searchsorted(anteil, p - 1e-12) + 1)
        bx.plot([kp], [anteil[kp - 1]], "s", color=INK, ms=5.5, mec=D.PLOT_BG, mew=0.8, zorder=5)
        bx.text(len(s), p + 0.004, f"{p:.0%} ab k = {kp}", ha="right", va="bottom", fontsize=10,
                color=INK, path_effects=_halo())
    bx.plot([k], [anteil[k - 1]], "o", color=RED, ms=8, mec=INK, mew=1.2, zorder=6)
    bx.axvline(k, color=GREY, ls="--", lw=1.1, zorder=1)
    bx.annotate(f"k = {k}: {anteil[k - 1]:.1%}", xy=(k, anteil[k - 1]), xytext=(10, -22),
                textcoords="offset points", color=INK, fontsize=10.5, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), path_effects=_halo())
    bx.set_xlim(0, len(s) + 1)
    bx.set_ylim(unten, 1.006)
    bx.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    bx.set_xlabel("Anzahl behaltener Singulärwerte k")
    ax.set_ylabel("σᵢ")
    bx.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    fig.text(0.03, 0.012, "● gefüllt = behalten (i ≤ k)    ○ offen = verworfen\n"
             "■ erstes k über der Schwelle (gepunktet 90 %, gestrichelt 95 %)", fontsize=9, color=D.BODY,
             ha="left", va="bottom", linespacing=1.5)
    return _finish(fig)
