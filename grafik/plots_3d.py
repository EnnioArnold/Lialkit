#!/usr/bin/env python3
"""
Zeichnungen zu SW 1 bis 6, flach und räumlich (Matplotlib, auch Agg ohne Fenster).

    plot_gauss_ebenen        SW 2: drei Gleichungen = drei Ebenen; Schnittpunkt,
                             Schnittgerade oder leer (eindeutig, unendlich, keine Lösung)
    plot_gerade_ebene        SW 1, Folie 21 / Aufgabe 4: g: r = p + λu trifft E: r = p + λu + µv
    plot_linearkombination   SW 1, Folie 17: λ1·v1 + … + λn·vn als Streckenzug (R² oder R³)
    plot_kreuzprodukt        SW 5/6 (Lernziel Vektorprodukt): a × b senkrecht auf a und b,
                             Länge = Fläche des Parallelogramms
    plot_determinante        SW 4, Folie 20/22: |det A| als Fläche (2×2) oder Spatvolumen (3×3)
    plot_lr                  SW 3: Schritte E21, E31, … und P·A = L·R als Zahlenbild
    plot_inverse             SW 4: x → y = A·x und zurück y → x = A⁻¹·y
    plot_abbildung_3d        SW 5/6 im Raum: Einheitswürfel und sein Bild unter A ∈ R^{3×3}

Gestaltung wie plots.py (Tokens aus design.py): Gegebenes im Akzent, Ergebnis
in Tinte, Hilfslinien grau gestrichelt.
"""

from __future__ import annotations

import itertools
import math

from .. import design as D
from ..rechnen.core import Matrix, Vector, fmt
from .plots import (GREY, INK, ORIGINAL, RED, _apply_limits_mpl, _finish, _limits,
                    _style_2d, _style_3d, _swiss)
from .plots_abbildung import _grenzen, _pfeil

#: Farben der drei Ebenen (Grautöne: Orange bleibt für das Ergebnis S bzw. die Schnittgerade).
EBENEN_FARBEN = [D.INK, D.CHARCOAL, D.ASH]
#: Eingangsvektoren (Linearkombination, Spalten): Tinte und Grautöne, das Ergebnis in Orange.
VEKTOR_FARBEN = [D.INK, D.CHARCOAL, D.ASH, D.BODY]
_KANTEN = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7),
           (4, 5), (4, 6), (5, 7), (6, 7)]
_FLAECHEN = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]


def _mat(A) -> Matrix:
    return A if isinstance(A, Matrix) else Matrix(A)


def _np(M: Matrix):
    import numpy as np
    return np.array([[float(x) for x in r] for r in M.rows], dtype=float)


def _vecf(v) -> list[float]:
    return [float(x) for x in (v.values if isinstance(v, Vector) else v)]


def _lims(punkte, pad: float = 0.12):
    """Wie plots._limits, aber eine flache Richtung (alles 0) bekommt Platz bis 1."""
    return [(lo, hi) if hi > lo else (0.0, 1.0) for lo, hi in _limits(punkte, pad)]


def _figur_3d(plt, spalten: int = 1, groesse: float = 5.5):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fig = plt.figure(figsize=(groesse * spalten + 1, groesse))
    return fig, [fig.add_subplot(1, spalten, i + 1, projection="3d") for i in range(spalten)]


def _pfeil_3d(ax, ziel, farbe, name: str = "", start=(0, 0, 0), breite: float = 2.2):
    dx, dy, dz = (z - s for z, s in zip(ziel, start))
    ax.quiver(*start, dx, dy, dz, color=farbe, arrow_length_ratio=0.1, linewidth=breite)
    if name:
        ax.text(*ziel, f"  {name}", color=farbe, fontsize=11, fontweight="bold")


def _koerper(ax, M, farbe, alpha: float = 0.12, kante=None, lw: float = 1.0, ls="-"):
    """Spat aus den Spalten von M (3×3, numpy); Ecken M·{0,1}³. Gibt die Ecken zurück."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ecken = [M @ [a, b, c] for a, b, c in itertools.product((0, 1), repeat=3)]
    ax.add_collection3d(Poly3DCollection([[ecken[i] for i in f] for f in _FLAECHEN],
                                         facecolor=farbe, alpha=alpha, edgecolor="none"))
    for i, j in _KANTEN:
        ax.plot(*zip(ecken[i], ecken[j]), color=kante or farbe, lw=lw, ls=ls)
    return [list(map(float, e)) for e in ecken]


def _gleichung(zeile, rhs) -> str:
    """6x − y − z = 4 wie auf SW 2, Folie 14."""
    teile = []
    for k, name in zip(zeile, "xyz"):
        if k == 0:
            continue
        betrag = "" if abs(k) == 1 else fmt(abs(k))
        teile.append(("−" if k < 0 else "+") + f" {betrag}{name}")
    text = " ".join(teile).lstrip("+ ") or "0"
    if text.startswith("− "):
        text = "−" + text[2:]
    return f"{text} = {fmt(rhs)}"


def _ebene_im_wuerfel(n, d, lo: float, hi: float):
    """Schnittvieleck der Ebene n·x = d mit dem Würfel [lo, hi]³ (Ecken im Umlauf)."""
    import numpy as np
    n = np.asarray(n, dtype=float)
    wuerfel = [np.array(e, dtype=float) for e in itertools.product((lo, hi), repeat=3)]
    pts = []
    for i, j in _KANTEN:
        a, b = wuerfel[i], wuerfel[j]
        fa, fb = n @ a - d, n @ b - d
        if abs(fa) < 1e-12:
            pts.append(a)
        if fa * fb < 0:
            pts.append(a + (b - a) * fa / (fa - fb))
    if len(pts) < 3:
        return []
    mitte = sum(pts) / len(pts)
    e1 = pts[0] - mitte if np.linalg.norm(pts[0] - mitte) > 1e-9 else pts[1] - mitte
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n / np.linalg.norm(n), e1)
    pts.sort(key=lambda p: math.atan2((p - mitte) @ e2, (p - mitte) @ e1))
    return pts


# ==========================================================================
# SW 2: Gauss als Schnitt von Ebenen
# ==========================================================================

def _loesungsmenge_3d(Ab: Matrix):
    """('unique', Punkt) | ('infinite', (Punkt, Richtungen)) | ('none', None)."""
    info = Ab.analyze()
    if info["type"] != "infinite":
        return info["type"], (_vecf(info["vector"]) if info["type"] == "unique" else None)
    free = info["free"]

    def punkt(werte):
        x = [0.0] * Ab.n
        for f, w in zip(free, werte):
            x[f] = w
        for c, (const, coeffs) in info["terms"].items():
            x[c] = float(const) + sum(float(k) * x[f] for f, k in coeffs.items())
        return x
    p0 = punkt([0.0] * len(free))
    richtungen = []
    for i in range(len(free)):
        e = [0.0] * len(free)
        e[i] = 1.0
        richtungen.append([a - b for a, b in zip(punkt(e), p0)])
    return "infinite", (p0, richtungen)


@_swiss
def plot_gauss_ebenen(A, b=None, titel: str = "", spanne: float | None = None,
                      groesse: float = 6.0):
    """
    SW 2: Jede Zeile von (A | b) mit drei Unbekannten ist eine Ebene im Raum.

    Eindeutige Lösung: die drei Ebenen schneiden sich in einem Punkt (Orange).
    Unendlich viele: sie haben eine Schnittgerade gemeinsam (oder fallen zusammen).
    Keine Lösung: kein gemeinsamer Punkt, die Zeichnung zeigt nur die Ebenen.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    Ab = _mat(A)
    if b is not None:
        Ab = Matrix.system(Ab.coefficients() if Ab.augmented else Ab, b)
    if not Ab.augmented or Ab.n != 3:
        raise ValueError("Dafür braucht es (A | b) mit genau drei Unbekannten x, y, z")
    art, loesung = _loesungsmenge_3d(Ab)
    mitte = loesung if art == "unique" else (loesung[0] if art == "infinite" else [0.0] * 3)
    s = spanne or max(4.0, math.ceil(max(abs(c) for c in mitte)) + 3.0)
    lo, hi = -s, s

    fig, (ax,) = _figur_3d(plt, 1, groesse)
    for i, zeile in enumerate(Ab.rows):
        n, d = [float(k) for k in zeile[:3]], float(zeile[3])
        farbe = EBENEN_FARBEN[i % len(EBENEN_FARBEN)]
        vieleck = _ebene_im_wuerfel(n, d, lo, hi) if any(n) else []
        if vieleck:
            ax.add_collection3d(Poly3DCollection([vieleck], facecolor=farbe, alpha=0.14,
                                                 edgecolor=farbe, linewidth=1.0))
        ax.plot([], [], color=farbe, lw=6, alpha=0.4,
                label=f"E{i + 1}: {_gleichung(zeile[:3], zeile[3])}")

    if art == "unique":
        ax.scatter(*loesung, color=RED, s=60, marker="o", depthshade=False, zorder=10)
        ax.text(*loesung, "  S(" + ", ".join(fmt(v) for v in Ab.analyze()["vector"].values) + ")",
                color=RED, fontsize=11, fontweight="bold")
        urteil = "genau eine Lösung: Schnittpunkt S"
    elif art == "infinite":
        p0, richtungen = loesung
        if len(richtungen) == 1:
            import numpy as np
            p, u = np.array(p0), np.array(richtungen[0])
            ts = np.linspace(-6 * s, 6 * s, 600) / max(np.linalg.norm(u), 1e-9)
            pts = [p + t * u for t in ts]
            pts = [q for q in pts if all(lo <= c <= hi for c in q)]
            if pts:
                ax.plot(*zip(*pts), color=RED, lw=3, label="Schnittgerade")
            urteil = "unendlich viele Lösungen: Schnittgerade"
        else:
            urteil = "unendlich viele Lösungen: die Ebenen fallen zusammen"
    else:
        urteil = "keine Lösung: kein gemeinsamer Punkt"

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_zlim(lo, hi)
    ax.set_box_aspect((1, 1, 1))
    _style_3d(ax, titel or urteil)
    ax.legend(loc="upper left", fontsize=9, bbox_to_anchor=(0.0, 0.98))
    fig.tight_layout()
    return _finish(fig)


# ==========================================================================
# SW 1: Gerade, Ebene, Linearkombination
# ==========================================================================

@_swiss
def plot_gerade_ebene(g, E, titel: str = "", spanne=(-2.5, 2.5), groesse: float = 6.0):
    """
    SW 1, Folie 21 / Aufgabe 4: die Gerade g: r = p + λu (Tinte) und die Ebene
    E: r = p + λu + µv (Fläche mit Spannvektoren in Charcoal), dazu der Schnittpunkt S (Orange).

    g ist eine Line oder (p, u); E eine Plane oder (p, u, v).
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from ..rechnen.vectors import Line, Plane

    g = g if isinstance(g, Line) else Line(*g)
    E = E if isinstance(E, Plane) else Plane(E[0], u=E[1], v=E[2])
    if len(g.p) != 3 or E.u is None:
        raise ValueError("Gerade und Ebene im Raum; die Ebene mit zwei Spannvektoren")
    res = E.intersect_line(g)
    S = dict(res.highlights).get("S")

    lo, hi = spanne
    ecken = [_vecf(E.at(a, b)) for a, b in ((lo, lo), (hi, lo), (hi, hi), (lo, hi))]
    nu = E.n.dot(g.d)
    lam = float((E.c - E.n.dot(g.p)) / nu) if nu != 0 else 0.0
    ts = [lam - 1.0, lam + 1.0]
    linie = [_vecf(g.at(t)) for t in ts]

    fig, (ax,) = _figur_3d(plt, 1, groesse)
    ax.add_collection3d(Poly3DCollection([ecken], facecolor=D.STONE, alpha=0.35,
                                         edgecolor=GREY, linewidth=1.0))
    p = _vecf(E.p)
    _pfeil_3d(ax, [a + b for a, b in zip(p, _vecf(E.u))], ORIGINAL, "u", start=p)
    _pfeil_3d(ax, [a + b for a, b in zip(p, _vecf(E.v))], ORIGINAL, "v", start=p)
    ax.plot(*zip(*linie), color=INK, lw=2.4, label="g: r = p + λu")
    gp = _vecf(g.p)
    _pfeil_3d(ax, [a + b for a, b in zip(gp, _vecf(g.d))], INK, "u", start=gp)
    ax.plot([], [], color=D.STONE, lw=6, label="E: r = p + λu + µv")
    punkte = ecken + linie
    if S is not None:
        s = _vecf(S)
        ax.scatter(*s, color=RED, s=60, depthshade=False)
        ax.text(*s, "  S(" + ", ".join(fmt(v) for v in S.values) + ")", color=RED,
                fontsize=11, fontweight="bold")
        punkte.append(s)
    _apply_limits_mpl(ax, _lims(punkte, pad=0.08))
    _style_3d(ax, titel or res.summary)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_linearkombination(vektoren, koeffizienten, namen=None, titel: str = "",
                           groesse: float = 5.5):
    """
    SW 1, Folie 17: λ1·v1 + λ2·v2 + … + λn·vn als Streckenzug (jedes λi·vi in
    der Farbe von vi), die Summe in Orange. Zwei Einträge je Vektor: flach, drei: räumlich.

    Beispiel Notiz SW 6: plot_linearkombination([(1,0,0), (0,1,0)], [3, 2], ["e1", "e2"]).
    """
    import matplotlib.pyplot as plt

    vs = [_vecf(v) for v in vektoren]
    ks = [float(k) for k in koeffizienten]
    if len(vs) != len(ks) or not vs:
        raise ValueError("Zu jedem Vektor gehört genau ein Koeffizient")
    dim = len(vs[0])
    if dim not in (2, 3) or any(len(v) != dim for v in vs):
        raise ValueError("Alle Vektoren in R² oder alle in R³")
    namen = list(namen) if namen else [f"v{i + 1}" for i in range(len(vs))]
    teile = [f"{fmt(k) if k != 1 else ''}{n}" for k, n in zip(koeffizienten, namen)]
    formel = " + ".join(teile).replace("+ -", "− ").replace("+ −", "− ")

    start, punkte = [0.0] * dim, [[0.0] * dim]
    if dim == 2:
        fig, ax = plt.subplots(figsize=(groesse, groesse))
        for i, (v, k, n) in enumerate(zip(vs, ks, namen)):
            farbe = VEKTOR_FARBEN[i % len(VEKTOR_FARBEN)]
            _pfeil(ax, tuple(v), farbe, n)
            ziel = [s + k * c for s, c in zip(start, v)]
            ax.annotate("", xy=tuple(ziel), xytext=tuple(start),
                        arrowprops=dict(arrowstyle="-|>", color=farbe, lw=1.6, ls="--",
                                        shrinkA=0, shrinkB=0, mutation_scale=11))
            punkte += [v, ziel]
            start = ziel
        _pfeil(ax, tuple(start), RED, "")
        ax.annotate(formel, xy=tuple(start), xytext=(-6, -12), textcoords="offset points",
                    ha="right", va="top", color=RED, fontsize=11, fontweight="bold")
        _style_2d(ax, titel or f"Linearkombination {formel}")
        _grenzen(ax, [p[0] for p in punkte], [p[1] for p in punkte])
    else:
        fig, (ax,) = _figur_3d(plt, 1, groesse)
        for i, (v, k, n) in enumerate(zip(vs, ks, namen)):
            farbe = VEKTOR_FARBEN[i % len(VEKTOR_FARBEN)]
            _pfeil_3d(ax, v, farbe, n, breite=1.6)
            ziel = [s + k * c for s, c in zip(start, v)]
            ax.plot(*zip(start, ziel), color=farbe, lw=1.6, ls="--")
            punkte += [v, ziel]
            start = ziel
        _pfeil_3d(ax, start, RED, formel, breite=2.6)
        _apply_limits_mpl(ax, _lims(punkte))
        _style_3d(ax, titel or f"Linearkombination {formel}")
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_kreuzprodukt(a, b, titel: str = "", groesse: float = 6.0):
    """
    Vektorprodukt (Lernziel SW 5/6): a × b steht senkrecht auf a und b; seine
    Länge ist die Fläche des Parallelogramms aus a und b (grau gefüllt).
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    a, b = Vector(a), Vector(b)
    if len(a) != 3 or len(b) != 3:
        raise ValueError("Das Vektorprodukt gibt es nur in R³")
    c = a.cross(b)
    fa, fb, fc = _vecf(a), _vecf(b), _vecf(c)
    ecken = [[0.0] * 3, fa, [x + y for x, y in zip(fa, fb)], fb]
    fig, (ax,) = _figur_3d(plt, 1, groesse)
    ax.add_collection3d(Poly3DCollection([ecken], facecolor=D.STONE, alpha=0.4,
                                         edgecolor=GREY, linewidth=1.0))
    _pfeil_3d(ax, fa, INK, "a")
    _pfeil_3d(ax, fb, ORIGINAL, "b")
    flaeche = math.sqrt(float(c.norm_squared()))
    # Lang wie die Fläche gross ist, wäre a × b oft riesig: auf die Länge von a, b kürzen.
    laenge = max(math.dist(fa, [0] * 3), math.dist(fb, [0] * 3))
    kurz = flaeche > 1.5 * laenge
    zeige = [x * laenge / flaeche for x in fc] if kurz else fc
    _pfeil_3d(ax, zeige, RED, breite=2.8)
    ax.text(*[1.08 * x for x in zeige], "a × b (verkürzt)" if kurz else "a × b", color=RED,
            fontsize=11, fontweight="bold", ha="center", va="bottom")
    _apply_limits_mpl(ax, _lims(ecken + [zeige]))
    _style_3d(ax, titel or f"a × b = ({', '.join(fmt(x) for x in c.values)}),  "
                           f"\n|a × b| = {flaeche:.4f} = Fläche des Parallelogramms")
    fig.tight_layout()
    return _finish(fig)


# ==========================================================================
# SW 4: Determinante als Fläche und Volumen
# ==========================================================================

@_swiss
def plot_determinante(A, titel: str = "", groesse: float = 5.5):
    """
    SW 4, Folie 20 und 22: |det A| ist die Fläche des Parallelogramms aus den
    Spalten a, b (2×2) bzw. das Volumen des Spats aus den Spalten a, b, c (3×3).
    Das Vorzeichen sagt, ob die Orientierung erhalten bleibt.
    """
    import matplotlib.pyplot as plt
    from ..rechnen.determinant import det

    A = _mat(A)
    if not A.is_square() or A.m not in (2, 3):
        raise ValueError("Gezeichnet wird det nur für 2×2 und 3×3")
    wert = det(A).value
    spalten = [_vecf(A.column(j)) for j in range(A.n)]
    orient = ("Orientierung bleibt" if wert > 0 else
              "Orientierung kippt" if wert < 0 else "flach: singulär")
    if A.m == 2:
        (a1, a2), (b1, b2) = spalten
        fig, ax = plt.subplots(figsize=(groesse, groesse))
        xs, ys = [0, a1, a1 + b1, b1, 0], [0, a2, a2 + b2, b2, 0]
        ax.fill([0, 1, 1, 0], [0, 0, 1, 1], color=D.STONE, alpha=0.4, ec=ORIGINAL, lw=1.0, zorder=2)
        ax.fill(xs, ys, color=RED, alpha=0.14, lw=0, zorder=2)
        ax.plot(xs, ys, color=RED, lw=1.4, zorder=2)
        _pfeil(ax, (a1, a2), INK, "a")
        _pfeil(ax, (b1, b2), ORIGINAL, "b")
        _grenzen(ax, xs, ys)
        a, b, c, d = (fmt(x) for x in (A[0, 0], A[0, 1], A[1, 0], A[1, 1]))
        _style_2d(ax, titel or f"det(A) = ad − bc = {a}·{d} − {b}·{c} = {fmt(wert)}\n"
                               f"Fläche {fmt(abs(wert))}, {orient}")
    else:
        import numpy as np
        fig, (ax,) = _figur_3d(plt, 1, groesse)
        ecken = _koerper(ax, np.array(spalten).T, RED, alpha=0.1, kante=RED, lw=1.2)
        _koerper(ax, np.eye(3), "none", alpha=0.0, kante=GREY, lw=0.8, ls="--")
        for v, n, f in zip(spalten, "abc", VEKTOR_FARBEN):
            _pfeil_3d(ax, v, f, n, breite=2.4)
        _apply_limits_mpl(ax, _lims(ecken))
        _style_3d(ax, titel or f"det(A) = {fmt(wert)}\nSpatvolumen {fmt(abs(wert))}, {orient}")
    fig.tight_layout()
    return _finish(fig)


# ==========================================================================
# SW 3: LR-Zerlegung als Bild
# ==========================================================================

def _zahlenbild(ax, M: Matrix, name: str, maske=None):
    """Matrix als Kacheln: Betrag als Akzent-Tönung, Zahl exakt (Bruch) darüber."""
    from matplotlib.colors import LinearSegmentedColormap
    import numpy as np
    werte = np.abs(_np(M))
    if maske is not None:
        werte = np.where(maske, werte, 0.0)
    karte = LinearSegmentedColormap.from_list("lialkit", [D.SURFACE_CARD, D.STONE, RED])
    ax.imshow(werte, cmap=karte, vmin=0, vmax=max(werte.max(), 1e-9), aspect="equal")
    for i in range(M.m):
        for j in range(M.n):
            ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=10,
                    color=INK if M[i, j] != 0 else D.STONE)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(D.HAIRLINE_STRONG)
    ax.set_title(name, fontsize=11, loc="center")


@_swiss
def plot_lr(A, titel: str = "", groesse: float = 2.4):
    """
    SW 3, Folien 18–21: oben die Schritte E21·A, E31·E21·A, … bis zur
    Zeilenstufenform R; unten P·A = L·R. In L leuchten die Faktoren unter der
    Diagonale, in R die Einträge ab der Diagonale.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from ..rechnen.factor import lu

    res = lu(_mat(A))
    n = res.A.m
    schritte = [(s.title, M) for s in res.steps for name, M in s.items
                if name in ("A", "R") and s.title != "Ergebnis"]
    oben = max(len(schritte), 1)
    spalten = max(oben, 4)
    fig, axs = plt.subplots(2, spalten, figsize=(groesse * spalten, groesse * 2.25))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (name, M) in zip(axs[0], schritte):
        ax.axis("on")
        kurz = name.split("(")[-1].rstrip(")") if "(" in name else name
        _zahlenbild(ax, M, kurz)
    unten = [("P·A" if res.swapped else "A", res.P @ res.A, None),
             ("L", res.L, np.tril(np.ones((n, n)), -1).astype(bool)),
             ("R", res.R, np.triu(np.ones((n, n))).astype(bool))]
    for ax, (name, M, maske) in zip(axs[1], unten):
        ax.axis("on")
        _zahlenbild(ax, M, name, maske)
    for ax, zeichen in zip(axs[1][:2], ("=", "·")):
        ax.text(1.12, 0.5, zeichen, transform=ax.transAxes, fontsize=18, ha="center",
                va="center", color=INK)
    fig.suptitle(titel or res.summary, x=0.02, ha="left", fontsize=12)
    fig.tight_layout()
    return _finish(fig)


# ==========================================================================
# SW 4: Inverse als Hin- und Rückabbildung; SW 5/6 im Raum
# ==========================================================================

@_swiss
def plot_inverse(A, x=None, titel: str = "", groesse: float = 5.0):
    """
    SW 4: links x → y = A·x (Einheitsquadrat bzw. -würfel in Charcoal, Bild in
    Orange), rechts y → x = A⁻¹·y zurück. Bei singulärem A gibt es keine
    Rückabbildung: dann nur die linke Seite, die Fläche fällt zusammen.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from ..rechnen.inverse import inverse

    A = _mat(A)
    if not A.is_square() or A.m not in (2, 3):
        raise ValueError("Gezeichnet wird die Inverse nur für 2×2 und 3×3")
    n = A.m
    inv = inverse(A)
    x = Vector(x) if x is not None else Vector([1] * n)
    y = A @ x
    M = _np(A)
    if n == 2:
        fig, axs = plt.subplots(1, 1 if inv.singular else 2,
                                figsize=(groesse * (1 if inv.singular else 2), groesse))
        axs = [axs] if inv.singular else list(axs)
        Q = M @ np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], dtype=float)
        quadrat = ([0, 1, 1, 0, 0], [0, 0, 1, 1, 0])
        for k, ax in enumerate(axs):
            hin = k == 0
            von, nach = (quadrat, Q) if hin else (Q, quadrat)
            ax.fill(*von, color=D.STONE, alpha=0.35, lw=0)
            ax.plot(*von, color=ORIGINAL, lw=1.6, label="vorher")
            ax.plot(*nach, color=RED, lw=2.2, label="nachher")
            a, b = (_vecf(x), _vecf(y)) if hin else (_vecf(y), _vecf(x))
            _pfeil(ax, tuple(a), ORIGINAL, "x" if hin else "y")
            _pfeil(ax, tuple(b), RED, "y = A·x" if hin else "x = A⁻¹·y")
            ax.annotate("", xy=tuple(b), xytext=tuple(a),
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0, ls="--",
                                        connectionstyle="arc3,rad=0.25"))
            xs = list(Q[0]) + [0, 1, a[0], b[0]]
            ys = list(Q[1]) + [0, 1, a[1], b[1]]
            _style_2d(ax, "x → y = A·x" if hin else "y → x = A⁻¹·y")
            _grenzen(ax, xs, ys)
            ax.legend(loc="best", fontsize=9)
    else:
        fig, axs = _figur_3d(plt, 1 if inv.singular else 2, groesse)
        for k, ax in enumerate(axs):
            hin = k == 0
            von, nach = (np.eye(3), M) if hin else (M, np.eye(3))
            e1 = _koerper(ax, von, D.STONE, alpha=0.25, kante=ORIGINAL, lw=1.0)
            e2 = _koerper(ax, nach, "none", alpha=0.0, kante=RED, lw=1.6)
            a, b = (_vecf(x), _vecf(y)) if hin else (_vecf(y), _vecf(x))
            _pfeil_3d(ax, a, ORIGINAL, "x" if hin else "y")
            _pfeil_3d(ax, b, RED, "y = A·x" if hin else "x = A⁻¹·y")
            _apply_limits_mpl(ax, _lims(e1 + e2 + [a, b]))
            _style_3d(ax, "x → y = A·x" if hin else "y → x = A⁻¹·y")
    zusatz = ("A ist singulär (det A = 0): keine Rückabbildung." if inv.singular
              else "A⁻¹·A = E: die Rückabbildung bringt alles an seinen Platz.")
    fig.suptitle(titel or zusatz, x=0.02, ha="left", fontsize=12)
    fig.tight_layout()
    return _finish(fig)


@_swiss
def plot_abbildung_3d(A, P=None, titel: str = "", groesse: float = 6.0):
    """
    Lineare Abbildung im Raum, Q = A·P (Notiz SW 6). Ohne P: der Einheitswürfel
    (Charcoal) und sein Bild, der Spat aus den Spalten von A (Orange); die Basis-
    vektoren e1, e2, e3 gehen in die Spalten über. Mit P (3×n, Punkte spaltenweise):
    der Streckenzug durch die Punkte und sein Bild.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    A = _mat(A)
    if A.shape != (3, 3):
        raise ValueError("Dafür braucht es eine 3×3-Matrix")
    M = _np(A)
    fig, (ax,) = _figur_3d(plt, 1, groesse)
    if P is None:
        e = _koerper(ax, np.eye(3), D.STONE, alpha=0.25, kante=ORIGINAL, lw=1.0)
        b = _koerper(ax, M, RED, alpha=0.08, kante=RED, lw=1.4)
        for j in range(3):
            _pfeil_3d(ax, list(M[:, j]), INK, f"A·e{j + 1}", breite=2.0)
        punkte = e + b
    else:
        P = _mat(P)
        if P.m != 3:
            raise ValueError("P braucht drei Zeilen (Punkte spaltenweise)")
        Pn = _np(P)
        Qn = M @ Pn
        ax.plot(*Pn, color=ORIGINAL, lw=1.6, label="Original P")
        ax.plot(*Qn, color=RED, lw=2.2, label="Bild Q = A·P")
        ax.legend(loc="upper left", fontsize=9)
        punkte = [list(c) for c in Pn.T] + [list(c) for c in Qn.T]
    _apply_limits_mpl(ax, _lims(punkte))
    _style_3d(ax, titel or "Q = A·P: Einheitswürfel und sein Bild")
    fig.tight_layout()
    return _finish(fig)
