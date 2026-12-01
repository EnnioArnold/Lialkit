#!/usr/bin/env python3
"""
Partikel: Funken entlang eines gezeichneten Vektors und »Staub«, der sich zu
einer Form sammelt. Reines numpy, kein Qt/Matplotlib/Manim auf Modulebene.

Der Zustand liegt in Arrays (`pos`, `vel`, `alter`, `leben`, `rgb`, `ziel`);
`schritt(dt)` rechnet einen Zeitschritt, `rgba()` und `groesse()` liefern, was
gezeichnet wird. Damit taugt dasselbe System für Matplotlib (FuncAnimation,
`zeichne_mpl`), als Datenquelle für die Qt-App (QPainter-Punkte aus `pos`/`rgba`)
und für manimgx (`manim_szene`: Partikel als Dots mit Glow-Hof).

Farben nur aus design.py: Orange, Hero-Glow, Hero-Pink (Funken), Tinte (Staub).

    from lialkit.grafik.particles import Partikel
    p = Partikel(seed=1)
    p.funken((2, 1), richtung=(2, 1), n=12)      # an der Pfeilspitze
    p.staub(punkte_der_form)                       # sammelt sich auf der Form
    for _ in range(60):
        p.schritt(1 / 30)
"""

from __future__ import annotations

import numpy as np

from .. import design as D

FUNKEN = (D.PRIMARY, D.HERO_GLOW, D.HERO_PINK)
STAUB = (D.INK, D.CHARCOAL, D.ASH)       # Orange bleibt den Funken


def _rgb(farben) -> np.ndarray:
    return np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in farben])


class Partikel:
    """Ein Partikelsystem in 2D oder 3D; tote Partikel werden in `schritt` entfernt."""

    def __init__(self, dim: int = 2, seed: int | None = None):
        self.dim = dim
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((0, dim))
        self.vel = np.zeros((0, dim))
        self.ziel = np.zeros((0, dim))         # NaN = frei fliegend
        self.alter = np.zeros(0)
        self.leben = np.zeros(0)               # inf = lebt, bis man es entfernt
        self.rgb = np.zeros((0, 3))
        self.basis = np.zeros(0)               # Grösse je Partikel

    def __len__(self) -> int:
        return len(self.alter)

    def _neu(self, pos, vel, leben, farben, ziel=None, groesse=1.0):
        n = len(pos)
        ziel = np.full((n, self.dim), np.nan) if ziel is None else ziel
        self.pos = np.vstack([self.pos, pos])
        self.vel = np.vstack([self.vel, vel])
        self.ziel = np.vstack([self.ziel, ziel])
        self.alter = np.concatenate([self.alter, np.zeros(n)])
        self.leben = np.concatenate([self.leben, leben])
        self.rgb = np.vstack([self.rgb, _rgb(farben)[self.rng.integers(len(farben), size=n)]])
        self.basis = np.concatenate([self.basis, groesse * self.rng.uniform(0.6, 1.4, n)])

    def funken(self, ort, richtung=None, n: int = 10, tempo: float = 1.6,
               streuung: float = 0.9, leben=(0.35, 0.9), farben=FUNKEN):
        """n Funken bei `ort`; mit `richtung` sprühen sie nach hinten (gegen die Zeichenrichtung)."""
        ort = np.asarray(ort, float)
        if richtung is None or not np.any(richtung):
            v = self.rng.normal(size=(n, self.dim))
        else:
            r = -np.asarray(richtung, float) / np.linalg.norm(richtung)
            v = r + streuung * self.rng.normal(size=(n, self.dim))
        v *= (tempo * self.rng.uniform(0.4, 1.0, n) / np.maximum(np.linalg.norm(v, axis=1), 1e-9))[:, None]
        self._neu(np.repeat(ort[None], n, 0), v, self.rng.uniform(*leben, n), farben)

    def staub(self, ziele, bereich: float = 4.0, farben=STAUB, groesse: float = 0.7):
        """Ein Staubkorn je Zielpunkt, zufällig im Würfel ±bereich verteilt; `schritt` zieht es zum Ziel."""
        ziele = np.asarray(ziele, float)
        start = self.rng.uniform(-bereich, bereich, ziele.shape)
        self._neu(start, np.zeros_like(ziele), np.full(len(ziele), np.inf), farben,
                  ziel=ziele, groesse=groesse)

    def schritt(self, dt: float, schwerkraft=None, reibung: float = 2.5,
                feder: float = 9.0, daempfung: float = 4.5, zittern: float = 0.0):
        """Ein Zeitschritt (semi-implizites Euler). Staub: gedämpfte Feder zum Ziel."""
        frei = np.isnan(self.ziel[:, 0])
        acc = np.zeros_like(self.pos)
        if schwerkraft is not None:
            acc[frei] += np.asarray(schwerkraft, float)
        acc[frei] -= reibung * self.vel[frei]
        gebunden = ~frei
        acc[gebunden] += feder * (self.ziel[gebunden] - self.pos[gebunden]) \
            - daempfung * self.vel[gebunden]
        if zittern:
            acc += zittern * self.rng.normal(size=acc.shape)
        self.vel += acc * dt
        self.pos += self.vel * dt
        self.alter += dt
        lebt = self.alter < self.leben
        for name in ("pos", "vel", "ziel", "alter", "leben", "rgb", "basis"):
            setattr(self, name, getattr(self, name)[lebt])

    def rest(self) -> np.ndarray:
        """Anteil Restleben 0…1 (Staub: 1)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            r = 1 - self.alter / self.leben
        return np.where(np.isinf(self.leben), 1.0, np.clip(r, 0, 1))

    def rgba(self) -> np.ndarray:
        """Farbe mit Deckkraft: Funken verglühen (quadratisch), Staub bleibt sichtbar."""
        return np.column_stack([self.rgb, self.rest() ** 2])

    def groesse(self, skala: float = 1.0) -> np.ndarray:
        """Grösse je Partikel; Funken schrumpfen beim Verglühen."""
        return skala * self.basis * (0.4 + 0.6 * self.rest())

    def gesammelt(self, toleranz: float = 0.05) -> bool:
        """True, wenn jedes Staubkorn auf seinem Ziel liegt."""
        gebunden = ~np.isnan(self.ziel[:, 0])
        return bool(np.all(np.linalg.norm(self.pos[gebunden] - self.ziel[gebunden], axis=1) < toleranz))


def entlang(punkte, n: int) -> np.ndarray:
    """n gleichmässig verteilte Punkte auf dem Streckenzug `punkte` (für `staub`)."""
    P = np.asarray(punkte, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])])


# --------------------------------------------------------------------------
# Matplotlib
# --------------------------------------------------------------------------

def zeichne_mpl(ax, p: Partikel, artists=None, skala: float = 30.0):
    """Partikel als zwei Scatter-Ebenen (weiter Glow-Hof + Kern); gibt die Artists für FuncAnimation zurück."""
    pos = p.pos if len(p) else np.zeros((0, 2))
    farbe, gr = p.rgba(), p.groesse(skala)
    hof = farbe.copy()
    hof[:, 3] *= 0.18
    if artists is None:
        artists = (ax.scatter([], [], linewidths=0, zorder=5),
                   ax.scatter([], [], linewidths=0, zorder=6))
    for art, c, s in ((artists[0], hof, gr * 6), (artists[1], farbe, gr)):
        art.set_offsets(pos[:, :2])
        art.set_facecolors(c)
        art.set_sizes(s)
    return artists


def demo_mpl(pfad: str, fps: int = 30, sekunden: float = 4.0, seed: int = 3):
    """
    Demo: Staub sammelt sich zum Buchstaben F (Folie 6), dann wird der Vektor
    v = (5, 0.6) gezeichnet und sprüht an der Spitze Funken. Schreibt GIF/MP4 nach `pfad`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    from ..rechnen.abbildung import BUCHSTABE_F_FOLIEN
    from .plots import TITLE, _RC

    F = np.array([[float(x) for x in z] for z in BUCHSTABE_F_FOLIEN.rows[:2]]).T
    F = np.vstack([F, F[:1]])
    v = np.array([5.0, 0.6])                    # unter dem F durch, ohne es zu kreuzen
    p = Partikel(seed=seed)
    p.staub(entlang(F, 160), bereich=5)
    n = int(fps * sekunden)
    start = n // 2                               # erst sammeln, dann zeichnen

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.set_xlim(-1, 6)
        ax.set_ylim(-1, 6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("Partikel: Staub → F, Funken an v", loc="left", **TITLE)
        pfeil, = ax.plot([], [], color=D.PRIMARY, lw=2.4, solid_capstyle="round", zorder=4)
        art = zeichne_mpl(ax, p)

        def bild(i):
            if i >= start:
                t = min(1.0, (i - start) / (n - start - fps // 2))
                spitze = t * v
                pfeil.set_data([0, spitze[0]], [0, spitze[1]])
                if t < 1:
                    p.funken(spitze, richtung=v, n=6)
            p.schritt(1 / fps)
            return (*zeichne_mpl(ax, p, art), pfeil)

        anim = FuncAnimation(fig, bild, frames=n, interval=1000 / fps, blit=True)
        if str(pfad).endswith(".gif"):
            anim.save(pfad, writer=PillowWriter(fps=fps))
        else:
            anim.save(pfad, fps=fps)
        plt.close(fig)
    return pfad


# --------------------------------------------------------------------------
# manimgx
# --------------------------------------------------------------------------

def manim_szene(pool: int = 220):
    """
    Beispielszene für manimgx: Staub sammelt sich zu einem Quadrat, dann
    wächst ein Vektor mit Funken an der Spitze. Partikel sind Dots (fester Pool,
    je ein Glow-Hof dahinter), die ein Updater aus `Partikel` nachführt.

        # szene.py:  PartikelSzene = manim_szene(); PartikelSzene.__module__ = __name__
        python3 -m manimgx render szene.py PartikelSzene -o /tmp/partikel.mp4
    """
    import manimgx as m

    th = D.ANIM

    class PartikelSzene(m.Scene):
        def construct(self):
            self.camera.background_color = th["background"]
            p = Partikel(seed=2)
            quadrat = 1.5 * np.array([[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]], float) - 1.5
            p.staub(entlang(quadrat, 120), bereich=4)
            hof = m.VGroup(*[m.Dot(radius=0.18, fill_opacity=0) for _ in range(pool)])
            kern = m.VGroup(*[m.Dot(radius=0.05, fill_opacity=0) for _ in range(pool)])
            spitze = m.ValueTracker(0.0)
            o, v = np.array([-3.5, -2.3]), np.array([7.0, 0.0])   # unter dem Quadrat durch

            def nachfuehren(_mob, dt):
                t = spitze.get_value()
                if 0 < t < 1:
                    p.funken(o + t * v, richtung=v, n=5)
                p.schritt(dt or 1 / 30)
                farbe, gr = p.rgba(), p.groesse()
                for k in range(pool):
                    an = k < len(p)
                    for d, deck, r in ((hof[k], 0.18, 0.18), (kern[k], 1.0, 0.05)):
                        if not an:
                            d.set_fill(opacity=0)
                            continue
                        hexf = "#%02x%02x%02x" % tuple(int(255 * c) for c in farbe[k, :3])
                        d.move_to([*p.pos[k], 0]).set_fill(hexf, opacity=deck * farbe[k, 3])
                        d.set_stroke(width=0)
                        d.scale_to_fit_width(2 * r * gr[k])

            kern.add_updater(nachfuehren)
            self.add(hof, kern)
            self.wait(2.0)
            pfeil = m.always_redraw(lambda: m.Arrow(
                [*o, 0], [*(o + max(spitze.get_value(), 1e-3) * v), 0],
                buff=0, color=th["accent"], stroke_width=5))
            self.add(pfeil)
            self.play(spitze.animate.set_value(1.0), run_time=1.6)
            self.wait(1.0)

    return PartikelSzene


if __name__ == "__main__":                       # python3 -m lialkit.grafik.particles /tmp/partikel.gif
    import sys
    print(demo_mpl(sys.argv[1] if len(sys.argv) > 1 else "/tmp/lialkit-partikel.gif"))
