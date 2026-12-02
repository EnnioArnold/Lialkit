#!/usr/bin/env python3
"""
Gemeinsame Grundlage der neuen Szenen (didaktischer 3Blue1Brown-Stil im
Replicate-Look): Koordinatengitter, das mitgeht (ApplyMatrix), Basisvektoren
als Pfeile, kurze Erklärung unten, Titel oben links.

Farbcode: Original Tinte/Ash, Bild und Resultat Orange, Hilfslinien Ash
gestrichelt. `bauen()` liefert die zwei Grundklassen erst beim Rendern, damit
das Modul ohne Engine importierbar bleibt.
"""

from __future__ import annotations

import importlib
import os
import re

from .anim import AnimationJob, _calm, _swiss_text, engine

_TIEF = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def tief(name: str) -> str:
    """»v_1« → »v₁« (Text kann keine Indizes setzen)."""
    return re.sub(r"_\{?(\d+)\}?", lambda m: m.group(1).translate(_TIEF), name)


def zahl(x: float) -> str:
    """Kurze Dezimalzahl mit echtem Minuszeichen."""
    return f"{float(x):.4g}".replace("-", "−")


def koeff(k: float, name: str) -> str:
    """»3a«, »a« statt »1a«, »−b« statt »−1b«."""
    if abs(k - 1) < 1e-12:
        return tief(name)
    if abs(k + 1) < 1e-12:
        return "\u2212" + tief(name)
    return zahl(k) + tief(name)


def summe_text(ks, namen) -> str:
    """»3a − 2b + c« mit Vorzeichen als Operator."""
    out = ""
    for i, (k, n) in enumerate(zip(ks, namen)):
        t = koeff(abs(k), n) if i else koeff(k, n)
        out += t if i == 0 else (" + " if k >= 0 else " \u2212 ") + t
    return out


def tex_matrix(M) -> str:
    """LaTeX-Quelltext einer Matrix (pmatrix)."""
    zeilen = [" & ".join(f"{float(c):.4g}" for c in row) for row in M]
    return r"\begin{pmatrix}" + r" \\ ".join(zeilen) + r"\end{pmatrix}"


def bauen():
    """(Flach, Raum): Grundklassen für ebene und räumliche Szenen."""
    import numpy as np

    from .anim import _build_vector_scenes
    mod = importlib.import_module(engine())
    g = lambda *names: tuple(getattr(mod, n) for n in names)        # noqa: E731
    Scene, VGroup, NumberPlane, Arrow, Dot, Text0, FadeIn, FadeOut, FadeTransform, Write, \
        DOWN, UP, LEFT, RIGHT, ORIGIN = g(
            "Scene", "VGroup", "NumberPlane", "Arrow", "Dot", "Text", "FadeIn", "FadeOut",
            "FadeTransform", "Write", "DOWN", "UP", "LEFT", "RIGHT", "ORIGIN")
    Text = _swiss_text(Text0)

    def kopf_gruppe(self, text, sub=""):
        gr = VGroup(Text(text, font_size=30, color=self.theme.text))
        if sub:
            gr.add(Text(sub, font_size=22, color=self.theme.muted))
        return gr.arrange(DOWN, buff=0.16, aligned_edge=LEFT).to_corner(UP + LEFT, buff=0.5)

    def unten(self, text):
        t = Text(text, font_size=25, color=self.theme.text)
        if t.width > 12.6:
            t.scale(12.6 / t.width)
        return t.to_edge(DOWN, buff=0.4)

    class Flach(Scene):
        """Ebene Szene: Gitter, Pfeile, Titel oben links, Erklärung unten."""
        play = _calm(mod, Scene)

        def setup(self):
            self.job = AnimationJob.from_json(os.environ["LIALKIT_JOB"])
            self.theme = self.job.theme
            self.camera.background_color = self.theme.background
            self.u, self.o, self._erkl = 1.0, np.array([0.0, -0.35, 0.0]), None

        # -- Koordinaten ---------------------------------------------------
        def setze(self, punkte, breit=5.8, hoch=2.45):
            """Zeichenlänge je Einheit u und Ursprung o so wählen, dass alle Punkte passen."""
            P = np.array([[float(p[0]), float(p[1])] for p in punkte] + [[0.0, 0.0]])
            lo, hi = P.min(axis=0), P.max(axis=0)
            weite = np.maximum(hi - lo, 1.0)
            self.u = min(2 * breit / weite[0], 2 * hoch / weite[1], 2.2)
            mitte = (lo + hi) / 2
            self.o = np.array([-mitte[0] * self.u, -0.2 - mitte[1] * self.u, 0.0])

        def pt(self, v):
            return self.o + self.u * np.array([float(v[0]), float(v[1]), 0.0])

        def ebene(self, deckkraft=0.5, farbe=None, breite=1.3, nx=None, ny=None):
            """NumberPlane (Ursprung bei self.o); ohne nx, ny füllt sie den ganzen Bildschirm."""
            th, u = self.theme, self.u
            nx = nx or int((8.0 + abs(self.o[0])) / u) + 2
            ny = ny or int((4.6 + abs(self.o[1])) / u) + 2
            p = NumberPlane(x_range=[-nx, nx, 1], y_range=[-ny, ny, 1],
                            x_length=2 * nx * u, y_length=2 * ny * u,
                            background_line_style=dict(stroke_color=farbe or th.muted,
                                                       stroke_width=breite,
                                                       stroke_opacity=deckkraft),
                            axis_config=dict(stroke_color=farbe or th.muted, stroke_width=2.6,
                                             stroke_opacity=min(1, deckkraft + 0.35)))
            return p.move_to(self.o)

        def pfeil(self, v, farbe, start=(0, 0), breite=6):
            a, b = self.pt(start), self.pt((start[0] + v[0], start[1] + v[1]))
            if np.linalg.norm(b - a) < 0.05:
                return Dot(b, color=farbe, radius=0.06)
            return Arrow(a, b, buff=0, color=farbe, stroke_width=breite)

        def etikett(self, text, v, farbe, start=(0, 0), abstand=0.28, groesse=26):
            """Beschriftung neben der Pfeilspitze, von der Pfeilrichtung weg."""
            ende = np.array([start[0] + v[0], start[1] + v[1]], dtype=float)
            r = np.array([v[0], v[1]], dtype=float)
            r = r / max(np.linalg.norm(r), 1e-9)
            t = Text(tief(text), font_size=groesse, color=farbe)
            return t.move_to(self.pt(ende) + np.array([r[0], r[1], 0.0]) * (abstand + 0.18))

        # -- Text ----------------------------------------------------------
        def kopf(self, text, sub=""):
            gr = kopf_gruppe(self, text, sub)
            self.play(Write(gr), run_time=1.2)
            return gr

        def erklaere(self, text, run_time=0.8):
            """Eine Zeile unten; die vorige geht in die neue über."""
            neu = unten(self, text)
            if self._erkl is None:
                self.play(FadeIn(neu), run_time=run_time)
            else:
                self.play(FadeTransform(self._erkl, neu), run_time=run_time)
            self._erkl = neu
            return neu

    class Raum(_build_vector_scenes()["vec_dot"].__mro__[1]):
        """Räumliche Szene (Achsen, Kamera aus VectorScene) mit Erklärung unten."""

        def setup(self):
            super().setup()
            self._erkl = None

        def open_view(self, extra=(), zoom=1.3):
            super().open_view(extra)
            self.set_camera_orientation(zoom=zoom)       # Bild füllt mehr vom Rahmen

        def erklaere(self, text, run_time=0.8):
            neu = unten(self, text)
            self.add_fixed_in_frame_mobjects(neu)
            if self._erkl is None:
                self.play(FadeIn(neu), run_time=run_time)
            else:
                self.remove(self._erkl)
                self.play(FadeIn(neu), run_time=run_time)
            self._erkl = neu
            return neu

        def kopf(self, text, sub=""):
            return self.caption(text, sub)

    return Flach, Raum
