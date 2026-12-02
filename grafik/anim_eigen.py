#!/usr/bin/env python3
"""
Manim-Szene zu SW 10: Vektoren drehen sich unter A, die Eigenrichtungen
leuchten auf.

Ein Kranz von Einheitsvektoren geht stetig von x zu A x über (Zwischenstufe
(1 − t)·I + t·A). Fast alle drehen sich dabei; nur die Eigenvektoren bleiben
auf ihrer Geraden und werden bloss um λ gestreckt (Folie 4/7). Registriert in
anim.py als Szene »eigen«; Aufträge baut job_from_eigen.
"""

from __future__ import annotations

import importlib
import math
import os

from .. import design as D
from .anim import AnimationJob, Theme, _calm, _orbs, _swiss_text, engine


def job_from_eigen(matrix, *, theme: Theme | None = None, quality: str = "low",
                   fmt: str = "mp4", title: str = "") -> AnimationJob:
    """
    Auftrag für die Szene »eigen« zu einer 2×2-Matrix.

    Die Eigenwerte und -vektoren rechnet lialkit exakt (eigenwerte); fürs Zeichnen
    landen die normierten Eigenvektoren als Gleitkomma in `vectors` und
    »λ1 = 3« usw. in `vector_labels`. Ohne reelle Eigenwerte bleibt die Liste leer.
    """
    from ..rechnen.eigen import eigenwerte
    rows = [[float(c) for c in r] for r in matrix]
    if len(rows) != 2 or any(len(r) != 2 for r in rows):
        raise ValueError("Die Eigenvektor-Szene zeigt 2×2-Matrizen.")
    e = eigenwerte(matrix)
    vecs, labels = [], []
    for i, (w, x) in enumerate(zip(e.eigenwerte, e.eigenvektoren)):
        if x is None or isinstance(w, complex):
            continue
        vecs.append([float(c) for c in x])
        labels.append(f"λ{'₁₂'[i] if i < 2 else i + 1} = {float(w):.4g}".replace("-", "−"))
    note = "A = (" + "; ".join(" ".join(f"{c:g}" for c in r) for r in rows) + ")"
    return AnimationJob(matrix=rows, vectors=vecs, vector_labels=labels, vector_note=note,
                        scene="eigen", title=title, theme=theme or Theme(),
                        quality=quality, fmt=fmt)


def build_scenes():
    """Baut die Szenenklasse erst beim Rendern (Modul bleibt ohne Manim importierbar)."""
    mod = importlib.import_module(engine())
    Scene, VGroup, VMobject, Arrow, Line, Circle, FadeIn, FadeOut, Transform, \
        DOWN, UP, LEFT, RIGHT = (getattr(mod, n) for n in (
            "Scene VGroup VMobject Arrow Line Circle FadeIn FadeOut Transform "
            "DOWN UP LEFT RIGHT").split())
    Text = _swiss_text(mod.Text)
    import numpy as np

    class EigenScene(Scene):
        """Kranz aus Einheitsvektoren unter A; Eigenrichtungen im Akzent."""
        play = _calm(mod, Scene)

        def setup(self):
            self.job = AnimationJob.from_json(os.environ["LIALKIT_JOB"])
            self.theme = self.job.theme
            self.camera.background_color = self.theme.background

        def construct(self):
            th, job = self.theme, self.job
            A = np.array(job.matrix, dtype=float)
            eigen = [np.array(v, dtype=float) for v in job.vectors]
            t = np.linspace(0, 2 * math.pi, 200)
            kreis = np.vstack([np.cos(t), np.sin(t)])
            spanne = max(1.0, float(np.abs(A @ kreis).max()))
            u = 2.8 / spanne                                # Zeichenlänge je Einheit
            mitte = np.array([2.2, -0.4, 0.0])

            def pt(v):
                return np.array([v[0] * u, v[1] * u, 0.0]) + mitte

            def kurve(punkte, farbe, breite):
                m = VMobject(color=farbe, stroke_width=breite)
                m.set_points_as_corners([pt(p) for p in punkte.T])
                return m

            def pfeil(v, farbe, breite, deckkraft=1.0):
                a = Arrow(pt((0, 0)), pt(v), buff=0, color=farbe, stroke_width=breite)
                a.set_opacity(deckkraft)
                return a

            self.add(_orbs(mod, th))
            achsen = VGroup(Line(pt((-spanne * 1.1, 0)), pt((spanne * 1.1, 0)), color=th.muted,
                                 stroke_width=1.5),
                            Line(pt((0, -spanne * 1.1)), pt((0, spanne * 1.1)), color=th.muted,
                                 stroke_width=1.5))
            kopf = VGroup(Text("A x = λ x", font_size=40, color=th.text),
                          Text("Welche Richtungen bleiben gleich?", font_size=24, color=th.muted),
                          Text(job.vector_note, font_size=22, color=th.muted))
            kopf.arrange(DOWN, buff=0.2, aligned_edge=LEFT).to_corner(UP + LEFT, buff=0.5)

            n = 16
            phi = np.linspace(0, 2 * math.pi, n, endpoint=False)
            X = np.vstack([np.cos(phi), np.sin(phi)])
            Y = A @ X
            pfeile = VGroup(*[pfeil(X[:, k], th.muted, 3) for k in range(n)])
            bilder = VGroup(*[pfeil(Y[:, k], th.text, 3) for k in range(n)])
            ring, ellipse = kurve(kreis, th.muted, 2), kurve(A @ kreis, th.text, 3)
            e0 = VGroup(*[pfeil(x, th.accent, 6) for x in eigen])
            e1 = VGroup(*[pfeil(A @ x, th.accent, 6) for x in eigen])

            def unten(text):
                z = Text(text, font_size=25, color=th.text)
                return z.to_edge(DOWN, buff=0.4)

            z1 = unten("Ein Kranz aus Einheitsvektoren x; zwei Richtungen sind orange markiert.")
            self.play(FadeIn(achsen), mod.Write(kopf), FadeIn(ring), FadeIn(z1), run_time=1.2)
            self.play(FadeIn(pfeile), FadeIn(e0), run_time=1.0)
            self.wait(0.8)
            z2 = unten("A bewegt jeden Vektor: x ↦ A·x. Fast alle ändern ihre Richtung.")
            self.play(mod.FadeTransform(z1, z2), run_time=0.6)
            self.play(Transform(pfeile, bilder), Transform(ring, ellipse),
                      Transform(e0, e1), run_time=3.5)
            self.wait(0.8)

            # Aufleuchten: Eigengeraden, breite durchscheinende Kopie, Beschriftung
            if eigen:
                geraden = VGroup(*[Line(pt(-x * spanne * 1.1), pt(x * spanne * 1.1), color=th.accent,
                                        stroke_width=2).set_opacity(0.55) for x in eigen])
                glanz = VGroup(*[pfeil(A @ x, th.accent, 18, 0.25) for x in eigen])
                namen = VGroup()
                for x, label in zip(eigen, job.vector_labels):
                    ende = A @ x if np.linalg.norm(A @ x) > 0.3 else x
                    tag = Text(label, font_size=26, color=th.accent)
                    tag.next_to(pt(ende), RIGHT if ende[0] >= 0 else LEFT, buff=0.15)
                    namen.add(tag)
                self.play(FadeIn(geraden), FadeIn(glanz), pfeile.animate.set_opacity(0.35),
                          run_time=1.2)
                self.play(FadeIn(namen), run_time=0.8)
                fazit = "Nur die Eigenvektoren bleiben auf ihrer Geraden."
            else:
                fazit = "Keine reellen Eigenwerte: jede Richtung dreht sich."
            self.play(mod.FadeTransform(z2, unten(fazit)), run_time=0.8)
            self.wait(2.0)

    return {"eigen": EigenScene}
