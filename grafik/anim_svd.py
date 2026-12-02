#!/usr/bin/env python3
"""
Manim-Szene »svd« (SW 12, Folie 11): Der Einheitskreis wird nacheinander
gedreht (Vᵀ), gestreckt (Σ) und wieder gedreht (U); am Ende ist er die
Ellipse A·Kreis mit den Halbachsen σ₁u₁ und σ₂u₂.

Der Auftrag kommt aus anim.job_from_svd: matrix = A, vectors = [v₁, v₂, u₁,
u₂, (σ₁, σ₂)] aus singulaerwertzerlegung (gleiche Vorzeichen wie der Rechenweg).
Gebaut wird erst beim Rendern (Engine im Kindprozess), wie in anim.py.
"""

from __future__ import annotations

import importlib
import os


def build():
    from .anim import AnimationJob, _calm, _swiss_text, engine
    from .. import design as D

    mod = importlib.import_module(engine())
    Scene, VGroup, VMobject, Arrow, FadeIn, Transform, FadeTransform, Write, DOWN, UP, LEFT, RIGHT = (
        getattr(mod, n) for n in "Scene VGroup VMobject Arrow FadeIn Transform FadeTransform Write DOWN UP LEFT RIGHT".split())
    Text = _swiss_text(mod.Text)
    import numpy as np

    class SVDScene(Scene):
        """Kreis → Vᵀ → Σ → U → Ellipse, je ein Schritt mit Beschriftung."""
        play = _calm(mod, Scene)

        def setup(self):
            self.job = AnimationJob.from_json(os.environ["LIALKIT_JOB"])
            self.theme = self.job.theme
            self.camera.background_color = self.theme.background

        def construct(self):
            th, job = self.theme, self.job
            v1, v2, u1, u2, s = (np.array(x, dtype=float) for x in job.vectors)
            V, U, S = np.column_stack([v1, v2]), np.column_stack([u1, u2]), np.diag(s)
            stufen = [("x auf dem Einheitskreis", np.eye(2), V),
                      ("1. Vᵀ: Drehung/Spiegelung, vᵢ → eᵢ", V.T, np.eye(2)),
                      ("2. Σ: Streckung um σ₁, σ₂", S @ V.T, S),
                      ("3. U: Drehung/Spiegelung, Ax = UΣVᵀx", U @ S @ V.T, U @ S)]
            u = 3.0 / max(1.0, float(s.max()))                   # Zeichenlänge je Einheit
            versatz = np.array([0.0, -0.6, 0.0])
            t = np.linspace(0, 2 * np.pi, 121)
            kreis = np.vstack([np.cos(t), np.sin(t)])

            def pt(p):
                return np.array([p[0] * u, p[1] * u, 0.0]) + versatz

            def kurve(M):
                m = VMobject(color=th.text, stroke_width=4)
                m.set_points_as_corners([pt(p) for p in (M @ kreis).T])
                return m

            def pfeile(P):
                g = VGroup()
                for j, farbe in enumerate(D.ANIM_VECTORS[:2]):
                    ende = P[:, j] if np.linalg.norm(P[:, j]) > 1e-6 else P[:, j] + 1e-3
                    g.add(Arrow(pt((0, 0)), pt(ende), buff=0, color=farbe, stroke_width=6))
                return g

            def gitter(M):
                """Mitgehendes Koordinatengitter: die Bilder der Geraden x = a und y = a."""
                g = VGroup()
                for a in range(-6, 7):
                    for p0, p1 in (((a, -6), (a, 6)), ((-6, a), (6, a))):
                        m = VMobject(color=th.muted, stroke_width=1.2, stroke_opacity=0.4)
                        m.set_points_as_corners([pt(M @ np.array(p0, float)), pt(M @ np.array(p1, float))])
                        g.add(m)
                return g

            def kopf(text):
                g = VGroup(Text(text, font_size=30, color=th.text))
                if job.vector_note:
                    g.add(Text(job.vector_note, font_size=22, color=th.muted))
                g.arrange(DOWN, buff=0.18, aligned_edge=LEFT)
                return g.to_corner(UP + LEFT, buff=0.5)

            achsen = VGroup(*(VMobject(color=th.muted, stroke_width=2, stroke_opacity=0.5)
                              for _ in range(2)))
            achsen[0].set_points_as_corners([pt((-5.5 / u, 0)), pt((5.5 / u, 0))])
            achsen[1].set_points_as_corners([pt((0, -2.9 / u)), pt((0, 3.4 / u))])
            legende = VGroup(Text("v₁ → e₁ → σ₁e₁ → σ₁u₁", font_size=20, color=D.ANIM_VECTORS[0]),
                             Text("v₂ → e₂ → σ₂e₂ → σ₂u₂", font_size=20, color=D.ANIM_VECTORS[1]))
            legende.arrange(DOWN, buff=0.12, aligned_edge=LEFT).to_corner(UP + RIGHT, buff=0.5)

            form, pf, titel = kurve(stufen[0][1]), pfeile(stufen[0][2]), kopf(stufen[0][0])
            form.set_color(th.accent)
            netz = gitter(np.eye(2))
            self.play(FadeIn(netz), FadeIn(achsen), FadeIn(form), FadeIn(pf), Write(titel),
                      FadeIn(legende), run_time=1.4)
            self.wait(0.8)
            for text, M, P in stufen[1:]:
                neu = kopf(text)
                self.play(Transform(form, kurve(M)), Transform(pf, pfeile(P)),
                          Transform(netz, gitter(M)), FadeTransform(titel, neu), run_time=2.2)
                titel = neu
                self.wait(0.9)
            self.wait(1.2)

    return {"svd": SVDScene}
