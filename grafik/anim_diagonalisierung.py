#!/usr/bin/env python3
"""
Manim-Szene »diag« zu SW 11 (Folie 12): Ax = VΛV⁻¹x in drei Schritten.

Das Gitter der Eigenbasis x₁, x₂ geht erst mit V⁻¹ in das Einheitsgitter über
(Basiswechsel in Eigenkoordinaten), dann streckt Λ die Achsen um λ₁, λ₂, und V
bringt alles zurück: das Endbild ist A angewandt auf das Startgitter. Eigene
Datei, weil anim.py schon gross ist; registriert wird die Szene in anim.py.
"""

from __future__ import annotations

import importlib
import os

from .anim import AnimationJob, Theme, _calm, _swiss_text, engine


def job_from_diagonalisierung(A, *, theme: Theme | None = None, quality: str = "low",
                              fmt: str = "mp4", title: str = "") -> AnimationJob:
    """Auftrag für die Szene 'diag': A (2×2, diagonalisierbar, reelle Eigenwerte)."""
    from ..rechnen.diagonalisierung import diagonalisieren
    r = diagonalisieren(A)
    if r.A.n != 2 or not r.diagonalisierbar:
        raise ValueError("Animiert wird eine diagonalisierbare 2×2-Matrix mit reellen Eigenwerten.")
    lam = [float(r.Lambda[i][i]) for i in range(2)]
    return AnimationJob(
        matrix=[[float(v) for v in row] for row in r.A.rows],
        vectors=[[float(v) for v in x] for x in r.eigenvektoren],
        vector_labels=[f"{l:.4g}" for l in lam],
        vector_note="A = VΛV⁻¹,  λ₁ = {},  λ₂ = {}".format(*[f"{l:.4g}" for l in lam]),
        scene="diag", title=title, theme=theme or Theme(), quality=quality, fmt=fmt)


def _build_diag_scenes():
    """Baut DiagScene erst bei Bedarf, damit anim.py ohne Engine importierbar bleibt."""
    mod = importlib.import_module(engine())
    Scene, VGroup, VMobject, Arrow, FadeIn, FadeOut, Transform, DOWN, UP, LEFT, RIGHT = (
        getattr(mod, n) for n in
        "Scene VGroup VMobject Arrow FadeIn FadeOut Transform DOWN UP LEFT RIGHT".split())
    Text = _swiss_text(mod.Text)
    import numpy as np

    class DiagScene(Scene):
        """Eigenbasis-Gitter: V⁻¹ (Basiswechsel) → Λ (Streckung) → V (zurück) = A."""
        play = _calm(mod, Scene)

        def setup(self):
            self.job = AnimationJob.from_json(os.environ["LIALKIT_JOB"])
            self.theme = self.job.theme
            self.camera.background_color = self.theme.background

        def construct(self):
            th, job = self.theme, self.job
            V = np.array(job.vectors, dtype=float).T          # Spalten x₁, x₂
            V = V / np.linalg.norm(V, axis=0)                  # normiert: Startgitter gut sichtbar
            L = np.diag([float(s) for s in job.vector_labels])
            Vi = np.linalg.inv(V)
            stufen = [np.eye(2), Vi, L @ Vi, V @ L @ Vi]       # wirken auf das Startgitter
            texte = ["Eigenbasis x₁, x₂", "V⁻¹: Basiswechsel in Eigenkoordinaten",
                     "Λ: Streckung um λ₁ und λ₂", "V: zurück  →  A = VΛV⁻¹"]
            s = np.linspace(-3, 3, 7)                          # Gitter darf aus dem Bild laufen
            start = [V @ np.array([[a, a], [-3, 3]]) for a in s] + \
                    [V @ np.array([[-3, 3], [a, a]]) for a in s]
            weite = max(float(np.abs(T @ V).max()) for T in stufen)   # die Pfeile passen immer
            u = 2.6 / max(weite, 1e-9)
            versatz = np.array([0.0, -0.6, 0.0])

            def pt(p):
                return np.array([p[0] * u, p[1] * u, 0.0]) + versatz

            def gitter(T):
                g = VGroup()
                for li in start:
                    m = VMobject(color=th.muted, stroke_width=1.6, stroke_opacity=0.55)
                    m.set_points_as_corners([pt(T @ li[:, 0]), pt(T @ li[:, 1])])
                    g.add(m)
                return g

            def pfeile(T):
                return VGroup(*[Arrow(pt((0, 0)), pt(T @ V[:, k]), buff=0, stroke_width=6,
                                      color=th.accent if k == 0 else th.pivot) for k in range(2)])

            kopf = VGroup(Text("Diagonalisierung  A = VΛV⁻¹", font_size=30, color=th.text),
                          Text(job.vector_note, font_size=22, color=th.muted))
            kopf.arrange(DOWN, buff=0.18, aligned_edge=LEFT).to_corner(UP + LEFT, buff=0.5)
            legende = VGroup(Text("x₁", font_size=24, color=th.accent),
                             Text("x₂", font_size=24, color=th.pivot))
            legende.arrange(DOWN, buff=0.12, aligned_edge=LEFT).to_corner(UP + RIGHT, buff=0.5)
            netz, pf = gitter(stufen[0]), pfeile(stufen[0])
            schritt = Text(texte[0], font_size=26, color=th.text).to_edge(DOWN, buff=0.4)
            self.play(FadeIn(kopf), FadeIn(legende), FadeIn(netz), FadeIn(pf), FadeIn(schritt),
                      run_time=1.0)
            self.wait(0.8)
            for T, text in zip(stufen[1:], texte[1:]):
                neu = Text(text, font_size=26, color=th.text).to_edge(DOWN, buff=0.4)
                self.play(FadeOut(schritt), run_time=0.3)
                self.play(Transform(netz, gitter(T)), Transform(pf, pfeile(T)),
                          FadeIn(neu), run_time=2.2)
                schritt = neu
                self.wait(0.9)
            self.wait(1.2)

    return {"diag": DiagScene}
