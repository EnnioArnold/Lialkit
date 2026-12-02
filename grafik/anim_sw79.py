#!/usr/bin/env python3
"""
Manim-Szenen zu SW 7 bis 9 (Teil von anim.py, nur ausgelagert, weil anim.py
schon gross ist). Gleiche Engine, gleiches Theme, ebenfalls ohne LaTeX.

    drehzentrum  SW7 Folie 23: erst T(−c), dann A, dann T(c), Schritt für Schritt
    proj_ebene   SW8 Folien 13–17: b fällt senkrecht auf die Ebene C(A), p = Ax̂, e = b − p
    regr_ebene   SW9 Folie 12: die Regressionsebene durch die Punktwolke, Residuen senkrecht

Aufträge baut man mit job_drehzentrum, job_projektion_ebene, job_regressionsebene
und rendert sie mit anim.render(job).
"""

from __future__ import annotations

import importlib
import os

from .anim import AnimationJob, Theme, _calm, _swiss_text, engine


# --------------------------------------------------------------------------
# Aufträge
# --------------------------------------------------------------------------

def _floats(rows):
    return [[float(c) for c in r] for r in rows]


def job_drehzentrum(A, zentrum, punkte, note: str = "", *, theme: Theme | None = None,
                    quality: str = "low", fmt: str = "mp4") -> AnimationJob:
    """
    SW7 Folie 23 / Aufgabe 5: A (2×2) wirkt um das Zentrum c. `matrix` wird
    [[a11, a12, cx], [a21, a22, cy]]: die dritte Spalte ist hier das Zentrum,
    nicht eine Verschiebung. `punkte` sind Paare (x, y) in Zeichenreihenfolge.
    """
    A = _floats(A.rows if hasattr(A, "rows") else A)
    if len(A) != 2 or any(len(r) != 2 for r in A):
        raise ValueError("A muss eine 2×2-Matrix sein")
    cx, cy = (float(v) for v in zentrum)
    pts = _floats(punkte)
    if not pts or any(len(p) != 2 for p in pts):
        raise ValueError("Die Punkte brauchen je zwei Koordinaten.")
    return AnimationJob(matrix=[A[0] + [cx], A[1] + [cy]], vectors=pts, vector_note=note,
                        scene="drehzentrum", theme=theme or Theme(), quality=quality, fmt=fmt)


def job_projektion_ebene(A, b, note: str = "", *, theme: Theme | None = None,
                         quality: str = "low", fmt: str = "mp4") -> AnimationJob:
    """SW8: Spalten a₁, a₂ (3×2-Matrix A) und b; p wird exakt gerechnet (kleinste_quadrate)."""
    from ..rechnen.regression import kleinste_quadrate
    r = kleinste_quadrate(A, b)
    if r.A.shape != (3, 2):
        raise ValueError("Animiert wird die Projektion auf eine Ebene im R³ (A ist 3×2)")
    vecs = [list(r.A.column(0)), list(r.A.column(1)), list(r.b), list(r.p)]
    return AnimationJob(vectors=_floats(vecs), vector_labels=["a₁", "a₂", "b", "p"],
                        vector_note=note, scene="proj_ebene",
                        theme=theme or Theme(), quality=quality, fmt=fmt)


def job_regressionsebene(X, y, note: str = "", *, theme: Theme | None = None,
                         quality: str = "low", fmt: str = "mp4") -> AnimationJob:
    """SW9: zwei Einflussgrössen; `vectors` sind (x₁, x₂, y), `matrix` ist [[b₀, b₁, b₂]]."""
    from ..rechnen.multiple_regression import mehrfachregression
    r = mehrfachregression(X, y)
    if r.X.n != 3:
        raise ValueError("Die Regressionsebene gibt es nur bei zwei Einflussgrössen")
    pts = [[row[1], row[2], v] for row, v in zip(r.X.rows, r.y)]
    note = note or f"R² = {float(r.r2):.4f}"
    return AnimationJob(vectors=_floats(pts), matrix=[[float(v) for v in r.b]],
                        vector_note=note, scene="regr_ebene",
                        theme=theme or Theme(), quality=quality, fmt=fmt)


# --------------------------------------------------------------------------
# Szenen
# --------------------------------------------------------------------------

def build():
    """Szenenklassen erst beim Aufruf bauen (Modul bleibt ohne Manim importierbar)."""
    from .anim import _build_vector_scenes
    mod = importlib.import_module(engine())
    Scene, ThreeDScene, ThreeDAxes, VGroup, VMobject, Polygon, Dot, Dot3D, Line, \
        DashedLine, FadeIn, Create, Transform, FadeTransform, DOWN, UP, LEFT, RIGHT, DEGREES = (
            getattr(mod, n) for n in (
                "Scene ThreeDScene ThreeDAxes VGroup VMobject Polygon Dot Dot3D Line "
                "DashedLine FadeIn Create Transform FadeTransform DOWN UP LEFT RIGHT DEGREES").split())
    Text = _swiss_text(mod.Text)
    import numpy as np

    from .anim_kern import bauen
    VectorScene = bauen()[1]            # Raum: VectorScene mit Erklärung unten und Zoom

    class DrehzentrumScene(Scene):
        """Der Körper wandert mit dem Zentrum in den Ursprung, wird abgebildet und zurückgeschoben."""
        play = _calm(mod, Scene)

        def setup(self):
            self.job = AnimationJob.from_json(os.environ["LIALKIT_JOB"])
            self.theme = self.job.theme
            self.camera.background_color = self.theme.background

        def construct(self):
            th = self.theme
            M = np.array(self.job.matrix, dtype=float)
            A, c = M[:, :2], M[:, 2]
            P0 = np.array(self.job.vectors, dtype=float).T
            P1 = P0 - c[:, None]                  # T(−c)
            P2 = A @ P1                           # A
            P3 = P2 + c[:, None]                  # T(c)
            alle = np.hstack([P0, P1, P2, P3, c[:, None], np.zeros((2, 1))])
            lo, hi = alle.min(axis=1) - 0.5, alle.max(axis=1) + 0.5
            u = min(11.0 / (hi[0] - lo[0]), 5.6 / (hi[1] - lo[1]))
            mitte = (lo + hi) / 2

            def pt(x, y):
                return np.array([(x - mitte[0]) * u, (y - mitte[1]) * u - 0.4, 0.0])

            def zug(P, farbe, breite):
                m = VMobject(color=farbe, stroke_width=breite)
                m.set_points_as_corners([pt(*p) for p in P.T])
                return m

            achsen = VGroup(Line(pt(lo[0], 0), pt(hi[0], 0), color=th.muted, stroke_width=2),
                            Line(pt(0, lo[1]), pt(0, hi[1]), color=th.muted, stroke_width=2))
            kopf = VGroup(Text("Abbildung um ein Zentrum c", font_size=30, color=th.text),
                          Text(self.job.vector_note or "M = T(c) · A · T(−c)",
                               font_size=22, color=th.muted))
            kopf.arrange(DOWN, buff=0.18, aligned_edge=LEFT).to_corner(UP + LEFT, buff=0.5)
            schritt = None
            zentrum = Dot(pt(*c), color=th.accent, radius=0.08)
            original = zug(P0, th.accent, 5)
            koerper = zug(P0, th.text, 4)
            # Gitter geht mit dem Körper: verschieben, mit A abbilden, zurückschieben (ApplyMatrix)
            nx, ny = int(8.0 / u) + 2, int(4.6 / u) + 2
            gitter = mod.NumberPlane(
                x_range=[-nx, nx, 1], y_range=[-ny, ny, 1], x_length=2 * nx * u, y_length=2 * ny * u,
                background_line_style=dict(stroke_color=th.muted, stroke_width=1.2, stroke_opacity=0.35),
                axis_config=dict(stroke_opacity=0.0)).move_to(pt(0, 0))
            self.add(gitter)
            self.play(FadeIn(gitter), FadeIn(achsen), FadeIn(kopf), FadeIn(original), FadeIn(zentrum), run_time=1.0)
            self.add(koerper)
            vc = np.array([c[0] * u, c[1] * u, 0.0])
            bewegung = [lambda: gitter.animate.shift(-vc),
                        lambda: mod.ApplyMatrix(A, gitter, about_point=pt(0, 0)),
                        lambda: gitter.animate.shift(vc)]
            for (P, text, z), gitter_schritt in zip(((P1, "1. T(−c): Zentrum in den Ursprung", np.zeros(2)),
                               (P2, "2. A wirkt um den Ursprung", np.zeros(2)),
                               (P3, "3. T(c): zurückschieben", c)), bewegung):
                neu = Text(text, font_size=25, color=th.text).to_edge(DOWN, buff=0.4)
                self.play(gitter_schritt(), Transform(koerper, zug(P, th.text, 4)),
                          FadeIn(neu) if schritt is None else FadeTransform(schritt, neu),
                          zentrum.animate.move_to(pt(*z)), run_time=1.6)
                schritt = neu
                self.wait(0.5)
            self.wait(1.2)

    class ProjektionEbeneScene(VectorScene):
        """b, die Ebene C(A) aus a₁ und a₂, das Lot e = b − p und der Schatten p = Ax̂."""

        def construct(self):
            a1, a2, b, p = self.vecs[:4]
            self.open_view(extra=[a1 + a2, b, p], zoom=1.15)
            # manimgx: bei θ = −52° steht das Bild schief am Rand; −125° zeigt z nach oben, mittig.
            self.set_camera_orientation(phi=68 * DEGREES, theta=-125 * DEGREES)
            self.kopf("Projektion von b auf C(A)", self.job.vector_note or "e = b − p steht senkrecht auf a₁ und a₂")
            x1, x2 = np.linalg.lstsq(np.column_stack([a1, a2]), p, rcond=None)[0]
            # Fläche: aufgeweitete Hülle von 0, a₁, a₂ und p (Koeffizienten bezüglich a₁, a₂)
            pk = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (x1, x2)])
            m = pk.mean(axis=0)
            pk = m + 1.25 * (pk - m)
            pk = pk[np.argsort(np.arctan2(pk[:, 1] - m[1], pk[:, 0] - m[0]))]
            ebene = Polygon(*[self.point(c1 * a1 + c2 * a2) for c1, c2 in pk],
                            color=self.theme.accent, fill_opacity=0.18, stroke_width=1)
            self.erklaere("Der Spaltenraum C(A): alle Linearkombinationen von a₁ und a₂.")
            self.play(FadeIn(ebene), run_time=1.0)
            farben = [self.theme.muted, self.theme.muted, self.theme.accent, self.theme.text]
            for v, name, farbe in zip((a1, a2, b), self.names, farben):
                if name == "b":
                    self.erklaere("b liegt nicht in der Ebene: Ax = b hat keine Lösung.")
                pfeil, tag = self.arrow(v, farbe), self.tag(name, v, farbe)
                self.pin(tag)
                self.play(Create(pfeil), FadeIn(tag), run_time=0.8)
                if name == "b":
                    self.wait(0.6)
            lot = DashedLine(self.point(b), self.point(p), color=self.theme.muted, stroke_width=3)
            self.erklaere("Das Lot e = b − p fällt senkrecht auf die Ebene.")
            self.play(Create(lot), run_time=1.2)
            tag_e = self.tag("e", (b + p) / 2 / 1.12, self.theme.muted)
            pfeil_p, tag_p = self.arrow(p, self.theme.text), self.tag("p", p, self.theme.text)
            self.pin(tag_e)
            self.pin(tag_p)
            self.erklaere("Der Fusspunkt p = Ax̂ ist die beste Näherung an b in C(A).")
            self.play(Create(pfeil_p), FadeIn(tag_p), FadeIn(tag_e), run_time=1.2)
            self.turn(5.0)

    class RegressionsebeneScene(ThreeDScene):
        """Die Punkte (x₁, x₂, y), dann die Ebene ŷ = b₀ + b₁x₁ + b₂x₂ und die Residuen."""
        play = _calm(mod, ThreeDScene)

        def setup(self):
            self.job = AnimationJob.from_json(os.environ["LIALKIT_JOB"])
            self.theme = self.job.theme
            self.camera.background_color = self.theme.background

        def construct(self):
            th = self.theme
            P = np.array(self.job.vectors, dtype=float)
            b0, b1, b2 = self.job.matrix[0]
            yhat = b0 + b1 * P[:, 0] + b2 * P[:, 1]
            lo = np.minimum(P.min(axis=0), [P[:, 0].min(), P[:, 1].min(), yhat.min()])
            hi = np.maximum(P.max(axis=0), [P[:, 0].max(), P[:, 1].max(), yhat.max()])
            pad = np.maximum((hi - lo) * 0.15, 0.5)
            lo, hi = lo - pad, hi + pad
            ecken = [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]
            z_ecken = [b0 + b1 * x + b2 * y for x, y in ecken]
            lo[2], hi[2] = min(lo[2], *z_ecken), max(hi[2], *z_ecken)   # Ebene ganz im Bild
            # Jede Achse auf ca. 4 Einheiten: Gewichte und Stunden haben andere Grössenordnungen.
            axes = ThreeDAxes(x_range=[lo[0], hi[0], (hi[0] - lo[0]) / 4],
                              y_range=[lo[1], hi[1], (hi[1] - lo[1]) / 4],
                              z_range=[lo[2], hi[2], (hi[2] - lo[2]) / 4],
                              x_length=4.5, y_length=4.5, z_length=3.0)
            axes.set_color(th.muted)
            self.set_camera_orientation(phi=68 * DEGREES, theta=-125 * DEGREES)
            kopf = VGroup(Text("Regressionsebene", font_size=30, color=th.text),
                          Text(f"ŷ = {b0:.4g} + {b1:.4g}·x₁ + {b2:.4g}·x₂   {self.job.vector_note}",
                               font_size=22, color=th.muted))
            kopf.arrange(DOWN, buff=0.18, aligned_edge=LEFT).to_corner(UP + LEFT, buff=0.5)
            self.add_fixed_in_frame_mobjects(kopf)
            zeile = [None]

            def erklaere(text):
                neu = Text(text, font_size=25, color=th.text).to_edge(DOWN, buff=0.4)
                self.add_fixed_in_frame_mobjects(neu)
                if zeile[0] is not None:
                    self.remove(zeile[0])
                self.play(FadeIn(neu), run_time=0.6)
                zeile[0] = neu

            erklaere("Jede Beobachtung ist ein Punkt (x₁, x₂, y) im Raum.")
            self.play(FadeIn(axes), run_time=0.8)
            punkte = VGroup(*[Dot3D(axes.c2p(*q), color=th.accent, radius=0.07) for q in P])
            self.play(FadeIn(punkte), run_time=1.0)
            erklaere("Die Regressionsebene ŷ = b₀ + b₁x₁ + b₂x₂ liegt möglichst nah an allen Punkten.")
            ebene = Polygon(*[axes.c2p(x, y, b0 + b1 * x + b2 * y) for x, y in ecken],
                            color=th.accent, fill_opacity=0.2, stroke_width=1)
            self.play(FadeIn(ebene), run_time=1.0)
            striche = VGroup(*[DashedLine(axes.c2p(q[0], q[1], q[2]), axes.c2p(q[0], q[1], yh),
                                          color=th.muted, stroke_width=3)
                               for q, yh in zip(P, yhat)])
            erklaere("Die Residuen (gestrichelt) stehen senkrecht: ihre Quadratsumme wird minimal.")
            self.play(Create(striche), run_time=1.4)
            self.begin_ambient_camera_rotation(rate=0.2)
            self.wait(5.0)
            self.stop_ambient_camera_rotation()

    return {"drehzentrum": DrehzentrumScene, "proj_ebene": ProjektionEbeneScene,
            "regr_ebene": RegressionsebeneScene}
