#!/usr/bin/env python3
"""
Manim-Szene »regr_gerade« zu SW 8: einfache lineare Regression b = C + D·t.

Eine Gerade wandert von einer schlechten Lage zur besten Gerade; zu jedem Punkt
gehört sein Fehlerquadrat (Seite = |eᵢ|, Fläche = eᵢ²), unten steht SQR = Σeᵢ².
Am Ende die Brücke zur Projektion: bei der besten Geraden steht der Fehler e
senkrecht auf den Spalten von A (Σeᵢ = 0, Σtᵢeᵢ = 0), also e ⟂ C(A).
Auftrag: job_regression.
"""

from __future__ import annotations

import importlib

from .anim import AnimationJob, Theme, engine


def job_regression(punkte, note: str = "", *, theme: Theme | None = None,
                   quality: str = "low", fmt: str = "mp4", title: str = "") -> AnimationJob:
    """
    Auftrag für 'regr_gerade': `punkte` sind Paare (t, b), mindestens zwei mit
    verschiedenem t. `vectors` = Punkte, `matrix` = [[Ĉ, D̂]] (Kleinste Quadrate).
    """
    import numpy as np
    pts = [[float(a), float(b)] for a, b in punkte]
    if len(pts) < 2 or len({p[0] for p in pts}) < 2:
        raise ValueError("Für die Gerade braucht es zwei Punkte mit verschiedenem t.")
    t, b = np.array(pts).T
    D, C = np.polyfit(t, b, 1)
    return AnimationJob(matrix=[[float(C), float(D)]], vectors=pts, vector_note=note,
                        scene="regr_gerade", title=title or "Regressionsgerade",
                        theme=theme or Theme(), quality=quality, fmt=fmt)


def build_scenes():
    """Szenenklasse erst beim Rendern bauen."""
    import math

    import numpy as np

    from .anim import _swiss_text
    from .anim_kern import bauen, zahl
    mod = importlib.import_module(engine())
    Create, FadeIn, VGroup, Axes, Dot, Line, DashedLine, Polygon, ValueTracker, always_redraw = (
        getattr(mod, n) for n in (
            "Create FadeIn VGroup Axes Dot Line DashedLine Polygon ValueTracker always_redraw".split()))
    Text = _swiss_text(mod.Text)
    Flach, _ = bauen()

    def schritt(lo, hi, n=5):
        roh = (hi - lo) / n
        z = 10 ** math.floor(math.log10(roh))
        return next(m * z for m in (1, 2, 2.5, 5, 10) if m * z >= roh)

    class RegressionGeradeScene(Flach):
        """Messpunkte, wandernde Gerade, Fehlerquadrate, Orthogonalität des Fehlers."""

        def construct(self):
            th, job = self.theme, self.job
            P = np.array(job.vectors, dtype=float)
            t, b = P[:, 0], P[:, 1]
            C, D = job.matrix[0]
            pad_t, pad_b = (t.max() - t.min()) * 0.12, (b.max() - b.min() or 1.0) * 0.18
            t0, t1, b0, b1 = t.min() - pad_t, t.max() + pad_t, b.min() - pad_b, b.max() + pad_b
            st, sb = schritt(t0, t1), schritt(b0, b1)
            achsen = Axes(x_range=[t0, t1, st], y_range=[b0, b1, sb], x_length=9.4, y_length=4.2,
                          axis_config=dict(stroke_color=th.muted, stroke_width=2.4,
                                           include_ticks=True, include_tip=False))
            achsen.move_to(np.array([0.5, -0.35, 0.0]))
            sy = 4.2 / (b1 - b0)                       # Bildschirmlänge je Einheit von b
            ticks = VGroup()
            for k in range(int(math.ceil(t0 / st)), int(math.floor(t1 / st)) + 1):
                ticks.add(Text(zahl(k * st), font_size=20, color=th.muted).next_to(
                    achsen.c2p(k * st, b0), mod.DOWN, buff=0.12))
            for k in range(int(math.ceil(b0 / sb)), int(math.floor(b1 / sb)) + 1):
                ticks.add(Text(zahl(k * sb), font_size=20, color=th.muted).next_to(
                    achsen.c2p(t0, k * sb), mod.LEFT, buff=0.12))
            ticks.add(Text("t", font_size=24, color=th.muted).next_to(achsen.c2p(t1, b0), mod.DOWN, buff=0.4))
            ticks.add(Text("b", font_size=24, color=th.muted).next_to(achsen.c2p(t0, b1), mod.UP, buff=0.12))

            self.kopf("Regressionsgerade  b = C + D·t", job.vector_note or "Fehler eᵢ = bᵢ − (C + D·tᵢ)")
            self.erklaere("Messpunkte (tᵢ, bᵢ): keine Gerade geht durch alle.")
            punkte = VGroup(*[Dot(achsen.c2p(x, y), color=th.text, radius=0.09) for x, y in P])
            self.play(Create(achsen), FadeIn(ticks), run_time=1.2)
            self.play(FadeIn(punkte), run_time=1.0)
            self.wait(0.6)

            # Startlage: flach durch den Mittelwert (oder gegenläufig, falls die beste schon flach ist)
            D0 = 0.0 if abs(D) > 0.15 * (b.max() - b.min()) / max(t.max() - t.min(), 1e-9) else \
                -2.0 * (b.max() - b.min()) / max(t.max() - t.min(), 1e-9)
            C0 = float(b.mean() - D0 * t.mean())
            Ct, Dt = ValueTracker(C0), ValueTracker(D0)

            def yhat(x):
                return Ct.get_value() + Dt.get_value() * x

            def gerade():
                return Line(achsen.c2p(t0, yhat(t0)), achsen.c2p(t1, yhat(t1)), color=th.accent,
                            stroke_width=5)

            def fehler():
                g = VGroup()
                for x, y in P:
                    h = yhat(x)
                    s = abs(y - h) * sy
                    if s < 1e-3:
                        continue
                    a, c = achsen.c2p(x, y), achsen.c2p(x, h)
                    g.add(Polygon(a, c, c + np.array([s, 0, 0]), a + np.array([s, 0, 0]),
                                  color=th.accent, fill_opacity=0.2, stroke_width=1.5))
                    g.add(DashedLine(a, c, color=th.muted, stroke_width=2.5))
                return g

            def sqr():
                s = sum((y - yhat(x)) ** 2 for x, y in P)
                return Text(f"SQR = Σ eᵢ² = {zahl(s)}", font_size=28, color=th.accent).to_corner(
                    mod.UP + mod.RIGHT, buff=0.5)

            linie, quadrate, summe = always_redraw(gerade), always_redraw(fehler), always_redraw(sqr)
            self.erklaere("Eine Gerade, und zu jedem Punkt der Fehler eᵢ: Seite eines Quadrats.")
            erste = gerade()
            self.play(Create(erste), run_time=1.0)
            self.remove(erste)
            self.add(linie, quadrate, summe)
            self.wait(1.2)
            self.erklaere("Gesucht ist die Gerade mit der kleinsten Summe der Fehlerquadrate.")
            self.play(Ct.animate.set_value(C), Dt.animate.set_value(D), run_time=5.0)
            self.wait(0.8)

            e = b - (C + D * t)
            self.erklaere(f"Beste Gerade: b = {zahl(C)} + {zahl(D)}·t (Ĉ, D̂ = x̂).".replace("+ −", "− "))
            self.wait(1.6)
            self.erklaere(f"Der Fehler e steht senkrecht auf den Spalten von A: "
                          f"Σeᵢ = {zahl(round(float(e.sum()), 9) + 0.0)}, Σtᵢeᵢ = {zahl(round(float((t * e).sum()), 9) + 0.0)}.")
            self.wait(2.5)

    return {"regr_gerade": RegressionGeradeScene}
