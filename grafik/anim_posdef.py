#!/usr/bin/env python3
"""
Manim-Szene »posdef« zu SW 11 (positiv definit): Ein Einheitsvektor x dreht
sich einmal um den Ursprung, links wandert die Niveaukurve xᵀAx = 1 mit
(Ellipse bei positiv definit, Hyperbel bei indefinit), rechts entsteht der
Graph von Q(x) = xᵀAx über dem Winkel. Q bleibt zwischen λ_min und λ_max;
liegt der ganze Graph über 0, ist A positiv definit. Auftrag: job_posdef.
"""

from __future__ import annotations

import importlib
import math

from .anim import AnimationJob, Theme, engine


def job_posdef(A, *, theme: Theme | None = None, quality: str = "low",
               fmt: str = "mp4", title: str = "") -> AnimationJob:
    """Auftrag für 'posdef': A ist eine symmetrische 2×2-Matrix."""
    rows = [[float(c) for c in r] for r in (A.rows if hasattr(A, "rows") else A)]
    if len(rows) != 2 or any(len(r) != 2 for r in rows):
        raise ValueError("Animiert wird eine 2×2-Matrix.")
    if abs(rows[0][1] - rows[1][0]) > 1e-9:
        raise ValueError("Positive Definitheit gilt für symmetrische Matrizen.")
    return AnimationJob(matrix=rows, scene="posdef", title=title or "Positiv definit",
                        theme=theme or Theme(), quality=quality, fmt=fmt)


def build_scenes():
    """Szenenklasse erst beim Rendern bauen."""
    import numpy as np

    from .anim import _swiss_text
    from .anim_kern import bauen, tex_matrix, zahl
    mod = importlib.import_module(engine())
    Create, FadeIn, VGroup, VMobject, Arrow, Dot, Axes, Circle, DashedLine, ValueTracker, \
        always_redraw, MathTex, Line = (getattr(mod, n) for n in (
            "Create FadeIn VGroup VMobject Arrow Dot Axes Circle DashedLine ValueTracker "
            "always_redraw MathTex Line").split())
    Text = _swiss_text(mod.Text)
    Flach, _ = bauen()

    class PosDefScene(Flach):
        """Rotierender Einheitsvektor: Q(x) = xᵀAx und die Niveaukurve xᵀAx = 1."""

        def construct(self):
            th, job = self.theme, self.job
            A = np.array(job.matrix, dtype=float)
            lam, W = np.linalg.eigh(A)

            def Q(phi):
                x = np.array([math.cos(phi), math.sin(phi)])
                return float(x @ A @ x)

            pos = lam[0] > 1e-12
            ok_halb = lam[0] >= -1e-12
            self.kopf("Positiv definit", "Q(x) = xᵀAx  für einen Einheitsvektor x")
            f = MathTex("A = " + tex_matrix(A), color=th.text, font_size=34)
            f.to_corner(mod.UP + mod.RIGHT, buff=0.5)
            self.play(FadeIn(f), run_time=0.8)

            # links: Gitter, Einheitskreis, Niveaukurve
            u = 1.15
            lo = max(lam[0], 0.18)
            reich = min(1 / math.sqrt(lo), 2.0)
            self.u = min(u, 1.9 / max(reich, 1.0))
            self.o = np.array([-3.5, -0.25, 0.0])
            ebene = self.ebene(0.4, nx=3, ny=2)
            kreis = Circle(radius=self.u, color=th.muted, stroke_width=2.5).move_to(self.o)

            # rechts: Q über dem Winkel
            lo_y, hi_y = min(lam[0], 0) - 0.4 * max(abs(lam).max(), 1), lam[1] + 0.4 * max(abs(lam).max(), 1)
            achsen = Axes(x_range=[0, 2 * math.pi, math.pi / 2], y_range=[lo_y, hi_y, max(1, round((hi_y - lo_y) / 4))],
                          x_length=5.6, y_length=3.4,
                          axis_config=dict(stroke_color=th.muted, stroke_width=2.4,
                                           include_ticks=True, include_tip=False))
            achsen.move_to(np.array([3.1, -0.45, 0.0]))
            null = Line(achsen.c2p(0, 0), achsen.c2p(2 * math.pi, 0), color=th.text, stroke_width=2.5)
            q_name = Text("Q(x)", font_size=24, color=th.muted).next_to(achsen.c2p(0, hi_y), mod.LEFT, buff=0.15)
            w_name = Text("Winkel von x", font_size=22, color=th.muted).next_to(achsen.c2p(math.pi, lo_y), mod.DOWN, buff=0.2)
            null_t = Text("0", font_size=22, color=th.text).next_to(achsen.c2p(0, 0), mod.LEFT, buff=0.15)
            self.erklaere("Ein Einheitsvektor x dreht sich um den Ursprung; wir messen Q(x) = xᵀAx.")
            self.play(FadeIn(ebene), Create(kreis), Create(achsen), Create(null), FadeIn(q_name),
                      FadeIn(w_name), FadeIn(null_t), run_time=1.5)

            t = ValueTracker(1e-3)
            pfeil = always_redraw(lambda: Arrow(
                self.pt((0, 0)), self.pt((math.cos(t.get_value()), math.sin(t.get_value()))),
                buff=0, color=th.text, stroke_width=6))

            def niveau():
                """Niveaukurve x/√Q(x), nur wo Q > 0; Hyperbeläste als getrennte Stücke."""
                g, stueck = VGroup(), []
                for phi in np.linspace(0, t.get_value(), max(2, int(t.get_value() * 40))):
                    q = Q(phi)
                    r = 1 / math.sqrt(q) if q > 1e-9 else None
                    if r is None or r > 2.4:
                        if len(stueck) > 1:
                            m = VMobject(color=th.accent, stroke_width=4)
                            m.set_points_as_corners(stueck)
                            g.add(m)
                        stueck = []
                        continue
                    stueck.append(self.pt((r * math.cos(phi), r * math.sin(phi))))
                if len(stueck) > 1:
                    m = VMobject(color=th.accent, stroke_width=4)
                    m.set_points_as_corners(stueck)
                    g.add(m)
                return g

            kurve = always_redraw(niveau)
            graph = always_redraw(lambda: achsen.plot(
                Q, x_range=[0, max(t.get_value(), 0.02)], color=th.accent, stroke_width=4))
            punkt = always_redraw(lambda: Dot(
                achsen.c2p(t.get_value(), Q(t.get_value())), color=th.accent, radius=0.09))
            self.add(kurve, graph, pfeil, punkt)
            self.erklaere("Orange: die Niveaukurve xᵀAx = 1 links und Q(x) über dem Winkel rechts.")
            self.play(t.animate.set_value(2 * math.pi), run_time=7.0, rate_func=mod.linear)
            self.wait(0.6)

            # Eigenrichtungen und Grenzen von Q
            geraden = VGroup()
            for k in range(2):
                d = W[:, k]
                geraden.add(DashedLine(self.pt(-2.0 * d), self.pt(2.0 * d), color=th.muted, stroke_width=2.5))
            grenzen = VGroup(*[DashedLine(achsen.c2p(0, l), achsen.c2p(2 * math.pi, l),
                                          color=th.muted, stroke_width=2.5) for l in lam])
            namen = VGroup(*[Text(f"λ{'₁₂'[k]} = {zahl(l)}", font_size=22, color=th.text)
                             .next_to(achsen.c2p(2 * math.pi, l), mod.UP if k == 0 else mod.DOWN,
                                      buff=0.08).shift(mod.LEFT * 0.9)
                             for k, l in enumerate(lam[::-1])])
            self.erklaere("Die Eigenrichtungen sind die Extrema: Q läuft zwischen λ₂ und λ₁.")
            self.play(Create(geraden), Create(grenzen), FadeIn(namen), run_time=1.6)
            self.wait(0.8)
            if pos:
                text = "Alle Eigenwerte > 0, Q(x) > 0 für alle x ≠ 0: positiv definit (Ellipse)."
            elif lam[1] < -1e-12:
                text = "Alle Eigenwerte < 0: negativ definit, Q(x) < 0 für alle x ≠ 0."
            elif ok_halb:
                text = "Ein Eigenwert ist 0: nur positiv semidefinit, Q(x) = 0 in einer Richtung."
            elif lam[1] <= 1e-12:
                text = "Ein Eigenwert ist 0, der andere negativ: negativ semidefinit."
            else:
                text = "Q wechselt das Vorzeichen: indefinit (Hyperbel, kein Minimum)."
            self.erklaere(text)
            self.wait(2.5)

    return {"posdef": PosDefScene}
