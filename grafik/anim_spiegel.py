#!/usr/bin/env python3
"""
Manim-Szene »spiegel« zu SW 10 (Aufgaben 1 und 5): Projektion P = rrᵀ/rᵀr und
Reflexion R = 2P − I an einer Geraden durch den Ursprung.

Das Gitter wird mit P auf die Gerade gedrückt (ApplyMatrix), die Vektoren x
fallen senkrecht auf ihren Schatten Px; danach klappt R das Gitter über die
Gerade, Rx liegt gleich weit auf der anderen Seite. Auftrag: job_spiegel.
"""

from __future__ import annotations

import importlib

from .anim import AnimationJob, Theme, engine


def job_spiegel(r, xs, reflexion: bool = True, note: str = "", *, theme: Theme | None = None,
                quality: str = "low", fmt: str = "mp4", title: str = "") -> AnimationJob:
    """Auftrag für 'spiegel': Richtung r und Vektoren x (je zwei Einträge); `matrix` = [[Reflexion?]]."""
    val = lambda v: [float(c) for c in (v.values if hasattr(v, "values") else v)]   # noqa: E731
    rv, vs = val(r), [val(x) for x in xs]
    if len(rv) != 2 or not any(rv) or not vs or any(len(v) != 2 for v in vs):
        raise ValueError("In der Ebene: Richtung r ≠ 0 und Vektoren mit zwei Einträgen.")
    return AnimationJob(matrix=[[1.0 if reflexion else 0.0]], vectors=[rv] + vs,
                        vector_labels=["r"] + [f"x_{i + 1}" for i in range(len(vs))],
                        vector_note=note, scene="spiegel", title=title or "Projektion und Reflexion",
                        theme=theme or Theme(), quality=quality, fmt=fmt)


def build_scenes():
    """Szenenklasse erst beim Rendern bauen."""
    import numpy as np

    from .anim_kern import bauen, tief
    mod = importlib.import_module(engine())
    Create, FadeIn, FadeOut, Transform, VGroup, DashedLine, Line = (
        getattr(mod, n) for n in "Create FadeIn FadeOut Transform VGroup DashedLine Line".split())
    Flach, _ = bauen()

    class SpiegelScene(Flach):
        """P und R als Bewegung des Gitters, Px und Rx für jeden Vektor x."""

        def construct(self):
            th, job = self.theme, self.job
            r = np.array(job.vectors[0], dtype=float)
            X = [np.array(v, dtype=float) for v in job.vectors[1:]]
            namen = job.vector_labels[1:]
            refl = job.matrix[0][0] > 0.5
            P = np.outer(r, r) / float(r @ r)
            R = 2 * P - np.eye(2)
            d = r / np.linalg.norm(r)
            self.setze(X + [P @ x for x in X] + [R @ x for x in X] + [d, -d])
            base = self.ebene(0.4)
            frisch = base.copy()
            self.kopf("Projektion und Reflexion", "P = r rᵀ / rᵀr" + ",  R = 2P − I" * refl)
            gerade = Line(self.pt(-20 * d), self.pt(20 * d), color=th.text, stroke_width=4)
            self.add(base)
            self.play(FadeIn(base), Create(gerade), run_time=1.2)
            self.erklaere("Die Gerade g in Richtung r und die Vektoren x.")
            pf = [self.pfeil(x, th.muted) for x in X]
            tg = [self.etikett(n, x, th.muted) for n, x in zip(namen, X)]
            self.play(*[Create(a) for a in pf], *[FadeIn(t) for t in tg], run_time=1.2)
            self.wait(0.6)

            self.erklaere("P: jeder Punkt fällt senkrecht auf die Gerade. Das Gitter wird flach.")
            lote = [DashedLine(self.pt(x), self.pt(P @ x), color=th.muted, stroke_width=3) for x in X]
            schatten = [self.pfeil(P @ x, th.accent) for x in X]
            tp = [self.etikett("P" + tief(n), P @ x, th.accent) for n, x in zip(namen, X)]
            self.play(*[Create(l) for l in lote], run_time=1.0)
            self.play(mod.ApplyMatrix(P, base, about_point=self.o), *[Create(s) for s in schatten],
                      *[FadeIn(t) for t in tp], run_time=2.4)
            self.wait(1.0)
            self.play(Transform(base, frisch.copy()), run_time=1.2)

            if refl:
                self.erklaere("R = 2P − I: gespiegelt wird über die Gerade, Rx liegt gleich weit dahinter.")
                spiegel = [DashedLine(self.pt(x), self.pt(R @ x), color=th.muted, stroke_width=3) for x in X]
                bilder = [self.pfeil(R @ x, th.accent) for x in X]
                tr = [self.etikett("R" + tief(n), R @ x, th.accent) for n, x in zip(namen, X)]
                self.play(*[Create(s) for s in spiegel], run_time=1.0)
                self.play(mod.ApplyMatrix(R, base, about_point=self.o), *[Create(b) for b in bilder],
                          *[FadeIn(t) for t in tr], run_time=2.4)
                self.wait(0.8)
                self.erklaere("Eigenwerte: P hat 1 (auf g) und 0 (senkrecht), R hat 1 und −1.")
            else:
                self.erklaere("Eigenwerte von P: 1 für Vektoren auf g, 0 für Vektoren senkrecht dazu.")
            self.wait(2.5)

    return {"spiegel": SpiegelScene}
