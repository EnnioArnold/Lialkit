#!/usr/bin/env python3
"""
Manim-Szenen »linkomb« (Ebene) und »linkomb_3d« (Raum) zu SW 1, Folie 17:
Linearkombination w = λ₁v₁ + λ₂v₂ + … als Bewegung.

Jeder Vektor wird um sein λ gestreckt, die Pfeile werden Spitze an Fuss
aneinandergelegt, der Pfeil vom Ursprung zur letzten Spitze ist w (Orange).
Zum Schluss die Spanne: alle Linearkombinationen füllen eine Gerade, eine
Ebene oder den Raum. Aufträge baut job_from_linearkombination.
"""

from __future__ import annotations

import importlib

from .anim import AnimationJob, Theme, engine


def job_from_linearkombination(vektoren, koeffizienten, namen=None, note: str = "", *,
                               theme: Theme | None = None, quality: str = "low",
                               fmt: str = "mp4", title: str = "") -> AnimationJob:
    """
    Auftrag für »linkomb« (Vektoren mit 2 Einträgen) bzw. »linkomb_3d« (3 Einträge).

    `vektoren` sind v₁ … vₙ als Zahlenlisten, `koeffizienten` die λᵢ, `namen`
    ihre Namen. Gerechnet wird in der App exakt; hier genügt Gleitkomma.
    """
    rows = [[float(c) for c in (v.values if hasattr(v, "values") else v)] for v in vektoren]
    ks = [float(k) for k in koeffizienten]
    if not rows or len({len(r) for r in rows}) != 1 or len(rows[0]) not in (2, 3):
        raise ValueError("Gezeichnet werden Vektoren der Ebene oder des Raums.")
    if len(ks) != len(rows):
        raise ValueError("Zu jedem Vektor gehört genau ein Koeffizient.")
    namen = list(namen) if namen else [f"v_{i + 1}" for i in range(len(rows))]
    return AnimationJob(
        vectors=rows, matrix=[ks], vector_labels=namen, vector_note=note,
        scene="linkomb" if len(rows[0]) == 2 else "linkomb_3d",
        title=title or "Linearkombination", theme=theme or Theme(),
        quality=quality, fmt=fmt)


def _formel(job) -> str:
    from .anim_kern import summe_text
    return summe_text(job.matrix[0], job.vector_labels)


def build_scenes():
    """Szenenklassen erst beim Rendern bauen."""
    import numpy as np

    from .. import design as D
    from .anim_kern import bauen, koeff, tief, zahl
    mod = importlib.import_module(engine())
    Create, FadeIn, FadeOut, Transform, Line, DashedLine, Polygon, VGroup = (
        getattr(mod, n) for n in "Create FadeIn FadeOut Transform Line DashedLine Polygon VGroup".split())
    Flach, Raum = bauen()
    from .anim import _swiss_text
    Text = _swiss_text(mod.Text)

    def rang(vs):
        return int(np.linalg.matrix_rank(np.array(vs), tol=1e-9)) if len(vs) else 0

    class LinKombScene(Flach):
        """Strecken, aneinanderlegen, Summe, Spanne."""

        def construct(self):
            th, job = self.theme, self.job
            V = [np.array(v[:2], dtype=float) for v in job.vectors]
            K = job.matrix[0]
            namen = job.vector_labels
            teil = [k * v for k, v in zip(K, V)]
            summen = np.cumsum(teil, axis=0)
            fuss = [np.zeros(2)] + list(summen[:-1])
            w = summen[-1]
            self.setze(V + teil + list(summen))
            ebene = self.ebene(0.35)
            self.add(ebene)
            self.kopf("Linearkombination", "w = " + _formel(job))
            self.play(FadeIn(ebene), run_time=0.8)

            self.erklaere("Die Vektoren, jeder von seinem Ursprung aus.")
            orig = [self.pfeil(v, th.muted, breite=5) for v in V]
            tags = [self.etikett(n, v, th.muted) for n, v in zip(namen, V)]
            self.play(*[Create(a) for a in orig], *[FadeIn(t) for t in tags], run_time=1.5)
            self.wait(0.6)

            self.erklaere("Strecken: jeder Vektor wird mit seinem λ multipliziert.")
            skaliert = [o.copy() for o in orig]
            self.add(*skaliert)
            ziele = [self.pfeil(t, th.text) for t in teil]
            neue_tags = [self.etikett(koeff(k, n), t if np.linalg.norm(t) > 1e-9 else v, th.text)
                         for k, n, t, v in zip(K, namen, teil, V)]
            self.play(*[Transform(s, z) for s, z in zip(skaliert, ziele)],
                      *[Transform(a, b) for a, b in zip(tags, neue_tags)], run_time=2.0)
            self.wait(0.6)

            if len(V) > 1:
                self.erklaere("Addieren: die Pfeile Spitze an Fuss aneinanderlegen.")
                for s, f, t, tg, k, n in zip(skaliert, fuss, teil, tags, K, namen):
                    ziel = self.pfeil(t, th.text, start=f)
                    neu = self.etikett(koeff(k, n), t, th.text, start=f)
                    self.play(Transform(s, ziel), Transform(tg, neu), run_time=1.3)
                    self.wait(0.3)
                self.wait(0.3)

            self.erklaere("Das Ergebnis w führt vom Ursprung zur letzten Spitze.")
            erg = self.pfeil(w, th.accent, breite=8)
            tag_w = self.etikett("w", w / 2, th.accent, abstand=0.3, groesse=32)   # mittig, wie ein Etikett am Pfeil
            r = w / max(np.linalg.norm(w), 1e-9)
            tag_w.move_to(self.pt(w / 2) + np.array([r[1], -r[0], 0.0]) * 0.45)
            self.play(Create(erg), FadeIn(tag_w), run_time=1.5)
            self.wait(0.8)

            nzv = [v for v in V if np.linalg.norm(v) > 1e-9]
            r = rang(nzv)
            if r == 2:
                self.erklaere("Spanne: alle Linearkombinationen von " + tief(namen[0]) + " und "
                              + tief(namen[1]) + " füllen die ganze Ebene.")
                a, b = nzv[0], next(v for v in nzv[1:] if abs(nzv[0][0] * v[1] - nzv[0][1] * v[0]) > 1e-9)
                span = self.ebene(0.4, th.accent, 1.6)
                self.play(FadeIn(span), run_time=0.6)
                self.play(mod.ApplyMatrix(np.column_stack([a, b]), span, about_point=self.o),
                          run_time=2.4)
            elif r == 1:
                self.erklaere("Spanne: alle Vektoren liegen auf einer Geraden, mehr geht nicht.")
                d = nzv[0] / np.linalg.norm(nzv[0])
                g = Line(self.pt(-12 * d), self.pt(12 * d), color=th.accent, stroke_width=4)
                self.play(Create(g), run_time=1.5)
            else:
                self.erklaere("Spanne: nur der Nullvektor.")
            self.wait(2.0)

    class LinKomb3DScene(Raum):
        """Wie in der Ebene, im Raum mit Kamerafahrt."""

        def construct(self):
            th, job = self.theme, self.job
            V = self.vecs
            K = job.matrix[0]
            namen = self.names
            teil = [k * v for k, v in zip(K, V)]
            summen = np.cumsum(teil, axis=0)
            fuss = [np.zeros(3)] + list(summen[:-1])
            w = summen[-1]
            self.open_view(extra=list(teil) + list(summen))
            self.kopf("Linearkombination", "w = " + _formel(job))
            self.erklaere("Die Vektoren, jeder von seinem Ursprung aus.")
            for v, n in zip(V, namen):
                a, t = self.arrow(v, th.muted), self.tag(tief(n), v, th.muted)
                self.pin(t)
                self.play(Create(a), FadeIn(t), run_time=0.7)
            self.wait(0.5)

            self.erklaere("Strecken: jeder Vektor wird mit seinem λ multipliziert.")
            skaliert = []
            for k, n, v, tv in zip(K, namen, V, teil):
                a, t = self.arrow(tv, th.text), self.tag(koeff(k, n), tv, th.text)
                self.pin(t)
                skaliert.append(a)
                self.play(Create(a), FadeIn(t), run_time=0.8)
            self.wait(0.5)

            if len(V) > 1:
                self.erklaere("Addieren: die Pfeile Spitze an Fuss aneinanderlegen.")
                for s, f, tv in zip(skaliert, fuss, teil):
                    ziel = self.arrow(tv, th.text, start=f)
                    self.play(Transform(s, ziel), run_time=1.1)

            self.erklaere("Das Ergebnis w führt vom Ursprung zur letzten Spitze.")
            erg, tag_w = self.arrow(w, th.accent), self.tag("w", w, th.accent)
            self.pin(tag_w)
            self.play(Create(erg), FadeIn(tag_w), run_time=1.2)

            nzv = [v for v in V if np.linalg.norm(v) > 1e-9]
            r = rang(nzv)
            if r == 2:
                self.erklaere("Spanne: die Linearkombinationen füllen eine Ebene durch den Ursprung.")
                a = nzv[0]
                b = next(v for v in nzv[1:] if np.linalg.norm(np.cross(a, v)) > 1e-9)
                s = max(1.0, float(np.abs(w).max()) / max(float(np.abs(a).max()), 1e-9))
                ecken = [-s * (a + b), s * (a - b), s * (a + b), s * (b - a)]
                flaeche = Polygon(*[self.point(c) for c in ecken], color=th.accent,
                                  fill_opacity=0.16, stroke_width=1.5)
                self.play(FadeIn(flaeche), run_time=1.2)
            elif r == 1:
                self.erklaere("Spanne: alle Vektoren liegen auf einer Geraden.")
                d = nzv[0] / np.linalg.norm(nzv[0]) * self.span
                self.play(Create(Line(self.point(-d), self.point(d), color=th.accent,
                                      stroke_width=4)), run_time=1.0)
            else:
                self.erklaere("Spanne: drei unabhängige Vektoren erreichen jeden Punkt im Raum.")
            self.turn(5.0)

    return {"linkomb": LinKombScene, "linkomb_3d": LinKomb3DScene}
