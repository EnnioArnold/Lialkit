#!/usr/bin/env python3
"""
Räumliche Manim-Szenen zu SW 2 und SW 4 (Engine wie anim.py: manimgx, sonst Manim CE).

    gauss_ebenen  SW 2: die drei Gleichungen erscheinen als Ebenen, danach der
                  Schnittpunkt S, die Schnittgerade oder der Hinweis »keine Lösung«.
    det_volumen   SW 4, Folie 22: der Einheitswürfel (Volumen 1) wird zum Spat aus
                  den Spalten a, b, c; sein Volumen ist |det A|.

Gerendert wird über anim.render(job); die Aufträge bauen job_from_gauss_ebenen
und job_from_determinante. Die Szenen erben von der VectorScene aus anim.py
(Achsen, Kamera, Beschriftung), also gleiche Gestaltung und Tokens.
"""

from __future__ import annotations

from ..rechnen.core import Matrix, fmt
from .anim import AnimationJob, Theme, _build_vector_scenes


#: Achsen reichen weiter als die Ebenen, damit die Ebenen nicht unter die Überschrift ragen.
_RAND = 1.7


def job_from_gauss_ebenen(Ab, *, theme: Theme | None = None, quality: str = "low",
                          fmt_: str = "mp4", title: str = "") -> AnimationJob:
    """
    Auftrag für 'gauss_ebenen'. `matrix` sind die drei Zeilen von (A | b); in
    `vectors` stehen zwei Würfelecken (Zeichenbereich), dann die Lösung: der Punkt S
    oder Punkt und Richtung der Schnittgerade. `vector_labels` sagt, was es ist.
    """
    from .plots_3d import _gleichung, _loesungsmenge_3d

    Ab = Ab if isinstance(Ab, Matrix) else Matrix(Ab, augmented=True)
    if not Ab.augmented or Ab.n != 3:
        raise ValueError("Dafür braucht es (A | b) mit genau drei Unbekannten")
    art, loesung = _loesungsmenge_3d(Ab)
    if art == "unique":
        extra, labels = [loesung], ["S"]
        note = "Schnittpunkt S(" + ", ".join(fmt(v) for v in Ab.analyze()["vector"].values) + ")"
    elif art == "infinite" and len(loesung[1]) == 1:
        extra, labels = [loesung[0], loesung[1][0]], ["p", "u"]
        note = "Schnittgerade: unendlich viele Lösungen"
    else:
        extra, labels = [], []
        note = ("keine Lösung: kein gemeinsamer Punkt" if art == "none"
                else "unendlich viele Lösungen: die Ebenen fallen zusammen")
    mitte = extra[0] if extra else [0.0] * 3
    s = max(4.0, max(abs(c) for c in mitte) + 3.0)
    return AnimationJob(
        matrix=[[float(x) for x in r] for r in Ab.rows],
        vectors=[[-_RAND * s] * 3, [_RAND * s] * 3] + [list(map(float, v)) for v in extra],
        vector_labels=["", ""] + labels,
        vector_note=note + " · " + " · ".join(_gleichung(r[:3], r[3]) for r in Ab.rows),
        scene="gauss_ebenen", title=title or "Gauss: drei Ebenen",
        theme=theme or Theme(), quality=quality, fmt=fmt_)


def job_from_determinante(A, *, theme: Theme | None = None, quality: str = "low",
                          fmt_: str = "mp4", title: str = "") -> AnimationJob:
    """Auftrag für 'det_volumen': die Spalten a, b, c von A (3×3) als Vektoren."""
    from ..rechnen.determinant import det

    A = A if isinstance(A, Matrix) else Matrix(A)
    if A.shape != (3, 3):
        raise ValueError("Das Spatvolumen gibt es für 3×3-Matrizen")
    wert = det(A).value
    return AnimationJob(
        vectors=[[float(x) for x in A.column(j).values] for j in range(3)],
        vector_labels=["a", "b", "c"],
        vector_note=f"det(A) = {fmt(wert)}  →  Volumen |det A| = {fmt(abs(wert))}",
        scene="det_volumen", title=title or "Determinante als Volumen",
        theme=theme or Theme(), quality=quality, fmt=fmt_)


def build_scenes():
    """Szenenklassen bauen (erst hier wird die Engine importiert)."""
    import importlib

    import numpy as np

    from .anim import engine
    from .plots_3d import _FLAECHEN, _ebene_im_wuerfel

    mod = importlib.import_module(engine())
    FadeIn, Create, Transform, Polygon, VGroup = (
        getattr(mod, n) for n in "FadeIn Create Transform Polygon VGroup".split())
    from .anim_kern import bauen
    VectorScene = bauen()[1]            # Raum: VectorScene mit Erklärzeile unten
    farben = ["#5b8fc4", "#8a72c8", "#3fa58a"]       # wie plots_3d.EBENEN_FARBEN

    class GaussEbenenScene(VectorScene):
        """Drei Ebenen nacheinander, dann ihr gemeinsamer Schnitt."""

        def construct(self):
            job = self.job
            lo, hi = self.vecs[0][0] / _RAND, self.vecs[1][0] / _RAND
            self.open_view(zoom=0.95)
            self.kopf("Gauss: jede Gleichung ist eine Ebene", job.vector_note.split(" · ")[0])
            self.erklaere("Jede Zeile von (A | b) ist eine Ebene ax + by + cz = d.")
            for i, zeile in enumerate(job.matrix):
                n, d = zeile[:3], zeile[3]
                ecken = _ebene_im_wuerfel(n, d, lo, hi) if any(n) else []
                if len(ecken) < 3:
                    continue
                ebene = Polygon(*[self.point(np.array(p)) for p in ecken], color=farben[i],
                                fill_opacity=0.25, stroke_width=1.5)
                self.play(FadeIn(ebene), run_time=0.9)
            labels = job.vector_labels[2:]
            self.erklaere("Die Lösungen des Systems liegen in allen drei Ebenen zugleich." if labels
                          else "Die drei Ebenen haben keinen gemeinsamen Punkt.")
            if labels == ["S"]:
                S = self.vecs[2]
                punkt = mod.Dot(self.point(S), color=self.theme.text, radius=0.09)
                tag = self.tag("S", S, self.theme.text)
                self.pin(tag)
                self.play(FadeIn(punkt), FadeIn(tag), run_time=0.8)
            elif labels == ["p", "u"]:
                p, u = self.vecs[2], self.vecs[3]
                u = u / max(np.linalg.norm(u), 1e-9)
                pts = [p + t * u for t in np.linspace(-3 * hi, 3 * hi, 400)]
                pts = [q for q in pts if np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9)]
                if len(pts) > 1:
                    gerade = mod.Line(self.point(pts[0]), self.point(pts[-1]),
                                      color=self.theme.text, stroke_width=6)
                    self.play(Create(gerade), run_time=1.0)
            self.turn(5.0)

    class DetVolumenScene(VectorScene):
        """Einheitswürfel → Spat aus a, b, c; Volumen 1 → |det A|."""

        def koerper(self, M, farbe, deck):
            ecken = [M @ np.array(e, dtype=float)
                     for e in ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
                               (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1))]
            return VGroup(*[Polygon(*[self.point(ecken[i]) for i in f], color=farbe,
                                    fill_opacity=deck, stroke_width=2) for f in _FLAECHEN])

        def construct(self):
            a, b, c = self.vecs[:3]
            M = np.column_stack([a, b, c])
            self.open_view(extra=[a + b, a + c, b + c, a + b + c, np.ones(3)], zoom=1.0)
            self.kopf("Determinante als Volumen", self.job.vector_note)
            self.erklaere("Der Einheitswürfel hat das Volumen 1.")
            wuerfel = self.koerper(np.eye(3), self.theme.muted, 0.06)
            self.play(FadeIn(wuerfel), run_time=1.0)
            self.wait(0.6)
            self.erklaere("Die Spalten a, b, c von A sind die Bilder von e₁, e₂, e₃.")
            self.show_vectors(3)
            self.erklaere("A formt den Würfel zum Spat; sein Volumen ist |det A|.")
            spat = self.koerper(M, self.theme.accent, 0.1)
            self.play(Transform(wuerfel, spat), run_time=2.8)
            self.turn(5.0)

    return {"gauss_ebenen": GaussEbenenScene, "det_volumen": DetVolumenScene}

