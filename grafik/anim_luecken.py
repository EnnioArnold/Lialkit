#!/usr/bin/env python3
"""
Szenen für die Rechnungen, die bisher keinen Film hatten:

norm         Länge |a| über Pythagoras, Normieren auf den Einheitskreis (SW 1)
f_wuerfel    das F wandert vom Boden auf die fünf anderen Würfelseiten (SW 7, A8)
charpoly     p(λ) = det(A − λI): Nullstellen sind die Eigenwerte (SW 10)
markov       xₖ₊₁ = A·xₖ als Balken, die sich auf den stationären Vektor einpendeln (SW 11)
produkt3     C = A·B auf drei Arten: Zeile·Spalte, Spaltenkombination, Summe von Rang-1 (SW 11)
kompression  Speicher (m + 1 + n)·k statt m·n bei der Rang-k-Näherung (SW 12)
"""

from __future__ import annotations

import importlib
import math

from .anim import AnimationJob, Theme, engine


def _rows(M):
    return [[float(c) for c in r] for r in (M.rows if hasattr(M, "rows") else M)]


def _vals(v):
    return [float(c) for c in (v.values if hasattr(v, "values") else v)]


def _job(scene, title, *, theme, quality, fmt="mp4", **kw) -> AnimationJob:
    return AnimationJob(scene=scene, title=title, theme=theme or Theme(), quality=quality, fmt=fmt, **kw)


# --------------------------------------------------------------------------
# Aufträge
# --------------------------------------------------------------------------

def job_norm(a, normieren: bool = False, note: str = "", *, theme: Theme | None = None,
             quality: str = "low") -> AnimationJob:
    """Auftrag für 'norm': a mit zwei Einträgen (im Raum zeigt die App die Linearkombination)."""
    v = _vals(a)
    if len(v) != 2:
        raise ValueError("Die Längen-Szene zeigt Vektoren der Ebene.")
    if normieren and not any(v):
        raise ValueError("Den Nullvektor kann man nicht normieren.")
    return _job("norm", "Normieren" if normieren else "Länge eines Vektors", theme=theme, quality=quality,
                vectors=[v], targets=[int(normieren)], vector_note=note)


#: Drehachse und Winkel je Würfelseite wie in rechnen.homogen_3d (Boden ohne Drehung).
def job_f_wuerfel(seiten, kante, *, theme: Theme | None = None, quality: str = "low") -> AnimationJob:
    """Auftrag für 'f_wuerfel': `seiten` aus f_wuerfel() (Name, M 4×4, Bildpunkte 3×n)."""
    boden = list(zip(*_rows(seiten[0][2])))
    k = float(kante)
    if k <= 0:
        raise ValueError("Die Kante muss positiv sein.")
    return _job("f_wuerfel", "Das F auf dem Würfel", theme=theme, quality=quality,
                vectors=[list(p) for p in boden] + [[k, k, k]],
                matrix=[[c for r in _rows(M)[:3] for c in r[:3]] for _, M, _ in seiten[1:]],
                vector_labels=[n for n, _, _ in seiten[1:]],
                vector_note=f"Kante {k:g}, Drehungen um den Mittelpunkt c = ({k / 2:g}, {k / 2:g}, {k / 2:g})")


def job_charpoly(A, koeffizienten, tex: str, *, theme: Theme | None = None, quality: str = "low") -> AnimationJob:
    """Auftrag für 'charpoly': A (n×n, n ≤ 4), Koeffizienten von p(λ), höchster Grad zuerst."""
    rows = _rows(A)
    if len(rows) > 4:
        raise ValueError("Gezeichnet wird p(λ) für Matrizen bis 4×4.")
    return _job("charpoly", "Charakteristisches Polynom", theme=theme, quality=quality,
                matrix=rows, vectors=[[float(c) for c in koeffizienten]], vector_labels=[tex])


def job_markov(A, iterationen, stationaer, *, theme: Theme | None = None, quality: str = "low") -> AnimationJob:
    """Auftrag für 'markov': die ersten Iterierten xₖ (höchstens 13) und der stationäre Vektor."""
    xs = [_vals(x) for x in iterationen][:13]
    n = len(xs[0])
    if n > 8:
        raise ValueError("Gezeichnet werden höchstens acht Zustände.")
    return _job("markov", "Markov-Kette", theme=theme, quality=quality,
                matrix=_rows(A), vectors=xs + [_vals(stationaer)])


def job_produkt3(A, B, *, theme: Theme | None = None, quality: str = "low", zahl=str) -> AnimationJob:
    """Auftrag für 'produkt3': A (m×p), B (p×n) mit m, p, n ≤ 4; die Einträge als Text."""
    A, B = (M if hasattr(M, "rows") else M for M in (A, B))
    ra, rb = list(A.rows), list(B.rows)
    m, p, n = len(ra), len(rb), len(rb[0])
    if len(ra[0]) != p:
        raise ValueError("A·B braucht so viele Spalten in A wie Zeilen in B.")
    if max(m, p, n) > 4:
        raise ValueError("Animiert werden Matrizen bis 4×4.")
    C = [[sum(ra[i][k] * rb[k][j] for k in range(p)) for j in range(n)] for i in range(m)]
    txt = lambda M: [[zahl(c) for c in r] for r in M]        # noqa: E731
    return _job("produkt3", "Matrixprodukt auf drei Arten", theme=theme, quality=quality,
                frames=[txt(ra), txt(rb), txt(C)], captions=["A", "B", "C"], reasons=["", "", ""])


def job_kompression(m: int, n: int, ks, *, theme: Theme | None = None, quality: str = "low") -> AnimationJob:
    """Auftrag für 'kompression': Bildgrösse m×n, die Ränge k in Zeichenreihenfolge."""
    ks = [int(k) for k in ks if 0 < int(k) <= min(m, n)][:6]
    if not ks:
        raise ValueError(f"k muss zwischen 1 und min(m, n) = {min(m, n)} liegen.")
    return _job("kompression", "Bildkompression mit der SVD", theme=theme, quality=quality,
                targets=[int(m), int(n), *ks])


# --------------------------------------------------------------------------
# Szenen
# --------------------------------------------------------------------------

def build_scenes():
    """Szenenklassen erst beim Rendern bauen."""
    import numpy as np

    from .anim import _swiss_text
    from .anim_kern import bauen, tex_matrix, zahl
    mod = importlib.import_module(engine())
    g = lambda names: [getattr(mod, n) for n in names.split()]          # noqa: E731
    (Create, FadeIn, FadeOut, Transform, ReplacementTransform, VGroup, Line, DashedLine, Dot, Circle,
     Arrow, Polygon, Rectangle, MathTex, Axes, SurroundingRectangle, Write, UpdateFromAlphaFunc,
     Indicate) = g("Create FadeIn FadeOut Transform ReplacementTransform VGroup Line DashedLine Dot "
                   "Circle Arrow Polygon Rectangle MathTex Axes SurroundingRectangle Write "
                   "UpdateFromAlphaFunc Indicate")
    UP, DOWN, LEFT, RIGHT = mod.UP, mod.DOWN, mod.LEFT, mod.RIGHT
    Text = _swiss_text(mod.Text)
    Flach, Raum = bauen()
    SUB = "₀₁₂₃₄₅₆₇₈₉"
    sub = lambda k: "".join(SUB[int(d)] for d in str(k))               # noqa: E731

    def passe(m, breit):
        if m.width > breit:
            m.scale(breit / m.width)
        return m

    # ------------------------------------------------------------------
    class NormScene(Flach):
        """a, seine Komponenten als rechtwinkliges Dreieck; beim Normieren auf Länge 1 gestaucht."""

        def construct(self):
            th, job = self.theme, self.job
            a = np.array(job.vectors[0], dtype=float)
            normieren = bool(job.targets and job.targets[0])
            L = float(np.linalg.norm(a))
            self.setze([a, -a / max(L, 1e-9), a / max(L, 1e-9) * 1.2] if normieren else [a])
            self.add(self.ebene(0.35))
            self.kopf("Normieren  a⁰ = a / |a|" if normieren else "Länge  |a| = √(a₁² + a₂²)",
                      job.vector_note)
            pfeil, tag = self.pfeil(a, th.text), self.etikett("a", a, th.text)
            self.erklaere(f"a = ({zahl(a[0])}, {zahl(a[1])})")
            self.play(Create(pfeil), FadeIn(tag), run_time=1.2)
            h = DashedLine(self.pt((0, 0)), self.pt((a[0], 0)), color=th.accent, stroke_width=3)
            v = DashedLine(self.pt((a[0], 0)), self.pt(a), color=th.accent, stroke_width=3)
            t1 = Text(f"a₁ = {zahl(a[0])}", font_size=24, color=th.accent).next_to(h, DOWN if a[1] >= 0 else UP,
                                                                                buff=0.15)
            t2 = Text(f"a₂ = {zahl(a[1])}", font_size=24, color=th.accent).next_to(v, RIGHT if a[0] >= 0 else LEFT,
                                                                                buff=0.15)
            self.erklaere("Die Komponenten bilden ein rechtwinkliges Dreieck mit a als Hypotenuse.")
            self.play(Create(h), Create(v), FadeIn(t1), FadeIn(t2), run_time=1.4)
            formel = Text(f"|a| = √({zahl(a[0])}² + {zahl(a[1])}²) = {zahl(L)}", font_size=30, color=th.text)
            formel.to_corner(UP + RIGHT, buff=0.6)
            self.erklaere("Pythagoras: die Länge ist die Wurzel aus der Summe der Quadrate.")
            self.play(Write(formel), run_time=1.2)
            self.wait(0.8)
            if normieren:
                kreis = Circle(radius=self.u, color=th.muted, stroke_width=2.5).move_to(self.pt((0, 0)))
                self.erklaere("Der Einheitskreis: alle Vektoren der Länge 1.")
                self.play(Create(kreis), FadeOut(h), FadeOut(v), FadeOut(t1), FadeOut(t2), run_time=1.2)
                e = a / L
                ziel, ztag = self.pfeil(e, th.accent), self.etikett("a⁰", e, th.accent)
                self.erklaere(f"Durch |a| = {zahl(L)} teilen: gleiche Richtung, Länge 1.")
                self.play(Transform(pfeil, ziel), Transform(tag, ztag), run_time=1.8)
                erg = Text(f"a⁰ = ({zahl(e[0])}, {zahl(e[1])})", font_size=28, color=th.accent)
                erg.next_to(formel, DOWN, aligned_edge=LEFT, buff=0.3)
                self.play(Write(erg), run_time=1.0)
                self.erklaere("Die Spitze von a⁰ liegt auf dem Einheitskreis.")
            else:
                self.play(Indicate(pfeil, color=th.accent), run_time=1.2)
                self.erklaere(f"|a| = {zahl(L)}")
            self.wait(2.0)

    # ------------------------------------------------------------------
    class FWuerfelScene(Raum):
        """Würfel als Drahtmodell, das F am Boden; jede Kopie dreht sich um den Mittelpunkt auf ihre Seite."""

        def construct(self):
            th, job = self.theme, self.job
            k = float(job.vectors[-1][0])
            boden = [np.array(p, dtype=float) for p in job.vectors[:-1]]
            c = np.full(3, k / 2)
            self.open_view(extra=[np.full(3, k)])
            self.kopf("Das F auf allen Würfelseiten", job.vector_note)
            ecken = [np.array(e, dtype=float) * k for e in
                     ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))]
            kanten = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
            wuerfel = VGroup(*[Line(self.point(ecken[i]), self.point(ecken[j]), color=th.muted, stroke_width=2)
                               for i, j in kanten])

            def f_bild(R):
                pts = [c + R @ (p - c) for p in boden]
                return Polygon(*[self.point(p) for p in pts], color=th.accent, fill_opacity=0.35,
                               stroke_width=2.5)

            self.erklaere("Der Würfel und das F am Boden (z = 0).")
            start = Polygon(*[self.point(p) for p in boden], color=th.text, fill_opacity=0.3, stroke_width=2.5)
            self.play(Create(wuerfel), FadeIn(start), run_time=1.6)
            self.begin_ambient_camera_rotation(rate=0.1)
            for name, M in zip(job.vector_labels, job.matrix):
                R = np.array(M, dtype=float).reshape(3, 3)
                w, V = np.linalg.eig(R)
                achse = np.real(V[:, int(np.argmin(np.abs(w - 1)))])
                winkel = math.atan2(float(np.dot(achse, [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                                                         R[1, 0] - R[0, 1]])) / 2, (np.trace(R) - 1) / 2)
                K = np.array([[0, -achse[2], achse[1]], [achse[2], 0, -achse[0]], [-achse[1], achse[0], 0]])

                def dreh(t, K=K, winkel=winkel):
                    return np.eye(3) + math.sin(t * winkel) * K + (1 - math.cos(t * winkel)) * (K @ K)

                assert np.allclose(dreh(1.0), R, atol=1e-6), name
                kopie = f_bild(np.eye(3))
                self.add(kopie)
                self.erklaere(f"{name}: M = T(c)·Rot·T(−c), Drehung um {abs(math.degrees(winkel)):.0f}°.")
                self.play(UpdateFromAlphaFunc(kopie, lambda m, a, d=dreh: m.become(f_bild(d(a)))),
                          run_time=1.8)
            self.stop_ambient_camera_rotation()
            self.erklaere("Alle sechs Seiten tragen das F; jede Lage ist eine Drehung des Bodens um c.")
            self.turn(4.0)

    # ------------------------------------------------------------------
    class CharPolyScene(Flach):
        """Graph von p(λ); ein Punkt fährt entlang, die Nullstellen werden als Eigenwerte markiert."""

        def construct(self):
            th, job = self.theme, self.job
            A = np.array(job.matrix, dtype=float)
            co = np.array(job.vectors[0], dtype=float)
            p = np.poly1d(co)
            wurzeln = np.roots(co)
            reell = sorted(float(r.real) for r in wurzeln if abs(r.imag) < 1e-7)
            mitte = np.mean(reell) if reell else -co[1] / co[0] / max(len(co) - 1, 1)
            weite = max((max(reell) - min(reell)) if len(reell) > 1 else 0, 2.0) * 0.8 + 1.0
            lo, hi = mitte - weite, mitte + weite
            ys = p(np.linspace(lo, hi, 400))
            ylo, yhi = float(min(ys.min(), -1)), float(max(ys.max(), 1))
            pad = 0.1 * (yhi - ylo)
            sx, sy = max(1, round((hi - lo) / 6)), max(1, round((yhi - ylo) / 5))
            ax = Axes(x_range=[lo, hi, sx], y_range=[ylo - pad, yhi + pad, sy],
                      x_length=7.6, y_length=4.6, tips=False,
                      axis_config=dict(stroke_color=th.muted, stroke_width=2))
            ax.to_edge(LEFT, buff=0.6).shift(DOWN * 0.3)
            # Zahlen an den Achsen selbst setzen (die eingebauten erben die Farbe nicht)
            for x in np.arange(math.ceil(lo / sx) * sx, hi + 1e-9, sx):
                if abs(x) > 1e-9:
                    ax.add(Text(zahl(x), font_size=18, color=th.muted).next_to(ax.c2p(x, 0), DOWN, buff=0.12))
            for y in np.arange(math.ceil((ylo - pad) / sy) * sy, yhi + pad + 1e-9, sy):
                if abs(y) > 1e-9:
                    ax.add(Text(zahl(y), font_size=18, color=th.muted).next_to(ax.c2p(lo, y), LEFT, buff=0.12))
            ax.add(Text("λ", font_size=24, color=th.muted).next_to(ax.c2p(hi, 0), UP + LEFT, buff=0.1))
            self.kopf("Charakteristisches Polynom", "p(λ) = det(A − λI)")
            mt = MathTex("A = " + tex_matrix(A), color=th.text, font_size=32)
            pt = MathTex(r"p(\lambda) = " + job.vector_labels[0], color=th.accent, font_size=32)
            info = VGroup(mt, pt).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
            passe(info, 4.6).to_corner(UP + RIGHT, buff=0.6).shift(DOWN * 0.5)
            self.play(FadeIn(ax), FadeIn(mt), run_time=1.2)
            self.erklaere("Für jedes λ ist det(A − λI) eine Zahl: so entsteht das Polynom p(λ).")
            kurve = ax.plot(lambda x: float(p(x)), x_range=[lo, hi], color=th.text, stroke_width=4)
            self.play(Create(kurve), Write(pt), run_time=2.0)
            self.erklaere("Wo p(λ) = 0 ist, ist A − λI singulär: dort liegen die Eigenwerte.")
            marken = VGroup()
            for i, r in enumerate(reell):
                d = Dot(ax.c2p(r, 0), color=th.accent, radius=0.09)
                t = Text(f"λ{sub(i + 1)} = {zahl(r)}", font_size=26, color=th.accent)
                t.next_to(marken[-1] if len(marken) else info, DOWN, aligned_edge=LEFT, buff=0.3)
                marken.add(d, t)
                self.play(FadeIn(d, scale=1.6), FadeIn(t), run_time=0.9)
            if not reell:
                self.erklaere("p(λ) hat keine reelle Nullstelle: die Eigenwerte sind komplex.")
            else:
                spur, det = float(np.trace(A)), float(np.linalg.det(A))
                self.erklaere(f"Kontrolle: Σλ = Spur A = {zahl(spur)},  Πλ = det A = {zahl(det)}."
                              if len(reell) == len(co) - 1 else
                              "Die übrigen Nullstellen von p(λ) sind komplex.")
            self.wait(2.5)

    # ------------------------------------------------------------------
    class MarkovScene(Flach):
        """Balken der Zustände; jeder Schritt xₖ₊₁ = A·xₖ verschiebt sie zum stationären Vektor."""

        def construct(self):
            th, job = self.theme, self.job
            xs = [np.array(x, dtype=float) for x in job.vectors]
            stat, xs = xs[-1], xs[:-1]
            n = len(stat)
            H, B = 4.0, min(1.1, 7.0 / n)
            x0 = -n * B * 0.75 - 1.0
            basis = DOWN * 2.3

            def balken(x, farbe):
                gr = VGroup()
                for i, v in enumerate(x):
                    h = max(float(v) * H, 0.001)
                    r = Rectangle(width=B * 0.9, height=h, color=farbe, fill_opacity=0.75, stroke_width=1.5)
                    r.move_to(basis + RIGHT * (x0 + i * B * 1.5) + UP * h / 2)
                    gr.add(r)
                return gr

            self.kopf("Markov-Kette  xₖ₊₁ = A·xₖ", "Spalten von A summieren zu 1")
            achse = Line(basis + RIGHT * (x0 - B), basis + RIGHT * (x0 + n * B * 1.5), color=th.muted,
                         stroke_width=2)
            namen = VGroup(*[Text(str(i + 1), font_size=24, color=th.muted).move_to(
                basis + RIGHT * (x0 + i * B * 1.5) + DOWN * 0.3) for i in range(n)])
            ziel = VGroup(*[DashedLine(basis + RIGHT * (x0 + i * B * 1.5 - B * 0.55) + UP * stat[i] * H,
                                       basis + RIGHT * (x0 + i * B * 1.5 + B * 0.55) + UP * stat[i] * H,
                                       color=th.accent, stroke_width=3) for i in range(n)])
            mt = passe(MathTex("A = " + tex_matrix(job.matrix), color=th.text, font_size=28), 4.4)
            mt.to_corner(UP + RIGHT, buff=0.5).shift(DOWN * 0.4)
            bars = balken(xs[0], th.text)
            k_txt = Text("k = 0", font_size=28, color=th.text).next_to(mt, DOWN, aligned_edge=LEFT, buff=0.4)
            self.play(Create(achse), FadeIn(namen), FadeIn(mt), FadeIn(bars), FadeIn(k_txt), run_time=1.4)
            self.erklaere("Start x₀: die Anteile der Zustände als Balken.")
            self.wait(0.6)
            for k, x in enumerate(xs[1:], 1):
                if k == 1:
                    self.erklaere("Jeder Schritt verteilt die Anteile nach den Spalten von A um.")
                neu_k = Text(f"k = {k}", font_size=28, color=th.text).move_to(k_txt, aligned_edge=LEFT)
                self.play(Transform(bars, balken(x, th.text)), Transform(k_txt, neu_k),
                          run_time=0.9 if k < 4 else 0.5)
            self.erklaere("Gestrichelt: der stationäre Vektor, Lösung von (A − I)x = 0 mit Summe 1.")
            self.play(Create(ziel), run_time=1.2)
            self.play(Transform(bars, balken(stat, th.accent)), run_time=1.2)
            werte = Text("x∞ = (" + ", ".join(zahl(v) for v in stat) + ")", font_size=24, color=th.accent)
            passe(werte, 6.0).next_to(ziel, UP, buff=0.35)
            self.play(Write(werte), run_time=1.0)
            self.erklaere("x∞ ist Eigenvektor zum Eigenwert 1: A·x∞ = x∞.")
            self.wait(2.2)

    # ------------------------------------------------------------------
    def gitter(M, farbe, zelle=0.85):
        """Matrix als Raster aus Text mit Klammern; .e[i][j] sind die Einträge."""
        m, n = len(M), len(M[0])
        e = [[Text(str(M[i][j]), font_size=26, color=farbe) for j in range(n)] for i in range(m)]
        for i in range(m):
            for j in range(n):
                passe(e[i][j], zelle * 0.92)
                e[i][j].move_to(RIGHT * j * zelle + DOWN * i * 0.55)
        inhalt = VGroup(*[x for r in e for x in r])
        l, r = inhalt.get_left()[0] - 0.15, inhalt.get_right()[0] + 0.15
        o, u = inhalt.get_top()[1] + 0.12, inhalt.get_bottom()[1] - 0.12
        kl = VGroup(Line([l, o, 0], [l, u, 0]), Line([l, o, 0], [l + 0.12, o, 0]), Line([l, u, 0], [l + 0.12, u, 0]),
                    Line([r, o, 0], [r, u, 0]), Line([r, o, 0], [r - 0.12, o, 0]), Line([r, u, 0], [r - 0.12, u, 0]))
        kl.set_stroke(farbe, 2)
        gr = VGroup(inhalt, kl)
        gr.e = e
        return gr

    def zeile(G, i):
        return VGroup(*G.e[i])

    def spalte(G, j):
        return VGroup(*[r[j] for r in G.e])

    class Produkt3Scene(Flach):
        """C = A·B: erst Eintrag für Eintrag, dann Spalte für Spalte, dann als Summe von Rang-1-Matrizen."""

        def construct(self):
            th, job = self.theme, self.job
            Atxt, Btxt, Ctxt = job.frames
            m, p, n = len(Atxt), len(Btxt), len(Btxt[0])
            A, B = gitter(Atxt, th.text), gitter(Btxt, th.text)
            C = gitter(Ctxt, th.accent)
            mal, gleich = Text("·", font_size=64, color=th.text), Text("=", font_size=36, color=th.text)
            reihe = VGroup(A, mal, B, gleich, C).arrange(RIGHT, buff=0.45)
            reihe.scale(min(10.5 / reihe.width, 4.2 / reihe.height, 1.7)).move_to(UP * 0.2)
            # Platzhalter an den Stellen von C; sie werden Eintrag für Eintrag ersetzt
            leer = VGroup()
            leer.e = [[Text("·", font_size=30, color=th.muted).move_to(C.e[i][j]) for j in range(n)]
                      for i in range(m)]
            leer.add(*[x for r in leer.e for x in r])
            self.kopf("Matrixprodukt auf drei Arten", f"A ist {m}×{p}, B ist {p}×{n}")
            self.play(FadeIn(VGroup(A, mal, B, gleich, C[1], leer)), run_time=1.2)

            # (0) Zeile mal Spalte
            self.erklaere("Art 1: cᵢⱼ = Zeile i von A mal Spalte j von B.")
            paare = [(i, j) for i in range(m) for j in range(n)]
            for t, (i, j) in enumerate(paare):
                ra = SurroundingRectangle(zeile(A, i), color=th.accent, buff=0.08)
                rb = SurroundingRectangle(spalte(B, j), color=th.accent, buff=0.08)
                schnell = t >= 2
                self.play(Create(ra), Create(rb), run_time=0.3 if schnell else 0.7)
                self.play(ReplacementTransform(leer.e[i][j], C.e[i][j]), run_time=0.3 if schnell else 0.7)
                self.play(FadeOut(ra), FadeOut(rb), run_time=0.2 if schnell else 0.4)
            self.wait(0.6)

            # (1) Spalten
            self.erklaere("Art 2: Spalte j von C = A · Spalte j von B, eine Kombination der Spalten von A.")
            for j in range(n):
                rb = SurroundingRectangle(spalte(B, j), color=th.good if hasattr(th, "good") else th.accent,
                                          buff=0.08)
                rc = SurroundingRectangle(spalte(C, j), color=rb.get_color(), buff=0.08)
                self.play(Create(rb), Create(rc), run_time=0.6)
                self.play(FadeOut(rb), FadeOut(rc), run_time=0.4)

            # (2) Rang-1-Summe
            self.erklaere("Art 3: C = Σ (Spalte k von A)·(Zeile k von B), eine Summe von Rang-1-Matrizen.")
            for k in range(p):
                ra = SurroundingRectangle(spalte(A, k), color=th.accent, buff=0.08)
                rb = SurroundingRectangle(zeile(B, k), color=th.accent, buff=0.08)
                t = Text(f"a{sub(k + 1)}·b{sub(k + 1)}ᵀ", font_size=26, color=th.accent)
                t.next_to(reihe, DOWN, buff=0.5)
                self.play(Create(ra), Create(rb), FadeIn(t), run_time=0.7)
                self.play(FadeOut(ra), FadeOut(rb), FadeOut(t), run_time=0.4)
            self.play(Indicate(C, color=th.accent), run_time=1.2)
            self.erklaere("Alle drei Wege geben dasselbe C = A·B.")
            self.wait(2.0)

    # ------------------------------------------------------------------
    class KompressionScene(Flach):
        """Bild m×n gegen die Streifen u₁…uₖ, σ₁…σₖ, v₁…vₖ der Rang-k-Näherung."""

        def construct(self):
            th, job = self.theme, self.job
            m, n, ks = job.targets[0], job.targets[1], job.targets[2:]
            s = min(4.2 / m, 5.0 / n)
            bild = Rectangle(width=n * s, height=m * s, color=th.text, fill_opacity=0.15, stroke_width=2)
            bild.to_edge(LEFT, buff=0.8).shift(DOWN * 0.4)
            bt = Text(f"Bild {m}×{n}: {m * n} Werte", font_size=24, color=th.text).next_to(bild, DOWN, buff=0.25)
            self.kopf("Bildkompression mit der SVD", "A ≈ σ₁u₁v₁ᵀ + … + σₖuₖvₖᵀ")
            self.play(FadeIn(bild), FadeIn(bt), run_time=1.2)
            self.erklaere("Ein Graustufenbild ist eine m×n-Matrix: m·n Zahlen.")
            ursprung = bild.get_corner(UP + RIGHT) + RIGHT * 1.2

            def streifen(k):
                U = Rectangle(width=k * s, height=m * s, color=th.accent, fill_opacity=0.45, stroke_width=1.5)
                U.move_to(ursprung, aligned_edge=UP + LEFT)
                S = VGroup(*[Dot(radius=0.05, color=th.accent) for _ in range(min(k, 30))])
                S.arrange(RIGHT, buff=0.04).next_to(U, RIGHT, buff=0.3).align_to(U, UP)
                V = Rectangle(width=n * s, height=k * s, color=th.accent, fill_opacity=0.45, stroke_width=1.5)
                V.next_to(S, DOWN, buff=0.2, aligned_edge=LEFT)
                return VGroup(U, S, V)

            def zeile_text(k):
                tot = (m + 1 + n) * k
                return Text(f"k = {k}:  ({m} + 1 + {n})·{k} = {tot} Werte  ({100 * tot / (m * n):.0f} %)",
                            font_size=24, color=th.accent if tot < m * n else th.text)

            cur = streifen(ks[0])
            txt = zeile_text(ks[0]).to_edge(DOWN, buff=1.1)
            self.erklaere(f"Rang k: nur k Spalten von U ({m} hoch), k Werte σ und k Zeilen von Vᵀ ({n} breit).")
            self.play(FadeIn(cur), FadeIn(txt), run_time=1.4)
            self.wait(0.8)
            for k in ks[1:]:
                self.play(Transform(cur, streifen(k)), Transform(txt, zeile_text(k).move_to(txt)), run_time=1.0)
                self.wait(0.5)
            grenze = m * n / (m + 1 + n)
            self.erklaere(f"Lohnt sich, solange k < m·n / (m + 1 + n) ≈ {grenze:.1f}.")
            self.wait(2.5)

    return {"norm": NormScene, "f_wuerfel": FWuerfelScene, "charpoly": CharPolyScene,
            "markov": MarkovScene, "produkt3": Produkt3Scene, "kompression": KompressionScene}
