#!/usr/bin/env python3
"""
Manim-Szenen im Raum (SW 1, 6, 7), didaktischer 3Blue1Brown-Stil:

    abbild_3d     Einheitswürfel und e₁, e₂, e₃ gehen unter A in das Bild über;
                  die Spalten von A sind die Bilder der Basisvektoren (SW 6)
    drehachse     Würfel dreht sich um die Achse p + t·r um den Winkel φ (SW 7, Aufg. 9)
    gerade_ebene  Gerade g trifft die Ebene E im Punkt S (SW 1, Folie 21)

Aufträge: job_abbildung_3d, job_drehachse, job_gerade_ebene.
"""

from __future__ import annotations

import importlib
import math

from .anim import AnimationJob, Theme, engine

_ECKEN = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]


def _rows(M):
    return [[float(c) for c in r] for r in (M.rows if hasattr(M, "rows") else M)]


def job_abbildung_3d(A, P=None, note: str = "", *, theme: Theme | None = None,
                     quality: str = "low", fmt: str = "mp4", title: str = "") -> AnimationJob:
    """
    Auftrag für 'abbild_3d': A ist 3×3. Ohne P wird der Einheitswürfel abgebildet,
    mit P (drei Zeilen, Punkte spaltenweise) die Punktwolke.

    `vectors` = Spalten von A, dann (Würfel) die acht Eckbilder bzw. (Punkte) erst
    die Originale, dann die Bilder; `matrix` = A.
    """
    rows = _rows(A)
    if len(rows) != 3 or any(len(r) != 3 for r in rows):
        raise ValueError("Gezeichnet wird eine 3×3-Matrix.")
    cols = [[rows[i][j] for i in range(3)] for j in range(3)]
    mul = lambda p: [sum(rows[i][k] * p[k] for k in range(3)) for i in range(3)]   # noqa: E731
    if P is None:
        vecs, kind = cols + [mul(e) for e in _ECKEN], ["würfel"]
    else:
        pts = [list(map(float, c)) for c in zip(*_rows(P))]
        if not pts:
            raise ValueError("Keine Punkte angegeben.")
        vecs, kind = cols + pts + [mul(p) for p in pts], ["punkte"]
    return AnimationJob(matrix=rows, vectors=vecs, vector_labels=kind, vector_note=note,
                        scene="abbild_3d", title=title or "Abbildung im Raum",
                        theme=theme or Theme(), quality=quality, fmt=fmt)


def job_drehachse(r, phi_grad, p=(0, 0, 0), note: str = "", *, theme: Theme | None = None,
                  quality: str = "low", fmt: str = "mp4", title: str = "") -> AnimationJob:
    """Auftrag für 'drehachse': Achse p + t·r, Winkel φ in Grad (`matrix` = [[φ]])."""
    rv = [float(c) for c in (r.values if hasattr(r, "values") else r)]
    pv = [float(c) for c in (p.values if hasattr(p, "values") else p)]
    if len(rv) != 3 or len(pv) != 3 or not any(rv):
        raise ValueError("Die Achse braucht eine Richtung r ≠ 0 mit drei Einträgen.")
    return AnimationJob(matrix=[[float(phi_grad)]], vectors=[rv, pv], vector_labels=["r", "p"],
                        vector_note=note, scene="drehachse", title=title or "Drehung um eine Achse",
                        theme=theme or Theme(), quality=quality, fmt=fmt)


def job_gerade_ebene(gp, gu, ep, eu, ev, note: str = "", *, theme: Theme | None = None,
                     quality: str = "low", fmt: str = "mp4", title: str = "") -> AnimationJob:
    """
    Auftrag für 'gerade_ebene': g: r = gp + λ·gu, E: r = ep + μ·eu + ν·ev.

    `vectors` = [gp, gu, ep, eu, ev] und, wenn es genau einen Schnittpunkt gibt, S.
    Die Szene erkennt »parallel« und »Gerade liegt in E« selbst.
    """
    import numpy as np
    vs = [[float(c) for c in (v.values if hasattr(v, "values") else v)] for v in (gp, gu, ep, eu, ev)]
    if any(len(v) != 3 for v in vs):
        raise ValueError("Gerade und Ebene brauchen Vektoren mit drei Einträgen.")
    M = np.column_stack([vs[1], [-c for c in vs[3]], [-c for c in vs[4]]])
    if abs(np.linalg.det(M)) > 1e-9:
        lam = np.linalg.solve(M, np.array(vs[2]) - np.array(vs[0]))[0]
        vs.append([float(c) for c in np.array(vs[0]) + lam * np.array(vs[1])])
    return AnimationJob(vectors=vs, vector_labels=["p", "u", "q", "a", "b", "S"], vector_note=note,
                        scene="gerade_ebene", title=title or "Gerade schneidet Ebene",
                        theme=theme or Theme(), quality=quality, fmt=fmt)


def build_scenes():
    """Szenenklassen erst beim Rendern bauen."""
    import numpy as np

    from .anim_kern import bauen, tex_matrix
    from .plots_3d import _FLAECHEN
    mod = importlib.import_module(engine())
    Create, FadeIn, Transform, Polygon, VGroup, Dot3D, DashedLine, Line, MathTex, \
        UpdateFromAlphaFunc = (getattr(mod, n) for n in (
            "Create FadeIn Transform Polygon VGroup Dot3D DashedLine Line MathTex "
            "UpdateFromAlphaFunc").split())
    _, Raum = bauen()

    class Koerper:
        """Hilfen für Würfel und Punkte im Raum."""

        def wuerfel(self, M, farbe, deck, breite=2.0, mitte=np.zeros(3)):
            ecken = [M @ np.array(e, dtype=float) + mitte for e in _ECKEN]
            return VGroup(*[Polygon(*[self.point(ecken[i]) for i in f], color=farbe,
                                    fill_opacity=deck, stroke_width=breite) for f in _FLAECHEN])

    class Abbild3DScene(Koerper, Raum):
        """e₁, e₂, e₃ und der Würfel gehen von der Identität in das Bild unter A über."""

        def construct(self):
            th, job = self.theme, self.job
            A = np.array(job.matrix, dtype=float)
            wuerfel = job.vector_labels == ["würfel"]
            cols = self.vecs[:3]
            extra = self.vecs[3:] + [np.ones(3)]
            self.open_view(extra=extra)
            self.kopf("Abbildung im Raum  x ↦ A·x", job.vector_note)
            matrix = MathTex("A = " + tex_matrix(A), color=th.text, font_size=34)
            matrix.to_corner(mod.UP + mod.RIGHT, buff=0.5)
            self.add_fixed_in_frame_mobjects(matrix)
            self.play(FadeIn(matrix), run_time=0.8)

            self.erklaere("Zuerst die Standardbasis e₁, e₂, e₃ und der Einheitswürfel.")
            E = np.eye(3)
            pfeile = [self.arrow(E[k], th.muted) for k in range(3)]
            tags = [self.tag(f"e{'₁₂₃'[k]}", E[k], th.muted) for k in range(3)]
            for t in tags:
                self.pin(t)
            if wuerfel:
                koerper = self.wuerfel(np.eye(3), th.muted, 0.07)
                ziel = self.wuerfel(A, th.accent, 0.12)
            else:
                n = (len(self.vecs) - 3) // 2
                pts = self.vecs[3:3 + n]
                koerper = VGroup(*[Dot3D(self.point(p), color=th.muted, radius=0.09) for p in pts])
                ziel = VGroup(*[Dot3D(self.point(A @ p), color=th.accent, radius=0.09) for p in pts])
            self.play(FadeIn(koerper), *[Create(a) for a in pfeile], *[FadeIn(t) for t in tags],
                      run_time=1.6)
            self.wait(0.8)

            self.erklaere("A bewegt den Raum: e₁, e₂, e₃ landen auf den Spalten von A.")
            bilder = [self.arrow(cols[k], th.accent) for k in range(3)]
            neue = [self.tag(f"a{'₁₂₃'[k]}", cols[k], th.accent) for k in range(3)]
            for t in neue:
                self.pin(t)
            self.begin_ambient_camera_rotation(rate=0.12)
            self.play(Transform(koerper, ziel), *[Transform(a, b) for a, b in zip(pfeile, bilder)],
                      *[Transform(a, b) for a, b in zip(tags, neue)], run_time=3.0)
            self.stop_ambient_camera_rotation()
            self.wait(0.6)
            if wuerfel:
                d = float(np.linalg.det(A))
                self.erklaere(f"Das Volumen des Würfels wird von 1 zu |det A| = {abs(d):.4g}." if abs(d) > 1e-9
                              else "det A = 0: der Würfel fällt auf eine Ebene, Gerade oder einen Punkt zusammen.")
            else:
                self.erklaere("Jeder Punkt x wird zu A·x, alle Bilder stehen in Q = A·P.")
            self.turn(4.0)

    class DrehachseScene(Koerper, Raum):
        """Der Würfel dreht sich stetig um die Achse; die Achse selbst bleibt fest."""

        def construct(self):
            th, job = self.theme, self.job
            phi = math.radians(job.matrix[0][0])
            r, p = self.vecs[0] / np.linalg.norm(self.vecs[0]), self.vecs[1]
            c = np.array([0.5, 0.5, 0.5])

            def dreh(w):
                K = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
                return np.eye(3) + math.sin(w) * K + (1 - math.cos(w)) * (K @ K)

            def lage(w):                         # Würfelecken x ↦ p + R(x − p)
                R = dreh(w)
                return self.wuerfel(R, th.accent, 0.12, mitte=p - R @ p)

            self.open_view(extra=[p, p + 2 * r, p - 2 * r, np.ones(3), -np.ones(3)])
            self.kopf("Drehung um eine Achse", f"φ = {job.matrix[0][0]:g}°, Achse p + t·r")
            self.erklaere("Die Achse bleibt fest, der Würfel ist die Ausgangslage.")
            s = self.span
            achse = DashedLine(self.point(p - r * s), self.point(p + r * s), color=th.text,
                               stroke_width=3)
            start = self.wuerfel(np.eye(3), th.muted, 0.06)
            tag = self.tag("r", r * 1.4 + p, th.text)
            self.pin(tag)
            self.play(Create(achse), FadeIn(start), FadeIn(tag), run_time=1.5)
            self.wait(0.5)
            dreher = lage(0.0)
            self.add(dreher)
            self.erklaere("M = T(p)·R·T(−p): erst p in den Ursprung, drehen, zurückschieben.")
            self.play(UpdateFromAlphaFunc(dreher, lambda m, a: m.become(lage(a * phi))),
                      run_time=3.5)
            self.erklaere(f"Nach {job.matrix[0][0]:g}° steht der Würfel in der Zielstellung (Orange).")
            self.turn(4.0)

    class GeradeEbeneScene(Raum):
        """Ebene E und Gerade g; ihr gemeinsamer Punkt S."""

        def construct(self):
            th = self.theme
            gp, gu, ep, eu, ev = self.vecs[:5]
            S = self.vecs[5] if len(self.vecs) > 5 else None
            self.open_view(extra=[ep + eu + ev, ep - eu - ev] + ([S] if S is not None else []))
            self.kopf("Gerade schneidet Ebene", "g: r = p + λu,  E: r = q + μa + νb")
            s = max(1.0, float(np.abs(np.array([gp, ep])).max()) / max(
                np.linalg.norm(eu), np.linalg.norm(ev), 1e-9)) * 0.7
            ecken = [ep - s * eu - s * ev, ep + s * eu - s * ev, ep + s * eu + s * ev,
                     ep - s * eu + s * ev]
            self.erklaere("Die Ebene E, aufgespannt von a und b.")
            ebene = Polygon(*[self.point(c) for c in ecken], color=th.accent, fill_opacity=0.16,
                            stroke_width=1.5)
            self.play(FadeIn(ebene), run_time=1.2)
            self.erklaere("Die Gerade g durch p in Richtung u.")
            d = gu / np.linalg.norm(gu)
            t0 = float(np.dot(ep - gp, d))
            a, b = gp + (t0 - 1.1 * self.span) * d, gp + (t0 + 1.1 * self.span) * d
            gerade = Line(self.point(a), self.point(b), color=th.text, stroke_width=5)
            self.play(Create(gerade), run_time=1.6)
            if S is not None:
                self.erklaere("Der Schnittpunkt S liegt auf g und in E.")
                punkt = Dot3D(self.point(S), color=th.accent, radius=0.13)
                tag = self.tag("S", S * 1.0, th.accent)
                self.pin(tag)
                self.play(FadeIn(punkt), FadeIn(tag), run_time=1.0)
            else:
                n = np.cross(eu, ev)
                drin = abs(float(np.dot(gp - ep, n))) < 1e-9
                self.erklaere("g liegt ganz in E: unendlich viele gemeinsame Punkte." if drin
                              else "g ist parallel zu E: kein Schnittpunkt.")
            self.turn(5.0)

    return {"abbild_3d": Abbild3DScene, "drehachse": DrehachseScene,
            "gerade_ebene": GeradeEbeneScene}
