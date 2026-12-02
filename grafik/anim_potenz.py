#!/usr/bin/env python3
"""
Manim-Szene »potenz« zu SW 11 (Folien 21–25): uₖ = Aᵏ·u₀ Schritt für Schritt.

Erst bewegt A das ganze Gitter (ApplyMatrix) und u₀ wird zu u₁; dann springt
der Pfeil von uⱼ zu uⱼ₊₁ und hinterlässt eine Spur. Die gestrichelten Geraden
sind die Eigenrichtungen: dort wächst bzw. schrumpft uₖ um λᵏ, und für grosse k
dominiert der Eigenvektor zum betragsgrössten λ. Auftrag: job_potenz.
"""

from __future__ import annotations

import importlib

from .anim import AnimationJob, Theme, engine


def job_potenz(A, u0, k: int = 5, note: str = "", *, theme: Theme | None = None,
               quality: str = "low", fmt: str = "mp4", title: str = "") -> AnimationJob:
    """Auftrag für 'potenz': 2×2-Matrix A, Startvektor u₀ (zwei Einträge), k ≥ 1 Schritte (höchstens 8)."""
    rows = [[float(c) for c in r] for r in (A.rows if hasattr(A, "rows") else A)]
    u = [float(c) for c in (u0.values if hasattr(u0, "values") else u0)]
    if len(rows) != 2 or any(len(r) != 2 for r in rows) or len(u) != 2:
        raise ValueError("Animiert wird eine 2×2-Matrix mit Startvektor u₀ in der Ebene.")
    if int(k) < 1:
        raise ValueError("k muss mindestens 1 sein.")
    return AnimationJob(matrix=rows, vectors=[u], targets=[min(int(k), 8)], vector_note=note,
                        scene="potenz", title=title or "Potenzen einer Matrix",
                        theme=theme or Theme(), quality=quality, fmt=fmt)


def build_scenes():
    """Szenenklasse erst beim Rendern bauen."""
    import numpy as np

    from .anim import _swiss_text
    from .anim_kern import bauen, tex_matrix
    mod = importlib.import_module(engine())
    Create, FadeIn, VGroup, DashedLine, Dot, MathTex, Transform = (
        getattr(mod, n) for n in "Create FadeIn VGroup DashedLine Dot MathTex Transform".split())
    Text = _swiss_text(mod.Text)
    Flach, _ = bauen()
    SUB = "₀₁₂₃₄₅₆₇₈"

    class PotenzScene(Flach):
        """Gitter unter A, dann die Folge u₀, u₁, … mit Spur."""

        def construct(self):
            th, job = self.theme, self.job
            A = np.array(job.matrix, dtype=float)
            k = job.targets[0]
            U = [np.array(job.vectors[0], dtype=float)]
            for _ in range(k):
                U.append(A @ U[-1])
            lam, W = np.linalg.eig(A)
            reell = np.all(np.abs(lam.imag) < 1e-9)
            self.setze(U)
            base = self.ebene(0.4)
            frisch = base.copy()
            self.kopf("Potenzen  uₖ = Aᵏ·u₀", job.vector_note or f"k = {k}")
            f = MathTex("A = " + tex_matrix(A), color=th.text, font_size=34)
            f.to_corner(mod.UP + mod.RIGHT, buff=0.5)
            self.add(base)
            self.play(FadeIn(base), FadeIn(f), run_time=1.0)
            geraden = VGroup()
            if reell:
                for j in range(2):
                    d = np.real(W[:, j]) / np.linalg.norm(W[:, j])
                    geraden.add(DashedLine(self.pt(-30 * d), self.pt(30 * d), color=th.muted, stroke_width=2.5))
                self.erklaere("Die gestrichelten Geraden sind die Eigenrichtungen von A.")
                self.play(Create(geraden), run_time=1.2)
            pfeil = self.pfeil(U[0], th.text)
            tag = self.etikett("u₀", U[0], th.text)
            self.erklaere("Startvektor u₀.")
            self.play(Create(pfeil), FadeIn(tag), run_time=1.0)
            self.wait(0.5)

            self.erklaere("A bewegt den ganzen Raum: u₀ wird zu u₁ = A·u₀.")
            spur = VGroup(Dot(self.pt(U[0]), color=th.muted, radius=0.07))
            self.add(spur)
            self.play(mod.ApplyMatrix(A, base, about_point=self.o),
                      Transform(pfeil, self.pfeil(U[1], th.accent)),
                      Transform(tag, self.etikett("u₁", U[1], th.accent)), run_time=2.2)
            spur.add(Dot(self.pt(U[1]), color=th.accent, radius=0.07))
            self.wait(0.6)
            self.play(Transform(base, frisch.copy()), run_time=1.0)
            for j in range(2, k + 1):
                self.erklaere(f"u{SUB[j]} = A·u{SUB[j - 1]} = A{'²³⁴⁵⁶⁷⁸'[j - 2]}·u₀." if j > 1 else "")
                self.play(Transform(pfeil, self.pfeil(U[j], th.accent)),
                          Transform(tag, self.etikett(f"u{SUB[j]}", U[j], th.accent)), run_time=1.3)
                spur.add(Dot(self.pt(U[j]), color=th.accent, radius=0.07))
                self.wait(0.4)
            if reell and abs(abs(lam[0]) - abs(lam[1])) > 1e-9:
                g = int(np.argmax(np.abs(lam)))
                self.erklaere(f"Für grosse k zeigt uₖ in Richtung des Eigenvektors zu λ = {lam[g].real:.4g}.")
            else:
                self.erklaere("uₖ = Aᵏu₀ = c₁λ₁ᵏx₁ + c₂λ₂ᵏx₂ in der Eigenbasis.")
            self.wait(2.5)

    return {"potenz": PotenzScene}
