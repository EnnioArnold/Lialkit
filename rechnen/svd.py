#!/usr/bin/env python3
"""
Singulärwertzerlegung I (SW 12).

Jede m×n-Matrix A zerfällt in A = UΣVᵀ (Folie 4): U orthogonal m×m (Spalten
uᵢ, Links-Singulärvektoren), Σ m×n diagonal mit σ₁ ≥ σ₂ ≥ … ≥ 0, V orthogonal
n×n (Spalten vᵢ, Rechts-Singulärvektoren). Rechenweg wie Folien 14 bis 24:
AᵀA = VΣ²Vᵀ und AAᵀ = UΣ²Uᵀ, also Eigenwerte λᵢ von AᵀA (oder der kleineren
Matrix AAᵀ, gleiche Eigenwerte), σᵢ = √λᵢ, vᵢ Eigenvektoren von AᵀA,
uᵢ = Avᵢ/σᵢ, Rest von U und V senkrecht ergänzt (Folie 23).
Als Summe von Rang-1-Matrizen A = σ₁u₁v₁ᵀ + … + σᵣuᵣvᵣᵀ (Folie 10); die ersten
k Summanden sind die Approximation, mit der die Bildkompression arbeitet
(Folien 6 bis 8).

Exakt: vᵢ = w/√q mit ganzzahligem w; Wurzeln bleiben symbolisch (1/√2, √10).
Sind die Eigenwerte irrational (Aufgabe 4: λ = 15 ± √221), wird ab dort mit
Gleitkomma gerechnet und das im Rechenweg gesagt. Die Summanden σᵢuᵢvᵢᵀ = Avᵢvᵢᵀ
sind bei exaktem vᵢ wieder rationale Matrizen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .core import Matrix, Vector, fmt
from .render import Result, Step, tex_number

__all__ = ["SVDResult", "KompressionResult", "singulaerwertzerlegung", "svd",
           "bildkompression", "rang_k_approximation", "testbild"]

F = Fraction


# --------------------------------------------------------------------------
# Wurzeln und Vektoren
# --------------------------------------------------------------------------

def _wurzel(q: Fraction) -> Fraction | None:
    """√q exakt, falls q ein Quadrat rationaler Zahlen ist, sonst None."""
    a, b = math.isqrt(q.numerator), math.isqrt(q.denominator)
    return F(a, b) if q >= 0 and a * a == q.numerator and b * b == q.denominator else None


def _tex_wurzel(q: Fraction, vereinfacht: bool = False) -> str:
    """\\sqrt{q}; geht die Wurzel auf, die Zahl. vereinfacht: zusätzlich = k√r (√32 = 4√2)."""
    s = _wurzel(q)
    if s is not None:
        return tex_number(s)
    out = f"\\sqrt{{{tex_number(q)}}}"
    if vereinfacht and q.denominator == 1:
        n = q.numerator
        k = max(d for d in range(1, math.isqrt(n) + 1) if n % (d * d) == 0)
        if k > 1:
            out += f" = {k}\\sqrt{{{n // (k * k)}}}"
    return out


def _primitiv(v, positiv: bool = True) -> list[Fraction]:
    """Auf teilerfremde ganze Zahlen skaliert; positiv: erster Eintrag ≠ 0 positiv (wie die Lösungen)."""
    v = [F(x) for x in v]
    nenner = math.lcm(*(x.denominator for x in v))
    ganz = [int(x * nenner) for x in v]
    g = math.gcd(*ganz) or 1
    if positiv and next(x for x in ganz if x) < 0:
        g = -g
    return [F(x, g) for x in ganz]


@dataclass
class _EV:
    """Einheitsvektor: exakt w/√q (w ganzzahlig) oder nur als Gleitkomma num."""
    num: list[float]
    w: list[Fraction] | None = None
    q: Fraction | None = None

    @classmethod
    def exakt(cls, w):
        q = sum(x * x for x in w)
        return cls([float(x) / math.sqrt(q) for x in w], list(w), q)

    def eintrag_tex(self, i: int) -> str:
        if self.w is None:
            return tex_number(self.num[i] + 0.0)
        s = _wurzel(self.q)
        if s is not None:
            return tex_number(self.w[i] / s)
        x = self.w[i]
        return "0" if x == 0 else ("-" if x < 0 else "") + f"\\frac{{{abs(x)}}}{{\\sqrt{{{self.q}}}}}"

    def eintrag_text(self, i: int) -> str:
        if self.w is None or _wurzel(self.q) is not None:
            return fmt(self.werte()[i], decimal=self.w is None)
        x = self.w[i]
        return "0" if x == 0 else ("−" if x < 0 else "") + f"{abs(x)}/√{self.q}"

    def tex(self) -> str:
        if self.w is not None and _wurzel(self.q) is None:     # wie Folie: 1/√2 (1, 1)ᵀ
            inner = r" \\ ".join(tex_number(x) for x in self.w)
            return f"\\frac{{1}}{{\\sqrt{{{self.q}}}}}\\begin{{pmatrix}}{inner}\\end{{pmatrix}}"
        return _spalte([self.eintrag_tex(i) for i in range(len(self.num))])

    def werte(self) -> list:
        s = None if self.w is None else _wurzel(self.q)
        return [x / s for x in self.w] if s is not None else list(self.num)


def _spalte(eintraege) -> str:
    return r"\begin{pmatrix}" + r" \\ ".join(eintraege) + r"\end{pmatrix}"


def _tex_matrix_spalten(spalten: list[_EV]) -> str:
    zeilen = [" & ".join(s.eintrag_tex(i) for s in spalten) for i in range(len(spalten[0].num))]
    return r"\begin{pmatrix}" + r" \\ ".join(zeilen) + r"\end{pmatrix}"


def _text_matrix_spalten(spalten: list[_EV]) -> str:
    return "(" + "; ".join(", ".join(s.eintrag_text(i) for s in spalten)
                           for i in range(len(spalten[0].num))) + ")"


def _matrix_spalten(spalten: list[_EV]) -> Matrix:
    werte = [s.werte() for s in spalten]
    return Matrix([[werte[j][i] for j in range(len(spalten))] for i in range(len(werte[0]))])


def _nullraum(M: Matrix) -> list[list[Fraction]]:
    """Basis von N(M) aus der reduzierten Stufenform, freie Variable = 1."""
    R = M.rref()
    piv = {c: r for r, c in R.pivots()}
    basis = []
    for f in (c for c in range(M.n) if c not in piv):
        x = [F(0)] * M.n
        x[f] = F(1)
        for c, r in piv.items():
            x[c] = -R[r][f]
        basis.append(x)
    return basis


def _orthogonal(vs, gegen=()) -> list[list[Fraction]]:
    """Gram-Schmidt ohne Normieren (bleibt rational), danach primitiv."""
    out, alle = [], [list(g) for g in gegen]
    for v in vs:
        v = list(v)
        for b in alle:
            k = sum(x * y for x, y in zip(v, b)) / sum(y * y for y in b)
            v = [x - k * y for x, y in zip(v, b)]
        if any(v):
            v = _primitiv(v)
            out.append(v)
            alle.append(v)
    return out


# --------------------------------------------------------------------------
# Eigenwerte symmetrischer Matrizen
# shortcut: dupliziert SW10-Eigenwertrechnung, nach Merge auf rechnen/eigen.py umstellen
# --------------------------------------------------------------------------

def _charpoly(S: Matrix) -> list[Fraction]:
    """Koeffizienten c₀ … cₙ von p(λ) = det(λI − S) (Faddeev-LeVerrier, exakt)."""
    n = S.n
    c = [F(0)] * n + [F(1)]
    M = Matrix.zeros(n, n)
    for k in range(1, n + 1):
        M = S @ M + Matrix.identity(n).scaled(c[n - k + 1])
        c[n - k] = -(S @ M).trace() / k
    return c


def _tex_poly(c: list[Fraction]) -> str:
    out = ""
    for k in range(len(c) - 1, -1, -1):
        a = c[k]
        if a == 0:
            continue
        mag = abs(a)
        teil = ("" if mag == 1 and k else tex_number(mag)) + ("" if k == 0 else "\\lambda" if k == 1 else f"\\lambda^{k}")
        out += ("-" if a < 0 else "+" if out else "") + (" " if out else "") + teil + " "
    return out.strip() or "0"


def _horner(c, x):
    y = F(0)
    for a in reversed(c):
        y = y * x + a
    return y


def _abspalten(c, x):
    """p(λ) / (λ − x) für eine Nullstelle x."""
    n = len(c) - 1
    q = [F(0)] * n
    rest = c[n]
    for k in range(n - 1, -1, -1):
        q[k] = rest
        rest = c[k] + rest * x
    return q


def _eigenwerte(S: Matrix) -> list[tuple[float, Fraction | None, str]]:
    """
    Eigenwerte der symmetrischen Matrix S absteigend als (Wert, exakt|None, TeX).
    Rationale Nullstellen werden aus den Gleitkomma-Näherungen geraten und mit
    p(λ) = 0 exakt geprüft; bleibt ein quadratischer Rest, kommt λ = a ± √d.
    """
    import numpy as np

    c = _charpoly(S)
    naeh = sorted(np.linalg.eigvalsh(np.array([[float(x) for x in r] for r in S.rows])), reverse=True)
    out = []
    for x in naeh:
        kand = F(x).limit_denominator(1000)
        if len(c) > 1 and _horner(c, kand) == 0:
            c = _abspalten(c, kand)
            out.append((float(kand), kand, tex_number(kand)))
    if len(c) == 3:                                       # λ² + bλ + e: λ = −b/2 ± √(b²/4 − e)
        a, d = -c[1] / 2, c[1] ** 2 / 4 - c[0]
        for vz in (1, -1):
            out.append((float(a) + vz * math.sqrt(float(d)), None,
                        f"{tex_number(a)} {'+' if vz > 0 else '-'} \\sqrt{{{tex_number(d)}}}"))
    elif len(c) > 3:
        rest = [x for x in naeh if not any(abs(x - o[0]) < 1e-9 for o in out)]
        out += [(float(x), None, tex_number(float(x))) for x in rest]
    return sorted(out, key=lambda t: -t[0])


# --------------------------------------------------------------------------
# Singulärwertzerlegung
# --------------------------------------------------------------------------

class SVDResult(Result):
    title = "Singulärwertzerlegung A = UΣVᵀ"

    def __init__(self, d: dict, decimal: bool = False):
        super().__init__(decimal)
        self.__dict__.update(d)
        self.summary = ("Jede Abbildung x ↦ Ax ist Drehung/Spiegelung Vᵀ, Streckung Σ und "
                        "nochmals Drehung/Spiegelung U (Folie 11).")
        self.highlights = [("U", self.U), (r"\Sigma", self.S), ("V", self.V),
                           ("U (exakt)", _text_matrix_spalten(self.u)),
                           ("V (exakt)", _text_matrix_spalten(self.v)),
                           (r"\operatorname{rg}(A)", self.r)]

    def approximation(self, k: int) -> Matrix:
        """Aₖ = σ₁u₁v₁ᵀ + … + σₖuₖvₖᵀ (Folie 6); k ≥ r gibt A zurück."""
        if k < 0:
            raise ValueError("k muss mindestens 0 sein")
        out = Matrix.zeros(self.A.m, self.A.n)
        for T in self.summanden[:k]:
            out = out + T
        return out


def singulaerwertzerlegung(A, decimal: bool = False) -> SVDResult:
    """
    SVD A = UΣVᵀ mit Rechenweg (Folien 14 bis 24, Aufgaben 1 bis 4).

    Folie 15: singulaerwertzerlegung([[4, 4], [-3, 3]]) gibt σ₁ = √32,
    σ₂ = √18, v₁ = (1, 1)/√2, U = (1 0; 0 −1). Vorzeichen wie in den Lösungen:
    erster Eintrag ≠ 0 von vᵢ positiv, uᵢ = Avᵢ/σᵢ.
    """
    import numpy as np

    A = A if isinstance(A, Matrix) else Matrix(A)
    A = A.coefficients() if A.augmented else A
    m, n = A.shape
    AtA, AAt = A.T @ A, A @ A.T
    klein = "A^T A" if n <= m else "A A^T"
    S0 = AtA if n <= m else AAt
    eig = _eigenwerte(S0)
    p = len(eig)                                           # = min(m, n)
    r = sum(1 for wert, ex, _ in eig if (ex != 0 if ex is not None else wert > 1e-12))
    exakt = all(ex is not None for _, ex, _ in eig[:r])

    # Rechts-Singulärvektoren v₁ … vᵣ: Eigenvektoren von AᵀA (Folien 16, 22)
    vs, schritte_v = [], []
    if exakt:
        gesehen = {}
        for i, (_, lam, _) in enumerate(eig[:r]):
            if lam not in gesehen:
                gesehen[lam] = _orthogonal(_nullraum(AtA - Matrix.identity(n).scaled(lam)))
            vs.append(_EV.exakt(gesehen[lam].pop(0)))
            schritte_v.append(AtA - Matrix.identity(n).scaled(lam))
    else:
        # shortcut: Gleitkomma-Eigenvektoren bei mehrfachen irrationalen λ nicht orthogonalisiert, reicht für die Blätter
        Af = np.array([[float(x) for x in row] for row in AtA.rows])
        w, X = np.linalg.eigh(Af)
        for wert, _, _ in eig[:r]:
            x = X[:, int(np.argmin(abs(w - wert)))]
            x = x * (1 if x[np.flatnonzero(abs(x) > 1e-12)[0]] > 0 else -1)
            vs.append(_EV(list(x)))
            schritte_v.append(AtA - Matrix.identity(n).scaled(F(wert).limit_denominator(10 ** 6)))
    v_rest = [_EV.exakt(w) for w in _orthogonal(_nullraum(A))]          # N(A), Folie 23

    # Links-Singulärvektoren uᵢ = Avᵢ/σᵢ, Rest aus N(Aᵀ)
    us = []
    Af = np.array([[float(x) for x in row] for row in A.rows])
    for v, (wert, _, _) in zip(vs, eig):
        if v.w is not None:
            us.append(_EV.exakt(_primitiv((A @ Vector(v.w).as_matrix()).column(0).values, positiv=False)))
        else:
            us.append(_EV(list(Af @ np.array(v.num) / math.sqrt(wert))))
    u_rest = [_EV.exakt(w) for w in _orthogonal(_nullraum(A.T))]

    sig = [(math.sqrt(max(wert, 0.0)), _wurzel(ex) if ex is not None else None, tex)
           for wert, ex, tex in eig]
    sig_tex = [(_tex_wurzel(ex, vereinfacht=True) if ex is not None else f"\\sqrt{{{tex}}}")
               for _, ex, tex in eig]
    sig_kurz = [(_tex_wurzel(ex) if ex is not None else f"{s:.4f}") for (s, _, _), (_, ex, _) in zip(sig, eig)]
    Sigma = Matrix([[ (sig[i][1] if sig[i][1] is not None else sig[i][0]) if i == j and i < p else 0
                      for j in range(n)] for i in range(m)])
    S_tex = r"\begin{pmatrix}" + r" \\ ".join(
        " & ".join(sig_kurz[i] if i == j else "0" for j in range(n)) for i in range(m)) + r"\end{pmatrix}"

    Uc, Vc = us + u_rest, vs + v_rest
    U, V = _matrix_spalten(Uc), _matrix_spalten(Vc)

    # σᵢuᵢvᵢᵀ = Avᵢvᵢᵀ: exakt rational, wenn vᵢ = w/√q exakt ist (Folie 10)
    summanden = []
    for v, u, (s, _, _) in zip(vs, us, sig):
        if v.w is not None:
            w = Vector(v.w).as_matrix()
            summanden.append((A @ w @ w.T).scaled(1 / v.q))
        else:
            summanden.append(Matrix((s * np.outer(u.num, v.num)).tolist()))
    summe = Matrix.zeros(m, n)
    for T in summanden:
        summe = summe + T
    probe_exakt = all(v.w is not None for v in vs)
    Ufl, Vfl = np.array([u.num for u in Uc]).T, np.array([v.num for v in Vc]).T
    Sfl = np.array([[float(x) for x in row] for row in Sigma.rows])
    fehler = float(abs(Ufl @ Sfl @ Vfl.T - Af).max()) if r else 0.0

    teilraeume = {"C(A)": us, "N(A^T)": u_rest, "C(A^T)": vs, "N(A)": v_rest}
    irr = not exakt or any(_wurzel(e.q) is None for e in Uc + Vc if e.w is not None) \
        or any(s[1] is None for s in sig)
    d = dict(A=A, AtA=AtA, AAt=AAt, U=U, S=Sigma, V=V, r=r, m=m, n=n,
             eigenwerte=[ex if ex is not None else wert for wert, ex, _ in eig],
             sigma=[s[1] if s[1] is not None else s[0] for s in sig],
             u=Uc, v=Vc, summanden=summanden, teilraeume=teilraeume,
             U_tex=_tex_matrix_spalten(Uc), V_tex=_tex_matrix_spalten(Vc), S_tex=S_tex,
             exakt=exakt, fehler=fehler)
    out = SVDResult(d, decimal or irr)
    lam = [t for _, _, t in eig]
    out.steps = [
        Step("Grössen der Matrizen", detail=f"A: {m}\\times {n},\\quad U: {m}\\times {m},\\quad "
             f"\\Sigma: {m}\\times {n},\\quad V: {n}\\times {n}", items=[("A", A)],
             note="U und V sind orthogonal (UᵀU = I, VᵀV = I), Σ ist diagonal (Folien 4 und 10)."),
        Step("Symmetrische Matrizen AᵀA und AAᵀ", detail=r"A^T A = V\Sigma^2 V^T,\quad A A^T = U\Sigma^2 U^T",
             items=[("A^T A", AtA), ("A A^T", AAt)],
             note="Spalten von V: Eigenvektoren von AᵀA, Spalten von U: Eigenvektoren von AAᵀ (Folie 14)."),
        Step("Charakteristische Gleichung",
             detail=f"\\det({klein} - \\lambda I) = 0 \\;\\Leftrightarrow\\; {_tex_poly(_charpoly(S0))} = 0",
             note=f"Gerechnet mit der kleineren Matrix {klein.replace(' ', '').replace('^T', 'ᵀ')}: "
                  "AᵀA und AAᵀ haben dieselben Eigenwerte ≠ 0 (Folie 15, Folie 22)."),
        Step("Eigenwerte und Singulärwerte",
             detail=r",\quad ".join(f"\\lambda_{i + 1} = {t}" for i, t in enumerate(lam)) + r"\qquad "
                    + r",\quad ".join(f"\\sigma_{i + 1} = {t}" for i, t in enumerate(sig_tex)),
             items=[(r"\Sigma", Sigma)],
             note=f"σᵢ = √λᵢ, geordnet σ₁ ≥ σ₂ ≥ … ≥ 0 (Folie 10). Rang r = {r} = Anzahl σᵢ > 0."
                  + ("" if exakt else " Die Eigenwerte sind irrational: ab hier Gleitkomma, gerundet auf vier Stellen.")),
    ]
    for i, (v, M) in enumerate(zip(vs, schritte_v)):
        out.steps.append(Step(f"Rechts-Singulärvektor v{i + 1} zu λ{i + 1}",
                              detail=f"(A^T A - \\lambda_{i + 1} I)\\,v_{i + 1} = 0 \\;\\Rightarrow\\; v_{i + 1} = {v.tex()}",
                              items=[(f"A^T A - \\lambda_{i + 1} I", M)],
                              note="Aus der Koeffizientenmatrix abgelesen und auf Länge 1 normiert (Folien 16, 22)."))
    if v_rest:
        out.steps.append(Step("V zur Orthonormalbasis ergänzen",
                              detail=r",\quad ".join(f"v_{r + j + 1} = {v.tex()}" for j, v in enumerate(v_rest)),
                              note="Senkrecht zu v₁ … vᵣ gewählt und normiert: Basis von N(A), "
                                   "Eigenvektoren von AᵀA zu λ = 0 (Folie 23, Aufgabe 1)."))
    out.steps.append(Step("Links-Singulärvektoren", detail=r",\quad ".join(
        f"u_{i + 1} = \\frac{{1}}{{\\sigma_{i + 1}}} A v_{i + 1} = {u.tex()}" for i, u in enumerate(us)),
        note="Avᵢ = σᵢuᵢ, also AV = UΣ (Folien 17 bis 19). uᵢ ist Eigenvektor von AAᵀ der Länge 1."))
    if u_rest:
        out.steps.append(Step("U zur Orthonormalbasis ergänzen",
                              detail=r",\quad ".join(f"u_{r + j + 1} = {u.tex()}" for j, u in enumerate(u_rest)),
                              note="Senkrecht zu u₁ … uᵣ gewählt und normiert: Basis von N(Aᵀ) (Aufgaben 1, 2, 4)."))
    out.steps += [
        Step("Singulärwertzerlegung", detail=f"A = U\\Sigma V^T = {out.U_tex}\\,{S_tex}\\,{out.V_tex}^T"),
        Step("Summe von Rang-1-Matrizen", detail=" + ".join(f"\\sigma_{i + 1} u_{i + 1} v_{i + 1}^T"
                                                           for i in range(r)) + " = A" if r else "A = 0",
             items=[(f"\\sigma_{i + 1} u_{i + 1} v_{i + 1}^T", T) for i, T in enumerate(summanden)],
             note=("Probe exakt: die Summe ist A." if probe_exakt and summe == A else
                   f"Probe numerisch: grösste Abweichung von UΣVᵀ zu A {fehler:.1e}.")),
        Step("Vier Teilräume (orthonormale Basen)",
             detail=r",\quad ".join(f"{name}: " + (", ".join(e.tex() for e in basis) if basis else r"\{0\}")
                                    for name, basis in teilraeume.items()),
             note="u₁…uᵣ spannen C(A), uᵣ₊₁…uₘ N(Aᵀ), v₁…vᵣ C(Aᵀ), vᵣ₊₁…vₙ N(A) (Aufgabe 2)."),
    ]
    return out


svd = singulaerwertzerlegung


# --------------------------------------------------------------------------
# Bildkompression (Folien 5 bis 8)
# --------------------------------------------------------------------------

class KompressionResult(Result):
    title = "Bildkompression mit der SVD"

    def __init__(self, d: dict, decimal: bool = False):
        super().__init__(decimal)
        self.__dict__.update(d)
        self.summary = "Nur die ersten r Spalten von U und V und r Singulärwerte speichern (Folie 8)."
        self.highlights = [("(m+1+n)r", self.total), ("mn", self.original), ("Faktor", self.faktor)]


def bildkompression(m: int = 49, n: int = 83, r: int = 10, decimal: bool = False) -> KompressionResult:
    """
    Speicherbedarf der Rang-r-Approximation eines m×n-Bildes (Folie 8):
    m·r + n·r + r = (m + 1 + n)·r statt m·n Werte, Faktor (m+1+n)r / (mn).
    bildkompression(49, 83, 10): 490 + 830 + 10 = 1330, Faktor 1330/4067 ≈ 0.327.
    """
    if min(m, n, r) < 1 or r > min(m, n):
        raise ValueError("Es gilt 1 ≤ r ≤ min(m, n)")
    total, original = (m + 1 + n) * r, m * n
    faktor = F(total, original)
    out = KompressionResult(dict(m=m, n=n, r=r, werte_U=m * r, werte_V=n * r, werte_Sigma=r,
                                 total=total, original=original, faktor=faktor), decimal)
    out.steps = [
        Step("Original", detail=f"m\\,n = {m} \\cdot {n} = {original}", note="So viele Grauwerte hat das Bild."),
        Step(f"Nur die grössten r = {r} Singulärwerte", detail=(
            f"U: m\\,r = {m} \\cdot {r} = {m * r},\\quad V: n\\,r = {n} \\cdot {r} = {n * r},\\quad \\Sigma: r = {r}")),
        Step("Total", detail=f"(m + 1 + n)\\,r = {m * r} + {n * r} + {r} = {total}"),
        Step("Kompressionsfaktor", detail=f"\\frac{{{total}}}{{{original}}} = {float(faktor):.3f}",
             note="Auf Folie 8 steht »statt 4101«; gemeint ist m·n = 4067 (der Faktor 1330/4067 stimmt)."
             if (m, n) == (49, 83) else
             ("Lohnt sich nur, solange (m+1+n)r < mn." if total < original else
              "Hier wird mehr gespeichert als das Original: r ist zu gross.")),
    ]
    return out


def rang_k_approximation(A, k: int):
    """Aₖ = Σ σᵢuᵢvᵢᵀ über die k grössten Singulärwerte (numpy, für Bilder, Folie 7)."""
    import numpy as np

    A = np.asarray(A, dtype=float)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    k = max(0, min(int(k), len(s)))
    return (U[:, :k] * s[:k]) @ Vt[:k]


def testbild(m: int = 49, n: int = 83):
    """
    Erzeugtes Graustufenbild m×n (Werte 0 = schwarz … 1 = weiss) mit einem
    Buchstaben A wie auf Folie 6, dazu ein leichter Verlauf. Kein externes Bild.
    """
    import numpy as np

    y, x = np.mgrid[0:m, 0:n] / np.array([m - 1, n - 1])[:, None, None]
    y = y * (m / n)                                         # gleiche Einheit in x und y
    h = m / n

    def strich(x0, y0, x1, y1, dicke):
        """1 im Strich, 0 ausserhalb, mit weicher Kante (wie ein geglättetes Pixelbild)."""
        px, py = x - x0, y - y0
        dx, dy = x1 - x0, y1 - y0
        t = np.clip((px * dx + py * dy) / (dx * dx + dy * dy), 0, 1)
        d = np.hypot(px - t * dx, py - t * dy)
        return np.clip((dicke - d) / (0.012 * h) + 0.5, 0, 1)

    oben, unten = 0.12 * h, 0.9 * h
    tinte = np.maximum.reduce([strich(0.5, oben, 0.32, unten, 0.045 * h),
                               strich(0.5, oben, 0.68, unten, 0.045 * h),
                               strich(0.39, 0.62 * h, 0.61, 0.62 * h, 0.035 * h)])
    rauschen = np.random.default_rng(12).normal(0, 0.02, (m, n))   # Papierkorn: voller Rang wie Folie 7
    return np.clip((0.92 - 0.12 * x) * (1 - tinte) + 0.05 * tinte + rauschen, 0, 1)
