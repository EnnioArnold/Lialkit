#!/usr/bin/env python3
"""
Eigenwerte, Eigenvektoren und die Spektralzerlegung (SW 10).

Gesucht sind Vektoren x ≠ 0 mit A x = λ x (Folie 7). Das geht in zwei
Schritten (Folie 8):

1. Die Eigenwerte sind die Lösungen der charakteristischen Gleichung
   det(A − λI) = 0 (bei einer n×n-Matrix eine Gleichung n-ten Grades).
2. Zu jedem Eigenwert λi ist der Eigenvektor xi die nichttriviale Lösung
   von (A − λi I) x = 0 — hier mit dem Gauss-Verfahren aus SW 2.

Das Polynom wird exakt aufgestellt. Rationale Nullstellen bleiben Brüche,
irrationale stehen in Wurzelform (2 ± √2) und werden zum Weiterrechnen als
Gleitkommazahl (vier Stellen) gezeigt. Eigenvektoren sind wie in Folien und
Lösungen auf die Länge 1 normiert, z. B. x1 = 1/√2 · (1, 1)ᵀ; die Richtung
dazu (1, 1)ᵀ bleibt exakt.

Für symmetrische Matrizen (Folie 14) sind die Eigenwerte reell und die
Eigenvektoren orthonormal, darum gilt A = V Λ Vᵀ = Σ λi xi xiᵀ
(Spektralzerlegung, Folien 19–23).
"""

from __future__ import annotations

import math
from fractions import Fraction

from .core import Matrix, Num, Vector
from .render import Result, Step, tex_number
from .solving import gauss_jordan

L = r"\lambda"


def _mat(A) -> Matrix:
    A = A if isinstance(A, Matrix) else Matrix(A)
    A = A.coefficients() if A.augmented else A
    if not A.is_square():
        raise ValueError("Eigenwerte gibt es nur für quadratische Matrizen")
    return A


def _float_vec(werte) -> Vector:
    """Vektor mit Gleitkomma-Einträgen: wird mit vier Stellen angezeigt, rechnet trotzdem mit."""
    v = Vector([0] * len(werte))
    v.values = [float(x) for x in werte]
    return v


def _float_mat(zeilen) -> Matrix:
    M = Matrix([[0] * len(zeilen[0]) for _ in zeilen])
    M.rows = [[float(x) for x in r] for r in zeilen]
    return M


# ==========================================================================
# Polynome (Koeffizienten, höchster Grad zuerst)
# ==========================================================================

def _padd(p, q):
    n = max(len(p), len(q))
    p, q = [Fraction(0)] * (n - len(p)) + list(p), [Fraction(0)] * (n - len(q)) + list(q)
    return [a + b for a, b in zip(p, q)]


def _pmul(p, q):
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return out


def _peval(p, x):
    acc = 0
    for c in p:
        acc = acc * x + c
    return acc


def _pdiv(p, r):
    """Polynomdivision durch (λ − r) (Horner); der Rest muss 0 sein."""
    out, acc = [], Fraction(0)
    for c in p[:-1]:
        acc = acc * r + c
        out.append(acc)
    return out


def _det_poly(M):
    """Determinante einer Matrix aus Polynomen, Laplace nach der ersten Zeile (SW 4)."""
    if len(M) == 1:
        return M[0][0]
    out = [Fraction(0)]
    for j, p in enumerate(M[0]):
        if not any(p):
            continue
        rest = [row[:j] + row[j + 1:] for row in M[1:]]
        term = _pmul(p, _det_poly(rest))
        out = _padd(out, term if j % 2 == 0 else [-c for c in term])
    return out


def poly_tex(p, var: str = L) -> str:
    """Polynom als LaTeX, z. B. \\lambda^2 - 4\\lambda + 3."""
    grad, teile = len(p) - 1, []
    for i, c in enumerate(p):
        k = grad - i
        if c == 0:
            continue
        mag = abs(c)
        pot = "" if k == 0 else var if k == 1 else f"{var}^{k}"
        zahl = tex_number(mag) if (mag != 1 or k == 0) else ""
        teile.append(("-" if c < 0 else "+", zahl + pot))
    if not teile:
        return "0"
    s = ("-" if teile[0][0] == "-" else "") + teile[0][1]
    return s + "".join(f" {v} {t}" for v, t in teile[1:])


# ==========================================================================
# Nullstellen
# ==========================================================================

def _teiler(n: int):
    n = abs(n)
    return [d for d in range(1, n + 1) if n % d == 0] if n else [0]


def _rationale_nullstelle(p):
    """Eine rationale Nullstelle ±(Teiler von a0)/(Teiler von an), sonst None."""
    if p[-1] == 0:
        return Fraction(0)
    nenner = math.lcm(*[c.denominator for c in p])
    ganz = [int(c * nenner) for c in p]
    if max(abs(ganz[0]), abs(ganz[-1])) > 10 ** 7:    # shortcut: Teilersuche wäre zu langsam, weiter mit Gleitkomma
        return None
    for q in _teiler(ganz[0]):
        for d in _teiler(ganz[-1]):
            for r in (Fraction(d, q), Fraction(-d, q)):
                if _peval(p, r) == 0:
                    return r
    return None


def _wurzel(D: Fraction) -> tuple[Fraction, int]:
    """√D = k·√m mit m quadratfrei (D ≥ 0)."""
    if D == 0:
        return Fraction(0), 1
    z = D.numerator * D.denominator          # √(a/b) = √(a·b)/b
    k, m, f = 1, z, 2
    while f * f <= m:
        while m % (f * f) == 0:
            m //= f * f
            k *= f
        f += 1
    return Fraction(k, D.denominator), m


def wurzel_tex(D) -> str:
    """√D vereinfacht als LaTeX: \\sqrt{2}, 2\\sqrt{3}, \\frac{\\sqrt{5}}{2}."""
    k, m = _wurzel(Fraction(D))
    w = r"\sqrt{" + str(m) + "}" if m != 1 else ""
    if m == 1:
        return tex_number(k)
    if k.denominator == 1:
        return (str(k.numerator) if k != 1 else "") + w
    zaehler = (str(k.numerator) if k.numerator != 1 else "") + w
    return r"\frac{" + zaehler + "}{" + str(k.denominator) + "}"


class _EW:
    """Ein Eigenwert: Wert (Fraction, float oder complex) und seine exakte Schreibweise."""

    def __init__(self, wert, tex: str | None = None):
        self.wert = wert
        self.tex = tex or tex_number(wert)

    @property
    def exakt(self) -> bool:
        return isinstance(self.wert, Fraction)

    @property
    def reell(self) -> bool:
        return not isinstance(self.wert, complex)


def _nullstellen(p) -> tuple[list[_EW], list[Step]]:
    """Alle Nullstellen (mit Vielfachheit) und der Weg dorthin."""
    p = [Fraction(c) for c in p]
    if p[0] < 0:
        p = [-c for c in p]
    steps, wurzeln = [], []
    while len(p) > 3:
        r = _rationale_nullstelle(p)
        if r is None:
            break
        rest = _pdiv(p, r)
        steps.append(Step(
            "Nullstelle raten, Polynomdivision",
            detail=(f"{L} = {tex_number(r)}: \\quad ({poly_tex(p)}) : ({L} {'-' if r >= 0 else '+'} "
                    f"{tex_number(abs(r))}) = {poly_tex(rest)}"),
            note="Rationale Nullstellen teilen das Absolutglied; die Probe ergibt 0."))
        wurzeln.append(_EW(r))
        p = rest
    if len(p) == 2:
        wurzeln.append(_EW(-p[1] / p[0]))
    elif len(p) == 3:
        a, b, c = p
        mitte, D = -b / (2 * a), (b * b - 4 * a * c) / (4 * a * a)
        pq = (f"{L}_{{1,2}} = {tex_number(mitte)} \\pm \\sqrt{{{tex_number(mitte)}^2 "
              f"{'-' if c / a >= 0 else '+'} {tex_number(abs(c / a))}}}") if a == 1 else \
             f"{L}_{{1,2}} = {tex_number(mitte)} \\pm \\sqrt{{{tex_number(D)}}}"
        if D >= 0 and _wurzel(D)[1] == 1:
            w = _wurzel(D)[0]
            wurzeln += [_EW(mitte + w), _EW(mitte - w)]
            steps.append(Step("Quadratische Gleichung lösen (pq-Formel)",
                              detail=f"{pq} = {tex_number(mitte)} \\pm {tex_number(w)}"))
        elif D > 0:
            w = wurzel_tex(D)
            m0 = "" if mitte == 0 else tex_number(mitte) + " "
            wurzeln += [_EW(float(mitte) + math.sqrt(D), f"{m0}+ {w}" if m0 else w),
                        _EW(float(mitte) - math.sqrt(D), f"{m0}- {w}")]
            steps.append(Step("Quadratische Gleichung lösen (pq-Formel)",
                              detail=f"{pq} = {tex_number(mitte)} \\pm {w}",
                              note="Die Wurzel ist irrational: exakt in Wurzelform, "
                                   "zum Weiterrechnen auf vier Stellen gerundet."))
        else:
            w = wurzel_tex(-D)
            im = math.sqrt(-D)
            wurzeln += [_EW(complex(mitte, im), f"{tex_number(mitte)} + {w}\\,i"),
                        _EW(complex(mitte, -im), f"{tex_number(mitte)} - {w}\\,i")]
            steps.append(Step("Quadratische Gleichung lösen (pq-Formel)",
                              detail=f"{pq} = {tex_number(mitte)} \\pm {w}\\,i",
                              note="Unter der Wurzel steht etwas Negatives: keine reellen "
                                   "Eigenwerte. Keine Richtung bleibt erhalten (z. B. eine Drehung)."))
    elif len(p) > 3:
        import numpy as np
        for z in np.roots([float(c) for c in p]):
            if abs(z.imag) < 1e-12:
                wurzeln.append(_EW(float(z.real)))
            else:
                wurzeln.append(_EW(complex(z), f"{tex_number(float(z.real))} "
                                              f"{'+' if z.imag > 0 else '-'} {tex_number(abs(float(z.imag)))}\\,i"))
        steps.append(Step("Nullstellen numerisch",
                          detail=f"{poly_tex(p)} = 0",
                          note="Keine rationale Nullstelle: die Eigenwerte sind numerisch "
                               "bestimmt (vier Stellen)."))
    return wurzeln, steps


# ==========================================================================
# Charakteristisches Polynom (Folien 8, 9, 11)
# ==========================================================================

def _eintrag(a, diag: bool) -> str:
    if not diag:
        return tex_number(a)
    return f"-{L}" if a == 0 else f"{tex_number(a)} - {L}"


def a_minus_lambda_tex(A: Matrix) -> str:
    """A − λI als LaTeX-Matrix mit λ auf der Diagonalen."""
    zeilen = [" & ".join(_eintrag(A[i][j], i == j) for j in range(A.n)) for i in range(A.m)]
    return r"\begin{pmatrix}" + r" \\ ".join(zeilen) + r"\end{pmatrix}"


def _faktor_tex(werte: list[_EW], vorzeichen: int) -> str:
    """(λ − 3)(λ − 1), Vielfache als Potenz; bei ungeradem n mit Minus davor."""
    teile, gesehen = [], []
    for w in werte:
        if w.wert in gesehen:
            continue
        gesehen.append(w.wert)
        k = sum(1 for v in werte if v.wert == w.wert)
        r = w.wert
        f = L if r == 0 else f"({L} {'-' if r > 0 else '+'} {tex_number(abs(r))})"
        teile.append(f + (f"^{k}" if k > 1 else ""))
    return ("-" if vorzeichen < 0 else "") + "".join(teile)


class CharPolyResult(Result):
    title = "Charakteristische Gleichung"

    def __init__(self, A, koeffizienten, decimal=False):
        super().__init__(decimal)
        self.A, self.koeffizienten = A, koeffizienten
        self.tex = poly_tex(koeffizienten)
        self.summary = "det(A − λI) = 0 ist eine Gleichung n-ten Grades (Folie 8)."
        self.highlights = [(r"\det(A - \lambda I)", self.tex)]


def charakteristisches_polynom(A, decimal: bool = False) -> CharPolyResult:
    """
    det(A − λI) als exaktes Polynom (Koeffizienten höchster Grad zuerst).

    Folie 9: A = (2 1; 1 2) gibt (2 − λ)² − 1 = λ² − 4λ + 3.
    """
    A = _mat(A)
    M = [[[Fraction(-1), A[i][j]] if i == j else [A[i][j]] for j in range(A.n)]
         for i in range(A.n)]
    p = _det_poly(M)
    p = p[next((i for i, c in enumerate(p) if c != 0), len(p) - 1):]
    out = CharPolyResult(A, p, decimal)
    if A.n == 2:
        a, b, c, d = A[0][0], A[0][1], A[1][0], A[1][1]
        da, dd = _eintrag(a, True), _eintrag(d, True)
        prod = f"({da})^2" if a == d else f"({da})({dd})"
        bc = (f"{tex_number(b)}^2" if b >= 0 else f"({tex_number(b)})^2") if b == c else \
             f"{tex_number(b)} \\cdot {tex_number(c) if c >= 0 else '(' + tex_number(c) + ')'}"
        weg = f"{prod} - {bc} = "
    else:
        weg = ""
    out.steps = [
        Step("A − λI aufstellen", detail=f"A - {L} I = {a_minus_lambda_tex(A)}",
             items=[("A", A)], note="λ wird auf der Diagonalen abgezogen (Folie 9)."),
        Step("Determinante ausrechnen",
             detail=f"\\det(A - {L} I) = {weg}{out.tex}",
             note="" if A.n == 2 else "Laplace-Entwicklung nach der ersten Zeile (SW 4)."),
    ]
    return out


# ==========================================================================
# Eigenwerte und Eigenvektoren (Folien 7–12, 14, 16, 17)
# ==========================================================================

def _primitiv(werte) -> list[Fraction]:
    """Kleinster ganzzahliger Vektor gleicher Richtung, erster Eintrag ≠ 0 positiv."""
    werte = [Fraction(w) for w in werte]
    n = math.lcm(*[w.denominator for w in werte])
    ganz = [int(w * n) for w in werte]
    g = math.gcd(*ganz) or 1
    ganz = [x // g for x in ganz]
    if next(x for x in ganz if x != 0) < 0:
        ganz = [-x for x in ganz]
    return [Fraction(x) for x in ganz]


def _normiert(v: list) -> tuple[Vector, str]:
    """(x / |x|, LaTeX wie auf den Folien: \\frac{1}{\\sqrt{2}}(1, 1)^T)."""
    if any(isinstance(c, float) for c in v):
        n = math.sqrt(sum(c * c for c in v))
        x = _float_vec([c / n for c in v])
        return x, "(" + ", ".join(tex_number(c) for c in x.values) + ")^T"
    q = sum(c * c for c in v)
    k, m = _wurzel(q)
    roh = "(" + ", ".join(tex_number(c) for c in v) + ")^T"
    if m == 1:
        x = Vector([c / k for c in v])
        return x, "(" + ", ".join(tex_number(c) for c in x.values) + ")^T"
    n = math.sqrt(q)
    return _float_vec([float(c) / n for c in v]), r"\frac{1}{" + wurzel_tex(q) + "}" + roh


def _gram_schmidt(basis):
    """Orthogonale Basis desselben Raums (exakt), für mehrfache Eigenwerte symmetrischer Matrizen."""
    out = []
    for v in basis:
        w = list(v)
        for u in out:
            f = sum(a * b for a, b in zip(w, u)) / sum(a * a for a in u)
            w = [a - f * b for a, b in zip(w, u)]
        out.append(_primitiv(w))
    return out


def _nullraum_numerisch(A: Matrix, lam: float, anzahl: int):
    import numpy as np
    B = np.array([[float(v) for v in r] for r in A.rows]) - lam * np.eye(A.n)
    _, s, vt = np.linalg.svd(B)
    tol = 1e-9 * max(1.0, float(s[0]))
    k = max(1, min(anzahl, sum(1 for x in s if x < tol) or 1))
    out = []
    for row in vt[A.n - k:]:
        row = [float(c) for c in row]
        if next(c for c in row if abs(c) > 1e-12) < 0:
            row = [-c for c in row]
        out.append([0.0 if abs(c) < 1e-12 else c for c in row])
    return out


class EigenResult(Result):
    title = "Eigenwerte und Eigenvektoren"

    def __init__(self, A, polynom, werte, richtungen, vektoren, decimal=False):
        super().__init__(decimal)
        self.A, self.polynom = A, polynom
        self._werte = werte
        self.eigenwerte = [w.wert for w in werte]
        self.eigenwerte_tex = [w.tex for w in werte]
        self.richtungen = richtungen          # ganzzahlig, exakt (bei rationalem λ)
        self.eigenvektoren = vektoren          # auf Länge 1 normiert
        self.symmetrisch = A.is_symmetric()
        self.summary = "A x = λ x: x behält unter A seine Richtung, λ ist der Streckfaktor (Folie 7)."

    @property
    def diagonalisierbar(self) -> bool:
        return all(x is not None for x in self.eigenvektoren)

    @property
    def V(self) -> Matrix | None:
        """Die Eigenvektoren als Spalten (Folie 20), in der Reihenfolge der Eigenwerte."""
        if not self.diagonalisierbar:
            return None
        n = self.A.n
        zeilen = [[x[i] for x in self.eigenvektoren] for i in range(n)]
        if any(isinstance(c, float) for r in zeilen for c in r):
            return _float_mat(zeilen)
        return Matrix(zeilen)

    @property
    def Lambda(self) -> Matrix | None:
        """Λ = diag(λ1, …, λn) (Folie 20)."""
        if not all(w.reell for w in self._werte):
            return None
        n = self.A.n
        zeilen = [[self.eigenwerte[i] if i == j else 0 for j in range(n)] for i in range(n)]
        return _float_mat(zeilen) if any(not w.exakt for w in self._werte) else Matrix(zeilen)


def eigenwerte(A, absteigend: bool = True, decimal: bool = False) -> EigenResult:
    """
    Eigenwerte und (auf Länge 1 normierte) Eigenvektoren mit Rechenweg.

    Reihenfolge wie in Folien und Lösungen λ1 ≥ λ2 ≥ …; `absteigend=False`
    ordnet aufsteigend (Lösung 6). Folie 9/10: A = (2 1; 1 2) gibt λ1 = 3,
    x1 = (1, 1)ᵀ und λ2 = 1, x2 = (1, −1)ᵀ.

    Rationale Eigenwerte: Eigenvektor exakt mit Gauss aus (A − λi I) x = 0.
    Irrationale: Wurzelform im Rechenweg, Eigenvektor numerisch (vier Stellen).
    Komplexe Eigenwerte werden genannt, aber ohne Eigenvektor.
    """
    A = _mat(A)
    cp = charakteristisches_polynom(A)
    werte, wege = _nullstellen(cp.koeffizienten)
    reell = sorted((w for w in werte if w.reell), key=lambda w: float(w.wert),
                   reverse=absteigend)
    werte = reell + [w for w in werte if not w.reell]
    steps = list(cp.steps)
    if all(w.exakt for w in werte) and A.n > 1:
        steps.append(Step("Charakteristische Gleichung faktorisieren",
                          detail=f"\\det(A - {L} I) = {cp.tex} = "
                                 f"{_faktor_tex(werte, (-1) ** A.n)} = 0"))
    steps += wege
    steps.append(Step("Eigenwerte",
                      detail=", \\quad ".join(f"{L}_{i + 1} = {w.tex}" for i, w in enumerate(werte)),
                      note="Reihenfolge " + ("λ1 ≥ λ2 ≥ … wie auf den Folien."
                                             if absteigend else "aufsteigend (wie Lösung 6).")))

    richtungen: list = [None] * len(werte)
    vektoren: list = [None] * len(werte)
    i = 0
    while i < len(werte):
        w = werte[i]
        k = sum(1 for v in werte if v.wert == w.wert)
        idx = [j for j, v in enumerate(werte) if v.wert == w.wert]
        name = f"λ{''.join('₀₁₂₃₄₅₆₇₈₉'[int(c)] for c in str(i + 1))} = {_text(w)}"
        if not w.reell:
            i += 1
            continue
        if w.exakt:
            B = A - Matrix.identity(A.n).scaled(w.wert)
            g = gauss_jordan(B, Vector([0] * A.n), weg=True)
            for s in g.steps:
                if s.title != "Rangkriterium":
                    steps.append(Step(f"{name}: {s.title}", s.detail, s.items, s.note))
            info = g.final.analyze()
            basis = []
            for f in info.get("free", []):
                v = [Fraction(0)] * A.n
                v[f] = Fraction(1)
                for c, (_, koeff) in info["terms"].items():
                    v[c] = koeff.get(f, Fraction(0))
                basis.append(v)
            if A.is_symmetric() and len(basis) > 1:
                basis = _gram_schmidt(basis)
            else:
                basis = [_primitiv(v) for v in basis]
        else:
            steps.append(Step(f"{name}: (A − λI) x = 0 numerisch lösen",
                              detail=f"(A - {L} I)\\,x = 0",
                              note="λ ist irrational; der Eigenvektor ist auf vier Stellen gerundet."))
            basis = _nullraum_numerisch(A, float(w.wert), k)
        teile = []
        for j, v in zip(idx, basis):
            x, tex = _normiert(v)
            richtungen[j] = Vector(v) if w.exakt else x
            vektoren[j] = x
            teile.append(f"x_{{{j + 1}}} = {tex}")
        if len(basis) < k:
            steps.append(Step(f"{name}: zu wenige Eigenvektoren",
                              note=f"λ ist {k}-fache Nullstelle, hat aber nur {len(basis)} "
                                   "unabhängige Eigenvektoren: A ist nicht diagonalisierbar."))
        if basis:
            frei = "t" if len(basis) == 1 else ", ".join(f"t_{m + 1}" for m in range(len(basis)))
            steps.append(Step(
                f"{name}: Eigenvektor" + ("en" if len(basis) > 1 else ""),
                detail=(f"x = {frei} \\cdot ({', '.join(tex_number(c) for c in basis[0])})^T"
                        if len(basis) == 1 and w.exakt else "") +
                       (" \\quad " if len(basis) == 1 and w.exakt else "") + ", \\quad ".join(teile),
                note="Jedes Vielfache t ≠ 0 ist Eigenvektor; normiert auf die Länge 1 "
                     "wie in Folie 12 und den Lösungen." +
                     (" Mehrfacher Eigenwert der symmetrischen Matrix: mit Gram-Schmidt "
                      "orthogonal gewählt." if len(basis) > 1 and A.is_symmetric() else "")))
        i = idx[-1] + 1

    out = EigenResult(A, cp.koeffizienten, werte, richtungen, vektoren, decimal)
    # Probe A x = λ x
    probe = []
    for j, (w, v) in enumerate(zip(werte, richtungen)):
        if v is None:
            continue
        Av = [sum(a * b for a, b in zip(r, v.values)) for r in A.rows]
        ok = all(abs(float(a) - float(w.wert) * float(b)) < 1e-9 for a, b in zip(Av, v.values))
        probe.append(f"A x_{{{j + 1}}} = {L}_{{{j + 1}}} x_{{{j + 1}}}" + ("" if ok else r" \neq"))
    if probe:
        steps.append(Step("Probe", detail=", \\quad ".join(probe),
                          note="A xi = λi xi gilt für alle Eigenvektoren."))
    if out.symmetrisch and all(w.reell for w in werte) and out.diagonalisierbar:
        n = len(vektoren)
        orth = all(abs(sum(float(a) * float(b) for a, b in zip(vektoren[p], vektoren[q]))) < 1e-9
                   for p in range(n) for q in range(p + 1, n))
        steps.append(Step("Symmetrische Matrix (Folie 14)",
                          detail=r"x_i^T x_j = 0 \;(i \neq j), \quad |x_i| = 1",
                          note="Aᵀ = A: Eigenwerte reell, Eigenvektoren paarweise orthonormal."
                          if orth else "ACHTUNG: Eigenvektoren nicht orthogonal."))
    steps.append(_kontrolle(A, werte))
    out.steps = steps
    if any(not w.reell for w in werte):
        out.warnings.append("A hat keine (oder nicht nur) reelle Eigenwerte: dazu gibt es keine "
                            "reellen Eigenvektoren.")
    elif not out.diagonalisierbar:
        out.warnings.append("Nicht genug Eigenvektoren: A ist nicht diagonalisierbar.")
    out.highlights = [(f"{L}_{{{i + 1}}}", w.wert if w.exakt else w.tex) for i, w in enumerate(werte)]
    out.highlights += [(f"x_{{{i + 1}}}", _normiert(list(v.values))[1] if v is not None and
                        any(isinstance(c, Fraction) for c in v.values) else v)
                       for i, v in enumerate(richtungen) if v is not None]
    return out


def _text(w: _EW) -> str:
    from .render import tex_to_text
    return tex_to_text(w.tex)


def _summe(werte, op) -> tuple[object, str]:
    if all(w.exakt for w in werte):
        acc = Fraction(0 if op == "+" else 1)
        for w in werte:
            acc = acc + w.wert if op == "+" else acc * w.wert
        return acc, tex_number(acc)
    acc = 0 if op == "+" else 1
    for w in werte:
        acc = acc + w.wert if op == "+" else acc * w.wert
    if isinstance(acc, complex) and abs(acc.imag) < 1e-9:
        acc = acc.real
    return acc, (tex_number(acc) if isinstance(acc, float) else str(acc))


def _kontrolle(A: Matrix, werte) -> Step:
    """Folie 16/17: det(A) = Πλi und spur(A) = Σλi."""
    from .determinant import det
    d, sp = det(A).value, A.trace()
    s, s_tex = _summe(werte, "+")
    p, p_tex = _summe(werte, "*")
    ok = abs(complex(s) - float(sp)) < 1e-9 and abs(complex(p) - float(d)) < 1e-9
    def tx(w):
        return f"({w.tex})" if (w.tex.startswith("-") or " " in w.tex) else w.tex
    summe = " + ".join(tx(w) for w in werte)
    produkt = r" \cdot ".join(tx(w) for w in werte)
    return Step("Kontrolle mit Spur und Determinante (Folien 16, 17)",
                detail=(f"\\operatorname{{spur}}(A) = {tex_number(sp)} = "
                        f"{summe}"
                        f" = \\sum {L}_i, \\quad \\det(A) = {tex_number(d)} = "
                        f"{produkt} = \\prod {L}_i"),
                note="Stimmt." if ok else f"ACHTUNG: Σλ = {s_tex}, Πλ = {p_tex}.")


# ==========================================================================
# Eigenschaften der Eigenwerte (Folien 16, 17; Aufgaben 3, 4)
# ==========================================================================

class EigenschaftenResult(Result):
    title = "Eigenschaften der Eigenwerte"


def eigenwert_eigenschaften(A, k: int = 2, c=1, decimal: bool = False) -> EigenschaftenResult:
    """
    Was aus den Eigenwerten λi von A folgt, je nachgerechnet:
    spur(A) = Σλi, det(A) = Πλi (Folie 16), A + cI hat λi + c (Aufgabe 3),
    A^k hat λi^k mit denselben Eigenvektoren (Aufgabe 4), A⁻¹ hat 1/λi,
    Aᵀ dieselben λi, und bei einer Dreiecksmatrix stehen die λi auf der Diagonalen.
    """
    from .core import parse_number
    from .inverse import inverse
    A, c = _mat(A), parse_number(c)
    e = eigenwerte(A)
    lam = e.eigenwerte
    out = EigenschaftenResult(decimal)
    out.summary = "Eigenwerte abgeleiteter Matrizen folgen direkt aus denen von A."
    out.steps = [Step("Eigenwerte von A",
                      detail=", \\quad ".join(f"{L}_{i + 1} = {t}" for i, t in enumerate(e.eigenwerte_tex)),
                      items=[("A", A)]), _kontrolle(A, e._werte)]

    def vergleich(titel, B, erwartet, formel, note):
        ist = eigenwerte(B).eigenwerte
        ok = len(ist) == len(erwartet) and all(
            abs(a - b) < 1e-9 for a, b in zip(sorted(complex(x).real for x in ist),
                                              sorted(complex(x).real for x in erwartet)))
        out.steps.append(Step(titel, detail=formel, items=[("", B)],
                              note=note + (" Nachgerechnet: stimmt." if ok else " ACHTUNG: weicht ab.")))
        return ok

    I = Matrix.identity(A.n)
    vergleich(f"A + {tex_number(c)}I (Aufgabe 3)", A + I.scaled(c), [x + c for x in lam],
              f"(A + cI)\\,x = (\\lambda + c)\\,x",
              f"Gleiche Eigenvektoren, Eigenwerte um {c} verschoben.")
    Ak = A.power(k)
    vergleich(f"A^{k} (Aufgabe 4)", Ak, [x ** k for x in lam],
              f"A^{k} x = \\lambda^{k} x, \\quad \\sum \\lambda_i^{k} = \\operatorname{{spur}}(A^{k}) = "
              f"{tex_number(Ak.trace())}",
              "Gleiche Eigenvektoren, Eigenwerte hoch k.")
    if all(x != 0 for x in lam):
        vergleich("A⁻¹", inverse(A).inverse, [1 / x for x in lam],
                  r"A^{-1} x = \frac{1}{\lambda}\,x", "Gleiche Eigenvektoren, Kehrwerte der Eigenwerte.")
    else:
        out.steps.append(Step("A⁻¹", note="Ein Eigenwert ist 0, darum ist det(A) = 0 und A nicht invertierbar."))
    vergleich("Aᵀ", A.T, lam, r"\det(A^T - \lambda I) = \det(A - \lambda I)",
              "Gleiche Eigenwerte (die Eigenvektoren können andere sein).")
    if A.is_triangular() or A.is_triangular(lower=True):
        out.steps.append(Step("Dreiecksmatrix", detail=", ".join(tex_number(A[i][i]) for i in range(A.n)),
                              note="det(A − λI) ist das Produkt der Diagonale: die Eigenwerte "
                                   "stehen direkt auf der Diagonalen."))
    out.highlights = [(f"{L}_{{{i + 1}}}", w if isinstance(w, Fraction) else t)
                      for i, (w, t) in enumerate(zip(lam, e.eigenwerte_tex))]
    return out


# ==========================================================================
# Spektralzerlegung (Folien 19–23)
# ==========================================================================

class SpektralResult(Result):
    title = "Spektralzerlegung"

    def __init__(self, eigen: EigenResult, terme, decimal=False):
        super().__init__(decimal)
        self.eigen, self.A = eigen, eigen.A
        self.eigenwerte, self.eigenvektoren = eigen.eigenwerte, eigen.eigenvektoren
        self.V, self.Lambda = eigen.V, eigen.Lambda
        self.terme = terme                  # die Rang-1-Matrizen xi xiᵀ
        self.summary = "A = V Λ Vᵀ = Σ λi xi xiᵀ (Folie 22)."


def _wie(V: Matrix, M: Matrix) -> Matrix:
    """Produkt mit einem genäherten V wieder als Gleitkomma anzeigen."""
    return _float_mat(M.rows) if isinstance(V[0][0], float) else M


def _rang1(v, exakt: bool):
    """xi xiᵀ zum (unnormierten) v: v vᵀ / vᵀv, exakt wenn v rational ist."""
    if exakt:
        q = sum(c * c for c in v)
        return Matrix([[a * b / q for b in v] for a in v])
    q = sum(float(c) ** 2 for c in v)
    return _float_mat([[float(a) * float(b) / q for b in v] for a in v])


def spektralzerlegung(A, absteigend: bool = True, decimal: bool = False) -> SpektralResult:
    """
    A = V Λ Vᵀ = λ1 x1 x1ᵀ + … + λn xn xnᵀ für eine symmetrische Matrix.

    Folie 23: A = (1 3; 3 1) = 4·(1/2 1/2; 1/2 1/2) − 2·(1/2 −1/2; −1/2 1/2).
    Die Rang-1-Matrizen xi xiᵀ sind exakt, auch wenn xi selbst √ enthält.
    """
    A = _mat(A)
    if not A.is_symmetric():
        raise ValueError("Die Spektralzerlegung gibt es hier nur für symmetrische Matrizen (Aᵀ = A, Folie 14).")
    e = eigenwerte(A, absteigend=absteigend)
    terme = [_rang1(list(v.values), isinstance(w, Fraction))
             for w, v in zip(e.eigenwerte, e.richtungen)]
    out = SpektralResult(e, terme, decimal)
    V, Lam = e.V, e.Lambda
    n = A.n
    summe = terme[0].scaled(0) if all(isinstance(w, Fraction) for w in e.eigenwerte) else None
    if summe is not None:
        for w, T in zip(e.eigenwerte, terme):
            summe = summe + T.scaled(w)
    else:
        summe = _float_mat([[sum(float(w) * float(T[i][j]) for w, T in zip(e.eigenwerte, terme))
                             for j in range(n)] for i in range(n)])
    VtV = V.T @ V
    ok_orth = all(abs(float(VtV[i][j]) - (i == j)) < 1e-9 for i in range(n) for j in range(n))
    ok = all(abs(float(summe[i][j]) - float(A[i][j])) < 1e-9 for i in range(n) for j in range(n))
    xs = ", ".join(f"x_{i + 1}" for i in range(n))
    out.steps = [Step("Eigenwerte und Eigenvektoren",
                      detail=", \\quad ".join(f"{L}_{i + 1} = {t}" for i, t in enumerate(e.eigenwerte_tex)),
                      note="Rechenweg: eigenwerte(A). Die Reihenfolge in V und Λ ist wichtig (Folie 20).")]
    out.steps += [Step("Matrizen V und Λ (Folie 20)", detail=f"V = ({xs}), \\quad \\Lambda = "
                       f"\\operatorname{{diag}}({', '.join(f'{L}_{i + 1}' for i in range(n))})",
                       items=[("V", V), (r"\Lambda", Lam)]),
                  Step("A V = V Λ (Folie 19)", detail=r"A\,(x_1, x_2) = (x_1, x_2)\,\Lambda" if n == 2
                       else r"A V = V \Lambda", items=[("AV", _wie(V, A @ V)), (r"V\Lambda", _wie(V, V @ Lam))]),
                  Step("V ist orthogonal: V⁻¹ = Vᵀ (Folie 21)", detail=r"V^T V = I \;\Rightarrow\; A = V \Lambda V^T",
                       note="Stimmt." if ok_orth else "ACHTUNG: VᵀV ≠ I.")]
    for i, (w, t, T) in enumerate(zip(e.eigenwerte, e.eigenwerte_tex, terme)):
        out.steps.append(Step(f"Rang-1-Matrix x{i + 1} x{i + 1}ᵀ (Folie 22)",
                              detail=f"{L}_{{{i + 1}}}\\, x_{{{i + 1}}} x_{{{i + 1}}}^T = {t} \\cdot x_{{{i + 1}}} x_{{{i + 1}}}^T",
                              items=[(f"x_{{{i + 1}}} x_{{{i + 1}}}^T", T)]))
    out.steps.append(Step("Kontrolle: Summe = A (Folie 23)",
                          detail=" + ".join(f"{L}_{i + 1} x_{i + 1} x_{i + 1}^T" for i in range(n)) + " = A",
                          items=[("", summe)], note="Stimmt." if ok else "ACHTUNG: Summe ≠ A."))
    out.highlights = [("V", V), (r"\Lambda", Lam)] + [
        (f"{L}_{{{i + 1}}} x_{{{i + 1}}} x_{{{i + 1}}}^T", T.scaled(w) if isinstance(w, Fraction) else
         _float_mat([[float(w) * float(c) for c in r] for r in T.rows]))
        for i, (w, T) in enumerate(zip(e.eigenwerte, terme))]
    return out
