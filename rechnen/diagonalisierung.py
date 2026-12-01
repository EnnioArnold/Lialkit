#!/usr/bin/env python3
"""
Diagonalisierung, Spektralsatz (SW 11).

Positiv definite Matrizen (Folien 8 bis 10, Aufgaben 1 und 2): quadratische
Form xᵀAx, Pivots, oben-links Determinanten, Eigenwerte. Diagonalisierung
A = VΛV⁻¹ bzw. Λ = V⁻¹AV mit der Eigenvektormatrix V und der Eigenwertmatrix Λ
(Folie 12, Aufgabe 3); fehlen Eigenvektoren, die Jordan-Form A = MJM⁻¹
(Folie 15); keine reellen Eigenwerte (Aufgabe 4). Ähnliche Matrizen
B = M⁻¹AM (Folien 17/18, Aufgaben 5/6). Potenzen Aᵏ = VΛᵏV⁻¹ und
uₖ = Aᵏu₀ = VΛᵏc mit c = V⁻¹u₀ (Folien 20 bis 25, Aufgabe 7, Fibonacci).
Markov-Matrizen (Folien 26/27). Matrixprodukt auf drei Arten (Aufgabe 8).

Eigenwerte werden in absteigender Reihenfolge λ₁ ≥ λ₂ ≥ … geführt, wie in den
Lösungen. Rationale Eigenwerte und Eigenvektoren sind exakt (Brüche), Eigen-
vektoren ganzzahlig mit positivem ersten Eintrag (x₁ = [1, 2]ᵀ statt 1/√5·[1, 2]ᵀ;
die normierte Form steht im Rechenweg). Irrationale Eigenwerte (Fibonacci)
werden dezimal gerechnet.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

from .core import MINUS, Matrix, Num, Vector, fmt, parse_number
from .render import Result, Step, tex_number

__all__ = ["PositivDefinitResult", "DiagonalisierungResult", "AehnlichResult",
           "PotenzResult", "MarkovResult", "quadratische_form", "positiv_definit",
           "diagonalisieren", "aehnlich", "potenz", "markov",
           "matrixprodukt_drei_arten", "FIBONACCI_A", "PAGERANK_A"]

F = Fraction
FIBONACCI_A = Matrix([[1, 1], [1, 0]])                       # Folie 23
PAGERANK_A = Matrix([[0, 0, 1, "1/2"], ["1/3", 0, 0, 0],     # Folie 26
                     ["1/3", "1/2", 0, "1/2"], ["1/3", "1/2", 0, 0]])
_TOL = 1e-9


def _mat(A) -> Matrix:
    A = A if isinstance(A, Matrix) else Matrix(A)
    return A.coefficients() if A.augmented else A


def _quadratisch(A) -> Matrix:
    A = _mat(A)
    if not A.is_square():
        raise ValueError("Dafür braucht es eine quadratische n × n-Matrix")
    return A


def _diag(werte) -> Matrix:
    n = len(werte)
    return Matrix([[werte[i] if i == j else 0 for j in range(n)] for i in range(n)])


def _spalten(vs) -> Matrix:
    return Matrix([[v[i] for v in vs] for i in range(len(vs[0]))])


# ==========================================================================
# Eigenwerte und Eigenvektoren
# shortcut: dupliziert SW10-Eigenwertrechnung, nach Merge auf rechnen/eigen.py umstellen
# ==========================================================================

def _charpoly(A: Matrix) -> list[Num]:
    """Koeffizienten von det(λI − A) = λⁿ + c₁λⁿ⁻¹ + … + cₙ (Faddeev-LeVerrier, exakt)."""
    n, I = A.m, Matrix.identity(A.m)
    M, c = Matrix.zeros(n, n), [F(1)]
    for k in range(1, n + 1):
        M = A @ M + I.scaled(c[-1])
        c.append(-(A @ M).trace() / k)
    return c


def _p(c, x):
    out = 0
    for a in c:
        out = out * x + a
    return out


def _eigenwerte(A: Matrix) -> list:
    """Eigenwerte absteigend; exakt (Fraction) wenn rational, sonst float, complex am Schluss."""
    import numpy as np
    c = _charpoly(A)
    reell, komplex = [], []
    for r in np.roots([float(a) for a in c]):
        if abs(r.imag) > 1e-6:
            komplex.append(complex(r))
            continue
        q = F(float(r.real)).limit_denominator(10 ** 6)
        reell.append(q if _p(c, q) == 0 else float(r.real))
    return sorted(reell, key=float, reverse=True) + sorted(komplex, key=lambda z: -z.imag)


def _nullraum(N: Matrix) -> list[Vector]:
    """Basis von N(N), ganzzahlig, erster Eintrag ungleich 0 positiv."""
    R = N.rref()
    piv = {c: r for r, c in R.pivots()}
    out = []
    for f in (c for c in range(R.n) if c not in piv):
        x = [F(0)] * R.n
        x[f] = F(1)
        for c, r in piv.items():
            x[c] = -R.rows[r][f]
        mult = math.lcm(*(v.denominator for v in x))
        x = [v * mult for v in x]
        g = math.gcd(*(int(v) for v in x)) or 1
        s = -1 if next(v for v in x if v != 0) < 0 else 1
        out.append(Vector([v * s / g for v in x]))
    return out


def _eigenvektor_float(A: Matrix, lam: float) -> Vector:
    """Eigenvektor zu irrationalem λ (SVD), skaliert auf letzten Eintrag 1 wie x = [λ, 1]ᵀ (Folie 23)."""
    import numpy as np
    N = np.array([[float(v) for v in r] for r in A.rows]) - lam * np.eye(A.m)
    x = np.linalg.svd(N)[2][-1]
    k = next(v for v in reversed(x) if abs(v) > _TOL)
    return Vector([float(v / k) for v in x])


def _normiert(x: Vector) -> str:
    """'1/√5 · [1, 2]ᵀ' wie in den Lösungen."""
    s = x.norm_squared()
    eintraege = "[" + ", ".join(fmt(v) for v in x) + "]ᵀ"
    if not all(isinstance(v, F) for v in x):
        return f"{eintraege} / {math.sqrt(float(s)):.4f}"
    r = math.isqrt(s.numerator) if s.denominator == 1 else None
    if r is not None and r * r == s:
        return "[" + ", ".join(fmt(v / r) for v in x) + "]ᵀ"
    return f"1/√{fmt(s)} · {eintraege}"


def _poly_text(c, var="λ") -> str:
    """Polynom in λ als Text, höchste Potenz zuerst."""
    n, out = len(c) - 1, ""
    sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    for i, a in enumerate(c):
        if a == 0:
            continue
        e = n - i
        pot = "" if e == 0 else var if e == 1 else var + str(e).translate(sup)
        mag = abs(a)
        body = fmt(mag) + pot if (mag != 1 or e == 0) else pot
        out += (("−" if a < 0 else "") if not out else (" − " if a < 0 else " + ")) + body
    return out or "0"


def _tex(s: str) -> str:
    """Text wie 'x₁² − 6/5λ' als LaTeX für `detail`."""
    sup, sub = "⁰¹²³⁴⁵⁶⁷⁸⁹", "₀₁₂₃₄₅₆₇₈₉"
    s = re.sub(f"[{sup}]+", lambda m: "^{" + "".join(str(sup.index(ch)) for ch in m.group()) + "}", s)
    s = re.sub(f"[{sub}]+", lambda m: "_{" + "".join(str(sub.index(ch)) for ch in m.group()) + "}", s)
    s = re.sub(r"(\d+)/(\d+)", r"\\tfrac{\1}{\2}", s)
    return s.replace("−", "-").replace("λ", "\\lambda ").replace("·", "\\cdot ").replace("√", "\\sqrt")


def _wert(z) -> str:
    if isinstance(z, complex):
        return f"{z.real:.4f} {'+' if z.imag >= 0 else MINUS} {abs(z.imag):.4f}·i"
    return fmt(z, decimal=isinstance(z, float))


# ==========================================================================
# Positiv definite Matrizen (Folien 8 bis 10, Aufgaben 1 und 2)
# ==========================================================================

def _x(i: int) -> str:
    return "x" + str(i + 1).translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))


def _summe(terme) -> str:
    """[(Koeffizient, Text)] → 'x₁² − 4x₁x₂ + 6x₂²'."""
    out = ""
    for k, t in terme:
        if k == 0:
            continue
        body = (fmt(abs(k)) if abs(k) != 1 else "") + t
        out += (("−" if k < 0 else "") if not out else (" − " if k < 0 else " + ")) + body
    return out or "0"


def quadratische_form(A) -> str:
    """xᵀAx ausmultipliziert, z. B. 'x₁² + 4x₁x₂ + 4x₂²' (Folie 8)."""
    A = _quadratisch(A)
    terme = []
    for i in range(A.n):
        terme.append((A[i][i], _x(i) + "²"))
        for j in range(i + 1, A.n):
            terme.append((A[i][j] + A[j][i], _x(i) + _x(j)))
    return _summe(terme)


class PositivDefinitResult(Result):
    title = "Positiv definit?"

    def __init__(self, d: dict, decimal: bool = False):
        super().__init__(decimal)
        self.__dict__.update(d)
        self.summary = f"A ist {self.art}."
        self.highlights = [("\\text{Pivots}", Vector(self.pivots)),
                           ("\\text{oben-links Determinanten}", Vector(self.oben_links_determinanten)),
                           ("x^T A x", self.quadratisch_ergaenzt)]

    def form(self, x) -> Num:
        """Wert der quadratischen Form xᵀAx (Folie 8: x = [−2, 1]ᵀ gibt 0)."""
        x = x if isinstance(x, Vector) else Vector(x)
        return x.dot((self.A @ x))


def positiv_definit(A, decimal: bool = False) -> PositivDefinitResult:
    """
    Prüft die Kriterien aus Aufgabe 2 für die reelle symmetrische Matrix A:
    1. alle Pivots positiv, 2. alle oben-links Determinanten positiv,
    3. alle Eigenwerte positiv, 4. xᵀAx > 0 für x ≠ 0 (quadratisch ergänzt).
    Aufgabe 2: positiv_definit([[1, -2], [-2, 6]]) → Pivots 1, 2;
    xᵀAx = (x₁ − 2x₂)² + 2x₂². Folie 8: [[1, 2], [2, 4]] ist positiv semi-definit.
    """
    from .determinant import det
    A = _quadratisch(A)
    if not A.is_symmetric():
        raise ValueError("Positiv definit ist nur für reelle symmetrische Matrizen erklärt (Folie 8)")
    n = A.n
    # Elimination ohne Zeilentausch: Pivots d_k und Zeilen von U ergeben xᵀAx = Σ d_k (…)²
    U = [r[:] for r in A.rows]
    pivots, quadrate, elim = [], [], []
    for k in range(n):
        d = U[k][k]
        pivots.append(d)
        if d == 0:
            break
        terme = [(F(1), _x(k))] + [(U[k][j] / d, _x(j)) for j in range(k + 1, n)]
        inner = _summe(terme)
        quadrate.append((d, f"({inner})²" if len(inner) > 3 else f"{inner}²"))
        for i in range(k + 1, n):
            f = U[i][k] / d
            if f:
                elim.append(f"R{i + 1} ← R{i + 1} {'−' if f > 0 else '+'} {fmt(abs(f))}·R{k + 1}")
            U[i] = [a - f * b for a, b in zip(U[i], U[k])]
    vollstaendig = len(quadrate) == n
    rest_null = all(v == 0 for r in U[len(quadrate):] for v in r[len(quadrate):])
    ergaenzt = _summe(quadrate) if (vollstaendig or rest_null) else "nicht ergänzbar (Pivot 0)"
    minoren = [det(Matrix([r[:k] for r in A.rows[:k]])).value for k in range(1, n + 1)]
    ew = _eigenwerte(A)
    if all(float(l) > _TOL for l in ew):
        art = "positiv definit"
    elif all(float(l) >= -_TOL for l in ew):
        art = "positiv semi-definit"
    elif all(float(l) < -_TOL for l in ew):
        art = "negativ definit"
    else:
        art = "indefinit"
    d = dict(A=A, pivots=pivots, oben_links_determinanten=minoren, eigenwerte=ew,
             quadratische_form=quadratische_form(A), quadratisch_ergaenzt=ergaenzt,
             art=art, ist_positiv_definit=art == "positiv definit")
    out = PositivDefinitResult(d, decimal)
    t = lambda v: tex_number(v, decimal)  # noqa: E731
    ok = lambda xs: "alle > 0" if all(float(v) > _TOL for v in xs) else "nicht alle > 0"  # noqa: E731
    out.steps = [
        Step("Quadratische Form", detail="x^T A x = " + _tex(d["quadratische_form"]), items=[("A", A)],
             note="Man nennt xᵀAx eine quadratische Form (Folie 8)."),
        Step("1. Pivots", detail=", ".join(t(p) for p in pivots),
             note=("; ".join(elim) + ". " if elim else "") + f"Pivots {ok(pivots)}"
                  + ("" if vollstaendig else " (Pivot 0: Elimination bricht ab)") + "."),
        Step("2. Oben-links Determinanten", detail=", ".join(t(m) for m in minoren),
             note=(f"Für 2×2 (Aufgabe 1): a = {fmt(A[0][0])} > 0 und ac − b² = {fmt(minoren[-1])} > 0? "
                   if n == 2 else "") + f"Determinanten {ok(minoren)}."),
        Step("3. Eigenwerte", detail=", ".join(f"\\lambda_{i + 1} = {_wert(l)}" for i, l in enumerate(ew)),
             note=f"Spur = λ₁ + … + λₙ = {fmt(A.trace())}, det = λ₁·…·λₙ = {fmt(minoren[-1])} "
                  f"(Folie 13, Lösung 2). Eigenwerte {ok(ew)}."),
        Step("4. Quadratisch ergänzt", detail="x^T A x = " + _tex(ergaenzt),
             note="Die Faktoren vor den Quadraten sind die Pivots: xᵀAx > 0 für x ≠ 0 genau dann, "
                  "wenn alle Pivots > 0 sind."),
        Step("Ergebnis", note=f"A ist {art}."
             + (" Alle vier Eigenschaften treffen zu (Aufgabe 2)." if art == "positiv definit" else "")),
    ]
    return out


# ==========================================================================
# Diagonalisierung und Jordan-Form (Folien 12 bis 15, Aufgaben 3 und 4)
# ==========================================================================

def _komplex_text(A: Matrix, c) -> str:
    """2×2: λ₁,₂ = tr/2 ± √((tr/2)² − det), bei Quadratzahl als ·√−1 wie in Lösung 4."""
    if A.n != 2:
        return ""
    h, w = A.trace() / 2, c[2] - (A.trace() / 2) ** 2       # c[2] = det(A)
    out = f" Exakt: λ₁,₂ = {fmt(h)} ± √({fmt(-w)})"
    a, b = math.isqrt(w.numerator), math.isqrt(w.denominator)
    if a * a == w.numerator and b * b == w.denominator:
        out += f" = {fmt(h)} ± {fmt(F(a, b))}·√−1"
    return out + "."


class DiagonalisierungResult(Result):
    title = "Diagonalisierung"

    def __init__(self, d: dict, decimal: bool = False):
        super().__init__(decimal)
        self.__dict__.update(d)
        if self.komplex:
            self.summary = "Keine reellen Eigenwerte: A lässt sich reell nicht diagonalisieren."
            self.highlights = [(f"\\lambda_{i + 1}", _wert(l)) for i, l in enumerate(self.eigenwerte)]
        elif self.diagonalisierbar:
            self.summary = "A = VΛV⁻¹ und Λ = V⁻¹AV (Folie 12)."
            self.highlights = [("V", self.V), ("\\Lambda", self.Lambda), ("V^{-1}", self.V_inv)]
        else:
            self.summary = "Zu wenig Eigenvektoren: nur die Jordan-Form A = MJM⁻¹ (Folie 15)."
            self.highlights = [("M", self.M), ("J", self.J)]


def diagonalisieren(A, decimal: bool = False) -> DiagonalisierungResult:
    """
    Eigenwerte, Eigenvektoren und A = VΛV⁻¹ (Folie 12). Ohne vollständigen Satz
    von Eigenvektoren die Jordan-Form M⁻¹AM = J (Folie 15), ohne reelle
    Eigenwerte nur die charakteristische Gleichung (Aufgabe 4).
    Aufgabe 3: diagonalisieren([[2, 1], [6, 1]]) → λ₁ = 4, λ₂ = −1,
    x₁ = [1, 2]ᵀ, x₂ = [1, −3]ᵀ.
    """
    from .inverse import inverse
    A = _quadratisch(A)
    n = A.n
    c = _charpoly(A)
    pol = [a * (-1) ** n for a in c]           # det(A − λI) = (−1)ⁿ det(λI − A)
    ew = _eigenwerte(A)
    komplex = any(isinstance(l, complex) for l in ew)
    exakt = all(isinstance(l, F) for l in ew)
    d = dict(A=A, charakteristisches_polynom=_poly_text(pol), eigenwerte=ew, komplex=komplex,
             diagonalisierbar=False, eigenvektoren=[], V=None, Lambda=None, V_inv=None,
             V_normiert=None, M=None, J=None, exakt=exakt)
    steps = [Step("Charakteristische Gleichung",
                  detail=f"\\det(A - \\lambda I) = {_tex(d['charakteristisches_polynom'])} = 0",
                  items=[("A", A)], note="Die Lösungen liefern die Eigenwerte (Folie 4).")]
    if komplex:
        steps.append(Step("Eigenwerte", detail=", ".join(f"\\lambda_{i + 1} = {_wert(l)}" for i, l in enumerate(ew)),
                          note="Die charakteristische Gleichung hat keine reellen Lösungen (Aufgabe 4): "
                               "es gibt keine reellen Eigenwerte und Eigenvektoren."
                               + _komplex_text(A, c)))
        if n == 2 and A.T @ A == Matrix.identity(2):
            phi = math.atan2(float(A[1][0]), float(A[0][0]))
            steps.append(Step("Deutung", note=(
                f"A ist orthogonal (AᵀA = I): eine Drehung um φ = {phi:.4f} rad = {math.degrees(phi):.4f}°. "
                "Kein reeller Vektor behält seine Richtung. TODO: Die Musterlösung nennt "
                "φ = arctan(−4/3) = −1.290 ≡ −68.162°; arctan(−4/3) ist aber −0.9273 rad = −53.13°.")))
        out = DiagonalisierungResult(d, True)
        out.steps = steps
        return out
    steps.append(Step("Eigenwerte", detail=", ".join(f"\\lambda_{i + 1} = {_wert(l)}" for i, l in enumerate(ew)),
                      note=f"Probe (Folie 13): Spur = {fmt(A.trace())} = Summe der Eigenwerte "
                           f"({_wert(sum(ew))}), det = Produkt der Eigenwerte ({_wert(math.prod(ew))})."))
    verschieden = list(dict.fromkeys(ew))
    vecs, eigen = [], []
    for lam in verschieden:
        N = A - Matrix.identity(n).scaled(lam) if exakt else None
        basis = _nullraum(N) if exakt else [_eigenvektor_float(A, lam)]
        eigen.append((lam, basis, ew.count(lam)))
        for x in basis:
            vecs.append((lam, x))
        steps.append(Step(f"Eigenvektor zu λ = {_wert(lam)}",
                          detail="(A - \\lambda I)\\,x = 0",
                          items=([("A - \\lambda I", N)] if exakt else []) + [("x", x) for x in basis],
                          note="Normiert: " + ", ".join(_normiert(x) for x in basis)
                               + (f". Nur {len(basis)} Eigenvektor(en) zum {ew.count(lam)}-fachen Eigenwert."
                                  if len(basis) < ew.count(lam) else ".")))
    d["eigenvektoren"] = [x for _, x in vecs]
    if len(vecs) == n:
        V = _spalten([x for _, x in vecs])
        Lam = _diag([l for l, _ in vecs])
        Vi = inverse(V).inverse
        Vn = _spalten([[float(v) / math.sqrt(float(x.norm_squared())) for v in x] for _, x in vecs])
        d.update(diagonalisierbar=True, V=V, Lambda=Lam, V_inv=Vi, V_normiert=Vn)
        probe = V @ Lam @ Vi
        steps.append(Step("Eigenvektor- und Eigenwertmatrix", detail="A = V\\Lambda V^{-1},\\quad \\Lambda = V^{-1} A V",
                          items=[("V", V), ("\\Lambda", Lam), ("V^{-1}", Vi)],
                          note=("Probe A = VΛV⁻¹ stimmt." if (probe == A or not exakt)
                                else "ACHTUNG: Probe schlägt fehl.")
                               + " Die Lösungen normieren die Spalten von V auf Länge 1; das ändert VΛV⁻¹ nicht."
                               + (" A ist symmetrisch: normiert ist V orthogonal, V⁻¹ = Vᵀ und A = VΛVᵀ (Notizen S. 4)."
                                  if A.is_symmetric() else " A ist nicht symmetrisch: die Eigenvektoren sind "
                                                           "nicht zwingend orthogonal (Lösung 3).")))
    else:
        # Jordan-Form: zu jedem fehlenden Eigenvektor eine Kette x, y mit (A − λI)y = x
        # shortcut: nur Jordan-Blöcke der Grösse ≤ 2, für grössere Blöcke Kette verlängern
        cols, diag, ober = [], [], []
        for lam, basis, alg in eigen:
            fehlt = alg - len(basis)
            N = A - Matrix.identity(n).scaled(lam)
            for x in basis:
                cols.append(x)
                diag.append(lam)
                ober.append(0)
                if fehlt:
                    info = Matrix.system(N, x).analyze()
                    if info["type"] == "none":
                        continue
                    y = info["x"] if info["type"] == "unique" else \
                        [info["terms"][k][0] if k in info["terms"] else F(0) for k in range(n)]
                    cols.append(Vector(y))
                    diag.append(lam)
                    ober.append(1)
                    fehlt -= 1
            if fehlt:
                raise ValueError("Jordan-Blöcke grösser als 2 × 2 werden noch nicht berechnet")
        M = _spalten(cols)
        J = Matrix([[diag[i] if i == j else (1 if j == i + 1 and ober[j] else 0) for j in range(n)]
                    for i in range(n)])
        d.update(M=M, J=J)
        steps.append(Step("Jordan-Form", detail="M^{-1} A M = J",
                          items=[("M", M), ("J", J)],
                          note="Nicht diagonalisierbar (Folie 15): J hat die Eigenwerte auf der Diagonale "
                               "und direkt darüber Einsen. Die Zusatzspalte y von M löst (A − λI)y = x. "
                               + ("Probe AM = MJ stimmt." if A @ M == M @ J else "ACHTUNG: Probe schlägt fehl.")))
    out = DiagonalisierungResult(d, decimal or not exakt)
    out.steps = steps
    return out


def _basis(A: Matrix):
    """(M, D) mit M⁻¹AM = D, D = Λ oder J."""
    r = diagonalisieren(A)
    if r.komplex:
        return r, None, None
    return r, (r.V if r.diagonalisierbar else r.M), (r.Lambda if r.diagonalisierbar else r.J)


# ==========================================================================
# Ähnliche Matrizen (Folien 17/18, Aufgaben 5/6)
# ==========================================================================

class AehnlichResult(Result):
    title = "Ähnliche Matrizen"

    def __init__(self, d: dict, decimal: bool = False):
        super().__init__(decimal)
        self.__dict__.update(d)
        self.summary = ("A und B sind ähnlich: B = M⁻¹AM." if self.aehnlich
                        else "A und B sind nicht ähnlich.")
        self.highlights = [("M", self.M)] if self.M is not None else []


def aehnlich(A, B, M=None, decimal: bool = False) -> AehnlichResult:
    """
    Sind A und B ähnlich, d. h. B = M⁻¹AM (Folie 17)? Vergleicht Spur,
    Determinante und Eigenwerte; mit M prüft es MB = AM (Lösung 5), ohne M
    sucht es eines über die Eigenvektoren: aus A = M_A D M_A⁻¹ und
    B = M_B D M_B⁻¹ folgt M = M_A M_B⁻¹ (D = Λ oder die Jordan-Form J).
    """
    from .determinant import det
    from .inverse import inverse
    A, B = _quadratisch(A), _quadratisch(B)
    if A.shape != B.shape:
        raise ValueError("A und B müssen gleich gross sein")
    rA, MA, DA = _basis(A)
    rB, MB, DB = _basis(B)
    steps = [Step("Spur und Determinante", items=[("A", A), ("B", B)],
                  detail=f"\\text{{tr}}(A) = {tex_number(A.trace())},\\ \\det(A) = {tex_number(det(A).value)}"
                         f"\\quad \\text{{tr}}(B) = {tex_number(B.trace())},\\ \\det(B) = {tex_number(det(B).value)}",
                  note="Spur = Summe, Determinante = Produkt der Eigenwerte (Folie 18)."),
             Step("Eigenwerte", note="A: " + ", ".join(_wert(l) for l in rA.eigenwerte)
                  + "; B: " + ", ".join(_wert(l) for l in rB.eigenwerte)
                  + ". Ähnliche Matrizen haben dieselben Eigenwerte (Folie 17).")]
    if M is not None:
        M = _mat(M)
        ja = det(M).value != 0 and M @ B == A @ M
        steps.append(Step("Probe MB = AM", items=[("M", M), ("MB", M @ B), ("AM", A @ M)],
                          note=("MB = AM und M ist invertierbar, also B = M⁻¹AM (Lösung 5)." if ja
                                else "MB ≠ AM oder M nicht invertierbar: dieses M passt nicht.")))
    elif rA.eigenwerte != rB.eigenwerte or rA.komplex or rB.komplex or DA != DB:
        ja = False if rA.eigenwerte != rB.eigenwerte or DA != DB else None
        steps.append(Step("Ergebnis", note=(
            "Verschiedene Eigenwerte oder verschiedene Jordan-Formen: nicht ähnlich." if ja is False
            else "Komplexe Eigenwerte: M wird hier nicht reell gesucht. TODO")))
    else:
        M = MA @ inverse(MB).inverse
        ja = inverse(M).inverse @ A @ M == B
        steps.append(Step("M aus den Eigenvektoren", detail="M = M_A M_B^{-1}",
                          items=[("M_A", MA), ("M_B", MB), ("D", DA), ("M", M)],
                          note="M_A⁻¹AM_A = D = M_B⁻¹BM_B, also B = (M_A M_B⁻¹)⁻¹ A (M_A M_B⁻¹). "
                               "M ist nicht eindeutig (jede Spalte von M_A darf skaliert werden). "
                               + ("Probe B = M⁻¹AM stimmt." if ja else "ACHTUNG: Probe schlägt fehl.")))
    out = AehnlichResult(dict(A=A, B=B, M=M, aehnlich=ja), decimal)
    out.steps = steps
    return out


# ==========================================================================
# Potenzen von Matrizen (Folien 20 bis 25, Aufgabe 7)
# ==========================================================================

def _formel(terme) -> str:
    """[(Koeffizient, λ)] → '5^k − 4^k' (λ = 1 wird zur Konstanten)."""
    out = []
    konst = sum((k for k, l in terme if l == 1), F(0))
    teile = [(k, l) for k, l in terme if l not in (0, 1) and k != 0]
    if konst:
        teile.insert(0, (konst, None))
    for k, l in teile:
        pot = "" if l is None else (f"({fmt(l)})^k" if l < 0 else f"{fmt(l)}^k")
        mag = abs(k)
        body = fmt(mag) if l is None else (pot if mag == 1 else f"{fmt(mag)}·{pot}")
        out.append((" − " if k < 0 else " + ") + body if out else ("−" if k < 0 else "") + body)
    return "".join(out) or "0"


class PotenzResult(Result):
    title = "Potenz einer Matrix"

    def __init__(self, d: dict, decimal: bool = False):
        super().__init__(decimal)
        self.__dict__.update(d)
        self.summary = f"A^{self.k} = VΛ^{self.k}V⁻¹ (Folie 21)."
        self.highlights = [(f"A^{{{self.k}}}", self.Ak)] + ([(f"u_{{{self.k}}}", self.uk)] if self.uk else [])


def potenz(A, k: int, u0=None, decimal: bool = False) -> PotenzResult:
    """
    Aᵏ = VΛᵏV⁻¹ = Σ (λᵢ)ᵏ xᵢyᵢᵀ (Folien 21/22) mit allgemeiner Formel in k
    (Aufgabe 7: [[5, 1], [0, 4]] → Aᵏ = [5^k, 5^k − 4^k; 0, 4^k]). Mit u₀ auch
    uₖ = Aᵏu₀ = VΛᵏc, c = V⁻¹u₀ (Folien 24/25; Fibonacci: potenz(FIBONACCI_A,
    100, [1, 0]) → u₁₀₀ = [F₁₀₁, F₁₀₀]).
    """
    A = _quadratisch(A)
    if not isinstance(k, int) or k < 0:
        raise ValueError("k muss eine natürliche Zahl sein")
    r = diagonalisieren(A)
    Ak = A.power(k)
    u0 = None if u0 is None else (u0 if isinstance(u0, Vector) else Vector(u0))
    uk = None if u0 is None else Ak @ u0
    d = dict(A=A, k=k, Ak=Ak, u0=u0, uk=uk, V=r.V, Lambda_k=None, V_inv=r.V_inv, c=None,
             formel=None, formel_u=None, diagonalisierbar=r.diagonalisierbar)
    steps = [Step("Idee", detail="A^k = V\\Lambda V^{-1} V\\Lambda V^{-1} \\cdots V\\Lambda V^{-1} = V\\Lambda^k V^{-1}",
                  items=[("A", A)], note="V⁻¹V = I fällt jedes Mal weg; Λᵏ enthält die k-ten Potenzen "
                                         "der Eigenwerte (Folie 21, Notizen S. 12).")]
    if not r.diagonalisierbar:
        steps.append(Step("Nicht diagonalisierbar", items=[(f"A^{{{k}}}", Ak)],
                          note="Ohne VΛV⁻¹ direkt multipliziert. Eigenvektoren von A bleiben Eigenvektoren "
                               "von Aᵏ, Eigenwerte λ werden zu λᵏ (Folien 20/21)."))
    else:
        ew = [r.Lambda[i][i] for i in range(A.n)]
        if r.exakt:
            Lk = _diag([l ** k for l in ew])
            d["Lambda_k"] = Lk
            V, Vi = r.V, r.V_inv
            d["formel"] = [[_formel([(V[i][j] * Vi[j][c], ew[j]) for j in range(A.n)]) for c in range(A.n)]
                           for i in range(A.n)]
            steps.append(Step("Formel in k", detail="A^k = V\\Lambda^k V^{-1} = \\sum_i (\\lambda_i)^k x_i y_i^T",
                              items=[("V", V), ("V^{-1}", Vi)],
                              note="Aᵏ = [" + "; ".join(", ".join(z) for z in d["formel"]) + "] (yᵢᵀ = Zeile i von V⁻¹)."))
            steps.append(Step(f"Für k = {k}", items=[(f"\\Lambda^{{{k}}}", Lk), (f"A^{{{k}}}", Ak)],
                              note="Probe: VΛᵏV⁻¹ = Aᵏ stimmt." if V @ Lk @ Vi == Ak else "ACHTUNG: Probe schlägt fehl."))
        else:
            fl = [float(l) for l in ew]
            steps.append(Step(f"Für k = {k}", items=[(f"A^{{{k}}}", Ak)],
                              note="Eigenwerte irrational (" + ", ".join(f"{l:.4f}" for l in fl)
                                   + "): VΛᵏV⁻¹ dezimal, Aᵏ exakt durch Multiplikation."))
        if u0 is not None:
            import numpy as np
            Vf = np.array([[float(v) for v in row] for row in r.V.rows])
            cf = np.linalg.solve(Vf, [float(v) for v in u0])
            c = (r.V_inv @ u0) if r.exakt else Vector([float(v) for v in cf])
            d["c"] = c
            if r.exakt:
                d["formel_u"] = [_formel([(c[j] * r.V[i][j], ew[j]) for j in range(A.n)]) for i in range(A.n)]
            steps.append(Step("u₀ in Eigenvektoren zerlegen", detail="u_0 = V c,\\quad c = V^{-1} u_0",
                              items=[("u_0", u0), ("c", c)],
                              note="uₖ = c₁(λ₁)ᵏx₁ + c₂(λ₂)ᵏx₂ + … (Folie 25)"
                                   + (": uₖ = [" + "; ".join(d["formel_u"]) + "]." if d["formel_u"] else ".")))
            steps.append(Step(f"u_{k}", detail=f"u_{{{k}}} = A^{{{k}}} u_0", items=[(f"u_{{{k}}}", uk)],
                              note=f"≈ [{', '.join(f'{float(v):.4g}' for v in uk)}]"))
    out = PotenzResult(d, decimal or not r.exakt)
    out.steps = steps
    return out


# ==========================================================================
# Markov-Matrizen (Folien 26/27)
# ==========================================================================

class MarkovResult(Result):
    title = "Markov-Matrix"

    def __init__(self, d: dict, decimal: bool = True):
        super().__init__(decimal)
        self.__dict__.update(d)
        self.summary = "Stationärer Vektor: Eigenvektor zum Eigenwert 1, Summe 1 (Folie 26)."
        self.highlights = [(f"x_{{{len(self.iterationen) - 1}}}", self.iterationen[-1]),
                           ("x_\\infty", self.stationaer)]


def markov(A, x0, schritte: int = 20, decimal: bool = True) -> MarkovResult:
    """
    Iteration xₖ₊₁ = Axₖ mit err = ‖xₖ₊₁ − xₖ‖ (Folie 27) und der exakte stationäre
    Vektor aus (A − I)x = 0 mit Summe 1. Folie 26: markov(PAGERANK_A, [1, 0, 0, 0])
    → x∞ = [12/31, 4/31, 9/31, 6/31] ≈ [0.387, 0.129, 0.290, 0.194].
    """
    A = _quadratisch(A)
    if any(v < 0 for r in A.rows for v in r) or any(s != 1 for s in (sum(A.column(c).values) for c in range(A.n))):
        raise ValueError("Markov-Matrix: alle Einträge ≥ 0 und jede Spaltensumme 1 (Folie 27)")
    x = x0 if isinstance(x0, Vector) else Vector(x0)
    xs, err = [x], []
    for _ in range(schritte):
        xn = A @ xs[-1]
        err.append((xn - xs[-1]).norm())
        xs.append(xn)
    basis = _nullraum(A - Matrix.identity(A.n))
    s = basis[0]
    stat = s.scaled(1 / sum(s.values))
    out = MarkovResult(dict(A=A, iterationen=xs, fehler=err, stationaer=stat), decimal)
    out.steps = [
        Step("Markov-Matrix", items=[("A", A)],
             note="Alle Einträge ≥ 0, jede Spalte summiert zu 1: der grösste Eigenwert ist λ = 1 (Folie 27)."),
        Step("Iteration", detail="x_{k+1} = A x_k", items=[("x_0", x), (f"x_{{{schritte}}}", xs[-1])],
             note="err = " + ", ".join(f"{e:.2e}" for e in err[:3]) + f", …, {err[-1]:.2e} (Folie 27)."),
        Step("Stationärer Vektor", detail="(A - I)\\,x = 0,\\quad \\textstyle\\sum x_i = 1",
             items=[("x_\\infty", stat)], note="Eigenvektor zum Eigenwert Eins (Folie 26)."),
    ]
    return out


# ==========================================================================
# Appendix: Matrixprodukt auf drei Arten (Aufgabe 8, Notizen S. 6/8)
# ==========================================================================

def matrixprodukt_drei_arten(A, B, decimal: bool = False) -> Result:
    """(0) Zeile mal Spalte, (1) zeilenweise, (2) Summe von Rang-1-Matrizen (dyadische Produkte)."""
    A, B = _mat(A), _mat(B)
    C = A @ B
    zeilen = [f"Zeile {i + 1} von AB = " + " + ".join(
        f"{fmt(A[i][j])}·[Zeile {j + 1} von B]" for j in range(A.n)) + " = ["
        + ", ".join(fmt(v) for v in C[i]) + "]" for i in range(A.m)]
    dyaden = [A.column(j).as_matrix() @ B.row(j).as_row() for j in range(A.n)]
    out = Result(decimal)
    out.title = "Matrixprodukt auf drei Arten"
    out.summary = "Dreimal dasselbe AB, nur anders zusammengezählt."
    out.steps = [
        Step("(0) Elementweise", detail="c_{ij} = [\\text{Zeile } i \\text{ von } A]\\,[\\text{Spalte } j \\text{ von } B]",
             items=[("A", A), ("B", B), ("AB", C)]),
        Step("(1) Zeilenweise", note="; ".join(zeilen) + "."),
        Step("(2) Summe von Rang-1-Matrizen", detail="AB = \\sum_j [\\text{Spalte } j \\text{ von } A][\\text{Zeile } j \\text{ von } B]",
             items=[(f"a_{j + 1} b_{j + 1}^T", D) for j, D in enumerate(dyaden)] + [("AB", C)],
             note="Jede Zeile eines Summanden ist ein Vielfaches derselben Zeile von B: Rang 1 (Lösung 8)."),
    ]
    out.highlights = [("AB", C)]
    out.dyaden = dyaden
    return out
