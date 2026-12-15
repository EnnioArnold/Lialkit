"""
Wolfram|Alpha-Prüfung für jede Rechner-Seite.

`PRUEFUNGEN[name]` liefert zu einer Rechnung eine Liste `WCheck`: die Anfrage an
Wolfram und die Zahlen, die lialkit selbst berechnet hat. Verglichen werden
nur Grössen, die eindeutig sind (Eigenwerte, Singulärwerte, Produkte, …);
Eigenvektoren und Singulärvektoren gibt es nur bis aufs Vorzeichen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

import lialkit_qt as Q
from lialkit.rechnen.core import Matrix, Vector, fmt

from .rechner import matrix, vektor, vektoren, zahlen


@dataclass
class WCheck:
    name: str
    query: str                  # Wolfram-Eingabe (Mathematica-Schreibweise)
    ours: list | bool           # Zahlen von lialkit (flach) oder ein Wahrheitswert
    sort: bool = False          # Reihenfolge egal (Eigenwerte)
    note: str = ""


# --------------------------------------------------------------------------
# Hilfen
# --------------------------------------------------------------------------

def flach(x) -> list[float]:
    """Matrix, Vektor, Liste oder Zahl als flache Liste von floats."""
    if isinstance(x, Matrix):
        return [v for r in x.rows for v in flach(list(r))]
    if isinstance(x, Vector):
        return flach(list(x.values))
    if isinstance(x, (list, tuple)):
        return [v for e in x for v in flach(e)]
    if isinstance(x, complex):
        raise ValueError("komplexe Zahlen")
    return [float(x)]


def lit(x) -> str:
    """Mathematica-Literal: Zahl, {…} oder {{…},{…}}."""
    if isinstance(x, Matrix):
        return "{" + ",".join(lit(list(r)) for r in x.rows) + "}"
    if isinstance(x, Vector):
        return lit(list(x.values))
    if isinstance(x, (list, tuple)):
        return "{" + ",".join(lit(e) for e in x) + "}"
    if isinstance(x, (int, Fraction)):
        return str(Fraction(x))
    x = float(x)
    return "0" if abs(x) < 1e-12 else f"{x:.12g}".replace("e", "*^")


def zahlen_aus(text: str) -> list[float]:
    """Alle Zahlen aus Wolframs Klartext, auch »1.2×10^-16«, »−3« und »3/4«."""
    t = text.replace("−", "-").replace("× 10^", "e").replace("×10^", "e").replace("*^", "e")
    out = []
    for m in re.finditer(r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)(?:\s*/\s*(\d+))?", t):
        a = float(m.group(1))
        out.append(a / int(m.group(2)) if m.group(2) else a)
    return out


def _eigenwerte(A) -> list[float]:
    from lialkit.rechnen import eigen
    return flach(eigen.eigenwerte(A).eigenwerte)


def _eig_query(A, ausdruck: str = "") -> str:
    return f"N[Eigenvalues[{ausdruck or lit(A)}]]"


def _matrix_flach(rows) -> list[float]:
    return flach(rows)


# --------------------------------------------------------------------------
# Die Prüfungen (Name der Rechnung -> Funktion(werte) -> [WCheck])
# --------------------------------------------------------------------------

def _gauss_ebenen(w):
    from lialkit.rechnen.solving import gauss_jordan
    Ab = matrix(w["Ab"], augmented=True)
    A = Matrix([list(r[:-1]) for r in Ab.rows])
    b = [r[-1] for r in Ab.rows]
    res = gauss_jordan(Ab, weg=False)
    x = getattr(res, "solution", None) or getattr(res, "x", None)
    checks = [WCheck("Determinante von A", f"Det[{lit(A)}]", flach(_det(A))),
              WCheck("Rang von A", f"MatrixRank[{lit(A)}]", [float(len(A.rref().pivots()))])]
    if x is not None and _det(A) != 0:
        checks.insert(0, WCheck("Lösung x", f"N[LinearSolve[{lit(A)},{lit(b)}]]", flach(x)))
    return checks


def _det(A):
    from lialkit.rechnen.determinant import det
    return det(A).value


def _linearkombination(w):
    vs, ks = vektoren(w["v"]), zahlen(w["k"])
    dim = len(vs[0])
    summe = [sum(k * v[i] for k, v in zip(ks, vs)) for i in range(dim)]
    expr = " + ".join(f"({k})*{lit(v)}" for k, v in zip(ks, vs))
    return [WCheck("Summe Σ λᵢvᵢ", f"N[{expr}]", flach(summe))]


def _kreuz(w):
    a, b = vektor(w["a"]), vektor(w["b"])
    return [WCheck("a × b", f"Cross[{lit(a)},{lit(b)}]", flach(a.cross(b))),
            WCheck("(a × b) · a", f"Cross[{lit(a)},{lit(b)}].{lit(a)}", [0.0])]


def _gerade_ebene(w):
    gp, gu, ep, eu, ev = (vektor(w[k]) for k in ("gp", "gu", "ep", "eu", "ev"))
    # p + λu = q + µv + νw: (λ, µ, ν) aus einem 3×3-System
    M = Matrix([[gu[i], -eu[i], -ev[i]] for i in range(3)])
    rhs = [ep[i] - gp[i] for i in range(3)]
    if _det(M) == 0:
        return []
    lam = Matrix([list(r) + [c] for r, c in zip(M.rows, rhs)], augmented=True)
    sol = lam.rref()
    lam0 = sol.rows[0][-1]
    punkt = [gp[i] + lam0 * gu[i] for i in range(3)]
    q = (f"N[{lit(gp)} + LinearSolve[Transpose[{{{lit(gu)},{lit(-eu)},{lit(-ev)}}}],"
         f"{lit(Vector(rhs))}][[1]]*{lit(gu)}]")
    return [WCheck("Schnittpunkt", q, flach(punkt))]


def _dyadisch(w):
    a, b = vektor(w["a"]), vektor(w["b"])
    return [WCheck("aᵀb", f"{lit(a)}.{lit(b)}", [float(a.dot(b))]),
            WCheck("abᵀ", f"N[Flatten[KroneckerProduct[{lit(a)},{lit(b)}]]]",
                   flach([[x * y for y in b.values] for x in a.values]))]


def _abbildung_3d(w):
    A = matrix(w["A"])
    P = matrix(w["P"]) if w["P"].strip() else Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    return [WCheck("Q = A·P", f"N[Flatten[{lit(A)}.{lit(P)}]]", flach(A @ P))]


def _orthogonal(w):
    A = matrix(w["A"])
    M = A
    rows_ok = all(sum(M[i, k] * M[j, k] for k in range(M.n)) == (1 if i == j else 0)
                  for i in range(M.m) for j in range(M.m))
    cols_ok = all(sum(M[k, i] * M[k, j] for k in range(M.m)) == (1 if i == j else 0)
                  for i in range(M.n) for j in range(M.n))
    return [WCheck("AᵀA = I (Spalten)", f"OrthogonalMatrixQ[{lit(A)}]", cols_ok and rows_ok)]


def _drehung(w):
    from lialkit.rechnen.homogen_3d import drehung_achse
    from lialkit.rechnen.core import parse_number
    r, p = vektor(w["r"]), vektor(w["p"])
    M = drehung_achse(r, parse_number(w["phi"]), p)
    R = [[float(M[i, j]) for j in range(3)] for i in range(3)]
    Rl = lit(R)
    Rp = [sum(R[i][j] * float(p[j]) for j in range(3)) for i in range(3)]
    return [WCheck("R ist orthogonal", f"OrthogonalMatrixQ[{Rl}]", True),
            WCheck("det R = 1", f"Det[{Rl}]", [1.0]),
            WCheck("Achse r bleibt fest: R·r = r", f"N[{Rl}.{lit(r)}]", flach(r)),
            WCheck("Verschiebung t = p − R·p", f"N[{lit(p)}-{Rl}.{lit(p)}]",
                   [float(M[i, 3]) for i in range(3)] if M.n == 4 else [float(p[i]) - Rp[i] for i in range(3)])]


def _um_zentrum(w):
    A, c, pts = matrix(w["A"]), vektor(w["c"]), vektoren(w["P"])
    ours, teile = [], []
    for x in pts:
        d = Vector([x[i] - c[i] for i in range(len(c))])
        bild = [sum(A[i, j] * d[j] for j in range(len(c))) + c[i] for i in range(len(c))]
        ours += flach(bild)
        teile.append(f"{lit(A)}.({lit(x)}-{lit(c)})+{lit(c)}")
    return [WCheck("Bildpunkte", f"N[Flatten[{{{','.join(teile)}}}]]", ours)]


def _projektion(w):
    from lialkit.rechnen.regression import kleinste_quadrate
    from .rechnungen import _mat_oder_vektor
    A, b = _mat_oder_vektor(w["A"]), vektor(w["b"])
    res = kleinste_quadrate(A, b)
    Am = Matrix([[v] for v in A.values]) if isinstance(A, Vector) else A
    lit_a = lit(Am)
    return [WCheck("x̂ (kleinste Quadrate)",
                   f"N[LeastSquares[{lit_a},{lit(b)}]]", flach(res.x)),
            WCheck("Projektion p = Ax̂",
                   f"N[{lit_a}.LeastSquares[{lit_a},{lit(b)}]]", flach(res.p))]


def _senkrecht(w):
    from .rechnungen import _mat_oder_vektor
    A = _mat_oder_vektor(w["A"])
    Am = Matrix([[v] for v in A.values]) if isinstance(A, Vector) else A
    n = Am.m - len(Am.rref().pivots())
    return [WCheck("Dimension {b : Aᵀb = 0}",
                   f"Length[NullSpace[Transpose[{lit(Am)}]]]", [float(n)])]


def _normalmatrix(w):
    from .rechnungen import _mat_oder_vektor
    A = _mat_oder_vektor(w["A"])
    Am = Matrix([[v] for v in A.values]) if isinstance(A, Vector) else A
    G = [[sum(Am[k, i] * Am[k, j] for k in range(Am.m)) for j in range(Am.n)] for i in range(Am.n)]
    return [WCheck("AᵀA", f"Flatten[Transpose[{lit(Am)}].{lit(Am)}]", flach(G)),
            WCheck("det(AᵀA)", f"Det[Transpose[{lit(Am)}].{lit(Am)}]", flach(_det(Matrix(G))))]


def _regression(w):
    from .rechnungen import _beobachtungen
    from lialkit.rechnen.multiple_regression import mehrfachregression
    X, y = _beobachtungen(w["daten"])
    res = mehrfachregression(X, y)
    Xd = [[1.0] + [float(v) for v in row] for row in X]
    return [WCheck("Koeffizienten b₀, b₁, …",
                   f"N[LeastSquares[{lit(Xd)},{lit([float(v) for v in y])}]]",
                   flach(res.b))]


def _pqm(w):
    from .rechnungen import _beobachtungen
    from lialkit.rechnen.multiple_regression import mehrfachregression
    X, y = _beobachtungen(w["daten"])
    res = mehrfachregression(X, y)
    Xd = [[1.0] + [float(v) for v in row] for row in X]
    G = Matrix([[sum(Xd[k][i] * Xd[k][j] for k in range(len(Xd))) for j in range(len(Xd[0]))]
                for i in range(len(Xd[0]))])
    return [WCheck("Rang X = Spur P", f"MatrixRank[{lit(Xd)}]", [float(len(Xd[0]))],
                   note="Eine Projektion hat als Spur ihren Rang."),
            WCheck("det(XᵀX)", f"Det[Transpose[{lit(Xd)}].{lit(Xd)}]", [float(_det(G))]),
            WCheck("Koeffizienten b̂", f"N[LeastSquares[{lit(Xd)},{lit([float(v) for v in y])}]]",
                   flach(res.b))]


def _eigen(w):
    A = matrix(w["A"])
    from lialkit.rechnen import eigen
    res = eigen.eigenwerte(A)
    try:
        ours = flach(res.eigenwerte)
    except ValueError:
        return [WCheck("Eigenwerte", _eig_query(A), [], note="Komplexe Eigenwerte: von Wolfram nicht verglichen.")]
    return [WCheck("Eigenwerte λᵢ", _eig_query(A), ours, sort=True),
            WCheck("Spur = Σλᵢ", f"Tr[{lit(A)}]", [float(sum(A[i, i] for i in range(A.m)))]),
            WCheck("det A = Πλᵢ", f"Det[{lit(A)}]", flach(_det(A)))]


def _charpoly(w):
    from lialkit.rechnen import eigen
    A = matrix(w["A"])
    res = eigen.charakteristisches_polynom(A)
    ours = flach(list(reversed(res.koeffizienten)))      # aufsteigend
    return [WCheck("Koeffizienten von det(A − λI)",
                   f"N[CoefficientList[Det[{lit(A)}-x IdentityMatrix[{A.m}]],x]]", ours)]


def _eigenschaften(w):
    from lialkit.rechnen.core import parse_number
    A, k, c = matrix(w["A"]), int(parse_number(w["k"])), parse_number(w["c"])
    lam = _eigenwerte(A)
    Ak = A
    for _ in range(k - 1):
        Ak = Ak @ A
    Ac = Matrix([[A[i, j] + (c if i == j else 0) for j in range(A.n)] for i in range(A.m)])
    # Wolfram bekommt die fertigen Matrizen: »A + c·I« liest Alpha falsch.
    return [WCheck(f"Eigenwerte von A^{k}", _eig_query(Ak), [l ** k for l in lam], sort=True),
            WCheck("Eigenwerte von A + cI", _eig_query(Ac), [l + float(c) for l in lam], sort=True)]


def _spektral(w):
    A = matrix(w["A"])
    return [WCheck("Eigenwerte λᵢ", _eig_query(A), _eigenwerte(A), sort=True),
            WCheck("Symmetrisch", f"SymmetricMatrixQ[{lit(A)}]",
                   all(A[i, j] == A[j, i] for i in range(A.m) for j in range(A.n)))]


def _proj_refl(w):
    r = vektor(w["r"])
    rr = r.dot(r)
    P = [[r[i] * r[j] / rr for j in range(2)] for i in range(2)]
    return [WCheck("P = rrᵀ/rᵀr", f"N[Flatten[KroneckerProduct[{lit(r)},{lit(r)}]/({lit(r)}.{lit(r)})]]",
                   flach(P))]


def _pd(w):
    from lialkit.rechnen import diagonalisierung as dg
    A = matrix(w["A"])
    res = dg.positiv_definit(A)
    return [WCheck("positiv definit?", f"PositiveDefiniteMatrixQ[{lit(A)}]",
                   bool(res.ist_positiv_definit)),
            WCheck("Eigenwerte λᵢ", _eig_query(A), _eigenwerte(A), sort=True)]


def _diagonalisieren(w):
    A = matrix(w["A"])
    from lialkit.rechnen import diagonalisierung as dg
    res = dg.diagonalisieren(A)
    try:
        ours = flach(res.eigenwerte)
    except ValueError:
        return []
    tr = float(sum(A[i, i] for i in range(A.m)))
    return [WCheck("Eigenwerte (Diagonale von Λ)", _eig_query(A), ours, sort=True),
            WCheck("Spur A = Σλᵢ", f"Tr[{lit(A)}]", [tr]),
            WCheck("det A = Πλᵢ", f"Det[{lit(A)}]", flach(_det(A)))]


def _aehnlich(w):
    A, B = matrix(w["A"]), matrix(w["B"])
    tr = lambda M: float(sum(M[i, i] for i in range(M.m)))        # noqa: E731
    return [WCheck("Spur A", f"Tr[{lit(A)}]", [tr(A)]),
            WCheck("Spur B", f"Tr[{lit(B)}]", [tr(B)]),
            WCheck("det A", f"Det[{lit(A)}]", flach(_det(A))),
            WCheck("det B", f"Det[{lit(B)}]", flach(_det(B))),
            WCheck("Eigenwerte von A", _eig_query(A), _eigenwerte(A), sort=True),
            WCheck("Eigenwerte von B", _eig_query(B), _eigenwerte(B), sort=True)]


def _potenz(w):
    from lialkit.rechnen import diagonalisierung as dg
    from lialkit.rechnen.core import parse_number
    A, k = matrix(w["A"]), int(parse_number(w["k"]))
    u0 = vektor(w["u0"]) if w["u0"].strip() else None
    res = dg.potenz(A, k, u0)
    out = [WCheck("Aᵏ", f"N[Flatten[MatrixPower[{lit(A)},{k}]]]", flach(res.Ak))]
    if u0 is not None:
        out.append(WCheck("uₖ = Aᵏu₀", f"N[MatrixPower[{lit(A)},{k}].{lit(u0)}]", flach(res.uk)))
    return out


def _markov(w):
    from lialkit.rechnen import diagonalisierung as dg
    A, x0 = matrix(w["A"]), vektor(w["x0"])
    st = flach(dg.markov(A, x0).stationaer)
    sx, ss = sum(flach(x0)), sum(st) or 1.0
    st = [v / ss * sx for v in st]
    return [WCheck("Grenzwert A²⁰⁰x₀ (stationärer Vektor)",
                   f"N[MatrixPower[{lit(A)},200].{lit(x0)}]", st,
                   note="Wolfram rechnet A²⁰⁰x₀; bei einer Markov-Matrix ist das der stationäre Vektor.")]


def _drei_arten(w):
    A, B = matrix(w["A"]), matrix(w["B"])
    return [WCheck("A·B", f"N[Flatten[{lit(A)}.{lit(B)}]]", flach(A @ B))]


def _svd(w):
    from lialkit.rechnen import svd
    A = matrix(w["A"])
    res = svd.singulaerwertzerlegung(A)
    return [WCheck("Singulärwerte σᵢ", f"N[SingularValueList[{lit(A)}]]",
                   flach(res.sigma[:res.r]), sort=True),
            WCheck("Rang r", f"MatrixRank[{lit(A)}]", [float(res.r)])]


def _kompression(w):
    from lialkit.rechnen.core import parse_number
    m, n, r = (int(parse_number(w[k])) for k in ("m", "n", "r"))
    return [WCheck("(m + 1 + n)·r Werte", f"({m}+1+{n})*{r}", [float((m + 1 + n) * r)]),
            WCheck("m·n Werte", f"{m}*{n}", [float(m * n)])]


def _zentrierung(w):
    from lialkit.rechnen import pca
    X = matrix(w["X"])
    return [WCheck("Mittelwerte x̄", f"N[Mean[{lit(X)}]]", flach(pca.zentrierte_datenmatrix(X).mittel))]


def _kovarianz(w):
    from lialkit.rechnen import pca
    X = matrix(w["X"])
    return [WCheck("Kovarianzmatrix C", f"N[Flatten[Covariance[{lit(X)}]]]",
                   flach(pca.kovarianzmatrix(X).C))]


def _pca(w):
    from lialkit.rechnen import pca
    X = matrix(w["X"])
    res = pca.hauptkomponentenanalyse(X)
    return [WCheck("Kovarianzmatrix C", f"N[Flatten[Covariance[{lit(X)}]]]", flach(res.C)),
            WCheck("Varianzen λᵢ (Eigenwerte von C)", f"N[Eigenvalues[{lit(res.C)}]]", flach(res.lam), sort=True)]


def _eigen_sym(w):
    from lialkit.rechnen import pca
    C = matrix(w["A"])
    res = pca.eigenwertzerlegung_symmetrisch(C)
    return [WCheck("Eigenwerte λᵢ", f"N[Eigenvalues[{lit(C)}]]", flach(res.sigma[:res.r]), sort=True)]


def _kompakt(w):
    from lialkit.rechnen import pca
    A = matrix(w["A"])
    res = pca.reduzierte_svd(A)
    return [WCheck("Singulärwerte σᵢ", f"N[SingularValueList[{lit(A)}]]", flach(res.svd.sigma[:res.r]), sort=True),
            WCheck("Rang r", f"MatrixRank[{lit(A)}]", [float(res.r)])]


def _pinv(w):
    from lialkit.rechnen import pca
    A = matrix(w["A"])
    return [WCheck("Pseudoinverse A⁺", f"N[Flatten[PseudoInverse[{lit(A)}]]]", flach(pca.pseudoinverse(A).P))]


def _pinv_regression(w):
    from lialkit.rechnen import pca
    X, y = matrix(w["X"]), zahlen(w["y"])
    return [WCheck("Parametervektor b̂", f"N[PseudoInverse[{lit(X)}].{lit(y)}]",
                   flach(pca.regression_pseudoinverse(X, y).b))]


PRUEFUNGEN = {
    "Drei Ebenen schneiden": _gauss_ebenen,
    "Linearkombination": _linearkombination,
    "Vektorprodukt im Raum": _kreuz,
    "Gerade schneidet Ebene": _gerade_ebene,
    "Dyadisches Produkt": _dyadisch,
    "Abbildung im Raum": _abbildung_3d,
    "Orthogonal prüfen": _orthogonal,
    "Drehung um Achse": _drehung,
    "Abbildung um ein Zentrum": _um_zentrum,
    "Projektion im Raum": _projektion,
    "Vektoren mit Projektion 0": _senkrecht,
    "Normalmatrix AᵀA": _normalmatrix,
    "Regressionsebene": _regression,
    "P, Q, M prüfen": _pqm,
    "Eigenwerte und Eigenvektoren": _eigen,
    "Charakteristisches Polynom": _charpoly,
    "Eigenschaften": _eigenschaften,
    "Spektralzerlegung": _spektral,
    "Projektion und Reflexion": _proj_refl,
    "Positiv definit": _pd,
    "Diagonalisieren": _diagonalisieren,
    "Ähnlich": _aehnlich,
    "Potenzen": _potenz,
    "Markov (PageRank)": _markov,
    "Matrixprodukt auf drei Arten": _drei_arten,
    "Singulärwertzerlegung": _svd,
    "Bildkompression": _kompression,
    "Zentrierte Datenmatrix": _zentrierung,
    "Kovarianzmatrix": _kovarianz,
    "Hauptkomponentenanalyse": _pca,
    "Eigenwertzerlegung C = VΛVᵀ": _eigen_sym,
    "Kompakte SVD": _kompakt,
    "Pseudoinverse": _pinv,
    "Pseudoinverse als Grenzwert": _pinv,
    "Regression mit Pseudoinverse": _pinv_regression,
}
# Ohne Prüfung bleiben »F auf dem Würfel« (reine Geometrie, kein Wolfram-Ausdruck).


# --------------------------------------------------------------------------
# Ausführen
# --------------------------------------------------------------------------

def _gleich(a: list[float], b: list[float], sort: bool, tol: float = 2e-4) -> bool:
    if len(a) != len(b):
        return False
    if sort:
        a, b = sorted(a), sorted(b)
    return all(abs(x - y) <= tol * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))


def _zeige(zahlen_: list[float]) -> str:
    def eine(v):
        r = Fraction(v).limit_denominator(1000)
        return fmt(r) if abs(float(r) - v) < 1e-9 else f"{v:.6g}"
    return "  ".join(eine(v) for v in zahlen_)


def lauf(appid: str, checks: list[WCheck]) -> Q.WolframReport:
    """Stellt alle Anfragen und vergleicht Punkt für Punkt."""
    if not checks:
        raise ValueError("Für diese Eingabe gibt es nichts zu prüfen.")
    report = Q.WolframReport()
    report.url = Q.browser_url(checks[0].query)
    answers = Q._ask(appid, {str(i): c.query for i, c in enumerate(checks)})
    for i, c in enumerate(checks):
        ans = answers[str(i)]
        if isinstance(ans, Exception):
            report.checks.append(Q.Check(c.name, "error", note=str(ans)))
            continue
        report.raw.append((c.name, c.query, ans))
        if isinstance(c.ours, bool):
            low = ans.lower()
            theirs = not re.search(r"\bnot\b|false", low) and bool(re.search(r"\bis\b|true", low))
            report.checks.append(Q.Check(
                c.name, "ok" if theirs == c.ours else "bad",
                ours="ja" if c.ours else "nein", theirs="ja" if theirs else "nein"))
            continue
        if not c.ours:
            report.checks.append(Q.Check(c.name, "info", note=c.note))
            continue
        theirs = zahlen_aus(ans)
        # Wolframs Eingabe-Echo steht nicht im Ergebnis; zur Sicherheit nur die letzten len(ours) Zahlen
        if len(theirs) > len(c.ours):
            theirs = theirs[-len(c.ours):]
        same = _gleich(c.ours, theirs, c.sort)
        report.checks.append(Q.Check(
            c.name, "ok" if same else "bad", ours=_zeige(c.ours), theirs=_zeige(theirs),
            note=c.note if same else "Wolframs Antwort: " + ans.splitlines()[0][:120]))
    return report


# --------------------------------------------------------------------------
# Regression-Seite (eigene Seite, keine Rechner-Seite)
# --------------------------------------------------------------------------

def regression_checks(op: str, pts=None, multi=None) -> list[WCheck]:
    """Prüfpunkte der Regression-Seite: Gerade (fit), Projektionsmatrix (proj), Mehrfachregression."""
    if op == "multi":
        X, y = multi
        from lialkit.rechnen.multiple_regression import mehrfachregression
        res = mehrfachregression(X, y)
        Xd = [[1.0] + [float(v) for v in row] for row in X]
        yl = lit([float(v) for v in y])
        return [WCheck("Koeffizienten b₀, b₁, …", f"N[LeastSquares[{lit(Xd)},{yl}]]", flach(res.b)),
                WCheck("Rang X", f"MatrixRank[{lit(Xd)}]", [float(len(Xd[0]))])]
    from lialkit.rechnen.regression import projektionsmatrix, regression
    A = [[1, t] for t, _ in pts]
    if op == "proj":
        P = projektionsmatrix(A).P
        return [WCheck("P = A(AᵀA)⁻¹Aᵀ", f"Flatten[N[{lit(A)}.Inverse[Transpose[{lit(A)}].{lit(A)}].Transpose[{lit(A)}]]]",
                       flach(P))]
    res = regression(pts)
    b = lit([y for _, y in pts])
    return [WCheck("x̂ = (C, D)", f"N[LeastSquares[{lit(A)},{b}]]", flach(res.x)),
            WCheck("Projektion p = Ax̂", f"N[{lit(A)}.LeastSquares[{lit(A)},{b}]]", flach(res.p))]


def abbildungen_checks(op: str, A=None, B=None, P=None, c=None, bild=None) -> list[WCheck]:
    """Prüfpunkte der Seite »Lineare Abbildungen« (A, B Matrizen, P Punkte spaltenweise, c Zentrum)."""
    from lialkit.rechnen import abbildung as ab
    if op == "apply":
        return [WCheck("Q = A·P", f"N[Flatten[{lit(A)}.{lit(P)}]]", flach(A @ P))]
    if op == "transpose":
        At = Matrix([[A[j, i] for j in range(A.m)] for i in range(A.n)])
        return [WCheck("Q = Aᵀ·P", f"N[Flatten[Transpose[{lit(A)}].{lit(P)}]]", flach(At @ P))]
    if op == "orthogonal":
        ok = all(sum(A[k, i] * A[k, j] for k in range(A.m)) == (1 if i == j else 0)
                 for i in range(A.n) for j in range(A.n))
        return [WCheck("A orthogonal?", f"OrthogonalMatrixQ[{lit(A)}]", ok),
                WCheck("det A", f"Det[{lit(A)}]", flach(_det(A)))]
    if op == "compose":
        return [WCheck("C = B·A", f"N[Flatten[{lit(B)}.{lit(A)}]]", flach(B @ A)),
                WCheck("C·P", f"N[Flatten[{lit(B)}.{lit(A)}.{lit(P)}]]", flach(B @ (A @ P)))]
    if op == "center":
        cl = lit(list(c))
        teile, ours = [], []
        for j in range(P.n):
            x = [P[i, j] for i in range(P.m)]
            d = [x[i] - c[i] for i in range(len(c))]
            ours += flach([sum(A[i, k] * d[k] for k in range(len(c))) + c[i] for i in range(len(c))])
            teile.append(f"{lit(A)}.({lit(x)}-{cl})+{cl}")
        return [WCheck("Bildpunkte T(c)·A·T(−c)", f"N[Flatten[{{{','.join(teile)}}}]]", ours)]
    # read: Bild der Ecken gegeben, Matrix gesucht
    res = ab.finde_abbildung(bild)
    M = res.A
    if M is None:
        raise ValueError("Zu diesem Bild gibt es keine lineare Abbildung — nichts zu prüfen.")
    E = [[0, 1, 1, 0], [0, 0, 1, 1]]
    ours = [float(bild[j][i]) for i in range(2) for j in range(4)]
    return [WCheck("A·e-Ecken = gegebenes Bild", f"N[Flatten[{lit(M)}.{lit(E)}]]", ours),
            WCheck("det A (Flächenfaktor)", f"Det[{lit(M)}]", flach(_det(M)))]
