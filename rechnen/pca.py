#!/usr/bin/env python3
"""
Singulärwertzerlegung II (SW 13): kompakte SVD, Hauptkomponentenanalyse (PCA)
und Moore-Penrose-Pseudoinverse.

Datenmatrix X̃ (m Samples in den Zeilen, n Variablen in den Spalten, Folie 11).
Zentriert: X = MX̃ mit M = I − (1/m)11ᵀ (Folie 12); der Schwerpunkt liegt im
Ursprung. Kovarianzmatrix C = XᵀX/(m−1) (Folie 13), Hauptachsen = Eigenvektoren
von C = VΛVᵀ oder Rechts-Singulärvektoren von X = UΣVᵀ mit λᵢ = σᵢ²/(m−1)
(Folien 16, 17). Scores UΣ = XV, Reduktion auf k Hauptkomponenten UₖΣₖ.
Pseudoinverse A⁺ = VΣ⁺Uᵀ mit Σ⁺ = Kehrwerte 1/σ₁ … 1/σᵣ (Folie 19); exakt als
A⁺ = Σᵢ vᵢvᵢᵀAᵀ/λᵢ, denn vᵢvᵢᵀ = wwᵀ/q ist rational, auch wenn vᵢ = w/√q es nicht ist.
"""

from __future__ import annotations

import math
from fractions import Fraction

from .core import Matrix, fmt
from .render import Result, Step, tex_number
from .svd import (_matrix_spalten, _tex_matrix_spalten, _tex_wurzel, _wurzel,
                  singulaerwertzerlegung)

__all__ = ["ZentrierungResult", "KovarianzResult", "PCAResult", "ReduzierteSVDResult",
           "PseudoinverseResult", "GrenzwertResult", "zentrierende_matrix",
           "zentrierte_datenmatrix", "kovarianzmatrix", "eigenwertzerlegung_symmetrisch", "hauptkomponentenanalyse", "pca",
           "reduzierte_svd", "pseudoinverse", "pseudoinverse_grenzwert",
           "regression_pseudoinverse", "SW13_BEISPIEL"]

F = Fraction
KLEIN = 12   # grössere Matrizen werden im Rechenweg nur als Grösse gezeigt

#: Folie 5 der Übung: 10 Bakterien (Grösse, Gewicht), X̃ᵀ
SW13_BEISPIEL = [[0, 0], [1, 1], [1, 2], [2, 1], [2, 3], [3, 2], [3, 4], [4, 3], [4, 4], [5, 5]]


def _daten(X) -> Matrix:
    X = X if isinstance(X, Matrix) else Matrix(X)
    X = X.coefficients() if X.augmented else X
    if X.m < 2:
        raise ValueError("Für Varianzen braucht es mindestens zwei Samples (Zeilen)")
    return X


def _fl(M: Matrix):
    import numpy as np
    return np.array([[float(x) for x in r] for r in M.rows])


def _spaltensumme_null(X: Matrix) -> bool:
    return all(sum(X.rows[i][j] for i in range(X.m)) == 0 for j in range(X.n))


def _quadrat_wert(wert):
    """√wert: exakt, wenn möglich, sonst Gleitkomma."""
    if isinstance(wert, Fraction):
        w = _wurzel(wert)
        return w if w is not None else math.sqrt(wert)
    return math.sqrt(max(wert, 0.0))


# --------------------------------------------------------------------------
# Zentrierung (Aufgabe 1)
# --------------------------------------------------------------------------

def zentrierende_matrix(m: int) -> Matrix:
    """M = I − (1/m)11ᵀ: zieht von jeder Spalte ihren Mittelwert ab (Folie 12)."""
    if m < 1:
        raise ValueError("m muss mindestens 1 sein")
    return Matrix([[F(int(i == j)) - F(1, m) for j in range(m)] for i in range(m)])


class ZentrierungResult(Result):
    title = "Zentrierte Datenmatrix X = MX̃"


def zentrierte_datenmatrix(X_tilde, decimal: bool = False) -> ZentrierungResult:
    """
    X = MX̃ = X̃ − (1/m)11ᵀX̃ (Aufgabe 1). In jeder Spalte von (1/m)11ᵀX̃ steht
    der Mittelwert der entsprechenden Spalte von X̃, m-mal untereinander.
    """
    Xt = _daten(X_tilde)
    m, n = Xt.shape
    M = zentrierende_matrix(m)
    mittel = [sum(Xt.rows[i][j] for i in range(m)) / m for j in range(n)]
    Mittel = Matrix([list(mittel) for _ in range(m)])          # (1/m)11ᵀX̃
    X = M @ Xt
    out = ZentrierungResult(decimal)
    out.Xt, out.M, out.X, out.mittel, out.Mittel, out.m, out.n = Xt, M, X, mittel, Mittel, m, n
    out.summary = "Nach dem Zentrieren liegt der Schwerpunkt der Daten im Ursprung."
    out.highlights = [(r"\bar x", Matrix([mittel])), ("X", X)]
    gross = m > KLEIN
    out.steps = [
        Step("Datenmatrix", detail=f"\\tilde X:\\; {m}\\times {n}\\quad({m}\\text{{ Samples}},\\; {n}\\text{{ Variablen}})",
             items=[] if gross else [(r"\tilde X", Xt)],
             note="Die Samples stehen in den Zeilen, die Variablen in den Spalten (Folie 11)."),
        Step("Mittelwerte der Spalten", detail=r",\quad ".join(
            f"\\bar x_{j + 1} = \\frac{{1}}{{{m}}}\\sum_i \\tilde x_{{i{j + 1}}} = {tex_number(mw)}"
            for j, mw in enumerate(mittel)),
            note="Der Schwerpunkt (x̄₁, …, x̄ₙ) ist der Mittelwert aller Samples."),
        Step("Was steht in (1/m)11ᵀX̃?", detail=r"\mathbf 1^T\tilde X = \text{Spaltensummen}"
             + r"\;\Rightarrow\; \tfrac{1}{m}\mathbf 1\mathbf 1^T\tilde X = \mathbf 1\,\bar x^T",
             items=[] if gross else [(r"\tfrac{1}{m}\mathbf 1\mathbf 1^T\tilde X", Mittel)],
             note="In jeder Spalte steht der Mittelwert dieser Spalte, m-mal untereinander: 1ᵀX̃ bildet die "
                  "Spaltensummen, die Division durch m gibt die Mittelwerte, 1· verteilt sie auf alle Zeilen."),
        Step("Zentrierende Matrix", detail=r"M = I - \tfrac{1}{m}\mathbf 1\mathbf 1^T",
             items=[] if gross else [("M", M)],
             note="M hat auf der Diagonale 1 − 1/m und sonst −1/m; es gilt M = Mᵀ = M² (Projektion)."),
        Step("Zentrierte Datenmatrix", detail=r"X = M\tilde X = \tilde X - \tfrac{1}{m}\mathbf 1\mathbf 1^T\tilde X",
             items=[] if gross else [("X", X)],
             note=("Probe: alle Spaltensummen von X sind 0, der Schwerpunkt liegt im Ursprung."
                   if _spaltensumme_null(X) else "Achtung: Spaltensummen sind nicht 0.")),
    ]
    return out


# --------------------------------------------------------------------------
# Kovarianzmatrix (Aufgabe 2)
# --------------------------------------------------------------------------

class KovarianzResult(Result):
    title = "Kovarianzmatrix C = XᵀX/(m−1)"


def kovarianzmatrix(X_tilde, zentriert: bool = False, decimal: bool = False) -> KovarianzResult:
    """
    C = XᵀX/(m−1) (Folie 13, Aufgabe 2). Auf der Diagonale stehen die Varianzen
    der Spalten, daneben die Kovarianzen. zentriert=True: X̃ ist schon zentriert.
    """
    Xt = _daten(X_tilde)
    m, n = Xt.shape
    X = Xt if zentriert else zentrierte_datenmatrix(Xt).X
    XtX = X.T @ X
    C = XtX.scaled(F(1, m - 1))
    out = KovarianzResult(decimal)
    out.X, out.C, out.m, out.n = X, C, m, n
    out.varianzen = [C.rows[i][i] for i in range(n)]
    out.kovarianzen = {(i + 1, j + 1): C.rows[i][j] for i in range(n) for j in range(i + 1, n)}
    out.summary = "Diagonale: Varianzen, daneben: Kovarianzen der Variablen."
    out.highlights = [("C", C)]
    gross = m > KLEIN
    if not zentriert:
        out.steps.append(Step("Daten zentrieren", detail=r"X = M\tilde X",
                              items=[] if gross else [("X", X)],
                              note="Nur für zentrierte Daten gilt die Formel für C (Folie 13)."))
    out.steps += [
        Step("XᵀX", detail=r"X^T X", items=[("X^T X", XtX)]),
        Step("Kovarianzmatrix", detail=f"C = \\frac{{1}}{{m-1}}X^TX = \\frac{{1}}{{{m - 1}}}X^TX",
             items=[("C", C)], note="C ist symmetrisch und positiv semidefinit."),
    ]
    zeilen = [f"Var(x{i + 1}) = {fmt(out.varianzen[i], decimal)}" for i in range(n)]
    deut = []
    for (i, j), c in out.kovarianzen.items():
        art = ("positiv: wächst xᵢ, wächst auch xⱼ" if c > 0 else
               "negativ: wächst xᵢ, fällt xⱼ" if c < 0 else "null: nicht korreliert")
        deut.append(f"Cov(x{i}, x{j}) = {fmt(c, decimal)} ({art})")
        if out.varianzen[i - 1] > 0 and out.varianzen[j - 1] > 0 and n == 2:
            out.korrelation = float(c) / math.sqrt(float(out.varianzen[i - 1]) * float(out.varianzen[j - 1]))
    out.steps.append(Step("Deutung", note="; ".join(zeilen + deut) + "."))
    return out


# --------------------------------------------------------------------------
# Hauptkomponentenanalyse (Aufgaben 3 und 4)
# --------------------------------------------------------------------------

class PCAResult(Result):
    title = "Hauptkomponentenanalyse (PCA)"

    def reduziert(self, k: int) -> Matrix:
        """Die ersten k Hauptkomponenten UₖΣₖ = XVₖ (m×k, Folie 17)."""
        if not 1 <= k <= self.n:
            raise ValueError(f"k muss zwischen 1 und {self.n} liegen")
        return Matrix([row[:k] for row in self.scores.rows])

    def rekonstruktion(self, k: int) -> Matrix:
        """Xₖ = UₖΣₖVₖᵀ: die Daten aus k Hauptkomponenten zurück im ursprünglichen Raum."""
        import numpy as np
        Vk = _fl(self.V)[:, :k]
        return Matrix((_fl(self.reduziert(k)) @ Vk.T).tolist())


def hauptkomponentenanalyse(X_tilde, k: int | None = None, decimal: bool = False) -> PCAResult:
    """
    PCA nach den Folien 12 bis 17 auf zwei Wegen: Eigenwertzerlegung von C = VΛVᵀ
    (Aufgabe 3) und SVD von X = UΣVᵀ mit λᵢ = σᵢ²/(m−1) (Aufgabe 4).
    k: Zahl der Hauptkomponenten für die Reduktion (Standard: so viele, dass ≥ 90 % der Varianz bleiben).
    """
    Xt = _daten(X_tilde)
    zent = zentrierte_datenmatrix(Xt)
    X, m, n = zent.X, zent.m, zent.n
    kov = kovarianzmatrix(Xt)
    C = kov.C
    # Weg 1: C = VΛVᵀ ist die SVD der symmetrisch positiv semidefiniten Matrix C
    ev = singulaerwertzerlegung(C)
    # Weg 2: X = UΣVᵀ; λᵢ = σᵢ²/(m−1)
    sv = singulaerwertzerlegung(X)
    r = sv.r
    lam = [e / (m - 1) for e in sv.eigenwerte][:n]
    lam += [F(0)] * (n - len(lam))
    summe = sum(float(x) for x in lam)
    anteil = [float(x) / summe if summe else 0.0 for x in lam]
    if k is None:
        k, acc = n, 0.0
        for i, a in enumerate(anteil, 1):
            acc += a
            if acc >= 0.9:
                k = i
                break
    if not 1 <= k <= n:
        raise ValueError(f"k muss zwischen 1 und {n} liegen")
    Ur = _matrix_spalten(sv.u[:r])
    Sr = Matrix([[sv.sigma[i] if i == j else 0 for j in range(r)] for i in range(r)])
    scores = Matrix((_fl(X) @ _fl(sv.V)).tolist())              # XV = UΣ
    probe_u = float(abs(_fl(Ur) @ _fl(Sr) - _fl(scores)[:, :r]).max()) if r else 0.0

    out = PCAResult(decimal or not all(isinstance(x, Fraction) for x in lam))
    out.Xt, out.X, out.C, out.m, out.n, out.k, out.r = Xt, X, C, m, n, k, r
    out.mittel, out.lam, out.sigma, out.V, out.U, out.S = zent.mittel, lam, sv.sigma[:r], sv.V, Ur, Sr
    out.scores, out.anteil, out.eig, out.svd = scores, anteil, ev, sv
    out.summary = (f"Die ersten {k} Hauptkomponenten erhalten {100 * sum(anteil[:k]):.1f} % der Varianz.")
    out.highlights = [(r"\Lambda", Matrix([[lam[i] if i == j else 0 for j in range(n)] for i in range(n)])),
                      ("V", sv.V), (r"\Sigma", Sr), ("U", Ur)]
    gross = m > KLEIN
    out.steps = [
        Step("Zentrieren", detail=r"X = M\tilde X",
             items=[(r"\bar x", Matrix([zent.mittel]))] + ([] if gross else [("X", X)]),
             note="PCA braucht zentrierte Daten, die Samples in den Zeilen (Folie 13)."),
        Step("Kovarianzmatrix", detail=r"C = \frac{1}{m-1}X^TX", items=[("C", C)],
             note="Diagonale: Varianzen der Variablen, daneben die Kovarianzen."),
        Step("Weg 1: Eigenwertzerlegung C = VΛVᵀ",
             detail=r",\quad ".join(f"\\lambda_{i + 1} = {tex_number(x, out.decimal)}" for i, x in enumerate(lam))
             + r"\qquad V = " + ev.V_tex,
             note="Die Spalten von V sind die Hauptachsen (Eigenvektoren, Länge 1); λ₁ ≥ λ₂ ≥ … sind die "
                  "Varianzen in diese Richtungen (Folie 16)."),
        Step("Weg 2: SVD von X = UΣVᵀ", detail=r",\quad ".join(
            f"\\sigma_{i + 1} = {_tex_wurzel(sv.eigenwerte[i]) if isinstance(sv.eigenwerte[i], Fraction) else tex_number(sv.sigma[i], True)}"
            for i in range(r)) + r"\qquad V = " + sv.V_tex,
            note="V ist dieselbe Matrix wie in Weg 1: XᵀX/(m−1) = VΣ²Vᵀ/(m−1) (Folie 17)."),
        Step("Zusammenhang λᵢ = σᵢ²/(m−1)",
             detail=r",\quad ".join(f"\\lambda_{i + 1} = \\frac{{\\sigma_{i + 1}^2}}{{{m - 1}}} = "
                                    f"{tex_number(lam[i], out.decimal)}" for i in range(n)),
             note="Beide Wege liefern dieselben Eigenwerte."),
        Step("Linkssingulärvektoren", detail=r"U = X V \Sigma^{-1}",
             items=[] if m > KLEIN else [(r"U_r", Ur)],
             note=f"Nur die ersten r = {r} Spalten gehören zu σᵢ > 0 (kompakte SVD, Folie 7); "
                  f"Probe UΣ = XV: Abweichung {probe_u:.1e}."),
        Step("Hauptkomponenten (Scores)", detail=r"\text{Scores} = U\Sigma = XV",
             items=[] if gross else [(r"X V", scores)],
             note="Die Koordinaten der Daten im Hauptachsensystem; ihre Spalten sind unkorreliert."),
        Step("Erklärte Varianz", detail=r",\quad ".join(
            f"\\frac{{\\lambda_{i + 1}}}{{\\sum\\lambda}} = {100 * a:.2f}\\,\\%" for i, a in enumerate(anteil)),
            note=f"Reduktion auf k = {k}: UₖΣₖ ({m}×{k}) behält {100 * sum(anteil[:k]):.2f} % der Varianz."),
    ]
    return out


pca = hauptkomponentenanalyse


def eigenwertzerlegung_symmetrisch(C, decimal: bool = False):
    """
    C = VΛVᵀ einer symmetrischen, positiv semidefiniten Matrix (Aufgabe 3, Folie 16): für sie
    ist die SVD die Eigenwertzerlegung (U = V, Σ = Λ), mit orthonormalen Eigenvektoren in V.
    """
    C = C if isinstance(C, Matrix) else Matrix(C)
    if not C.is_symmetric():
        raise ValueError("C muss symmetrisch sein (Spektralsatz)")
    out = singulaerwertzerlegung(C, decimal)
    out.title = "Eigenwertzerlegung C = VΛVᵀ"
    out.summary = "Symmetrisch: reelle Eigenwerte, orthonormale Eigenvektoren (Spektralsatz); C = VΛVᵀ."
    out.highlights = [(r"\Lambda", out.S), ("V", out.V), ("V (exakt)", out.highlights[4][1])]
    out.steps.insert(0, Step("Symmetrische Matrix", items=[("C", out.A)],
                             note="C = Cᵀ und positiv semidefinit: die SVD von C ist ihre Eigenwertzerlegung, "
                                  "σᵢ = λᵢ und U = V."))
    return out


# --------------------------------------------------------------------------
# Kompakte SVD (Folien 7, 8)
# --------------------------------------------------------------------------

class ReduzierteSVDResult(Result):
    title = "Kompakte (reduzierte) SVD A = UᵣΣᵣVᵣᵀ"


def reduzierte_svd(A, decimal: bool = False) -> ReduzierteSVDResult:
    """
    A = UᵣΣᵣVᵣᵀ (Folien 7, 8): nur die r Spalten zu σᵢ > 0 bleiben, r = rg(A).
    Ur: m×r, Σr: r×r, Vr: n×r (Vrᵀ: r×n).
    """
    sv = singulaerwertzerlegung(A)
    A, m, n, r = sv.A, sv.m, sv.n, sv.r
    if r == 0:
        raise ValueError("A = 0 hat keine Singulärwerte ungleich 0")
    Ur, Vr = _matrix_spalten(sv.u[:r]), _matrix_spalten(sv.v[:r])
    Sr = Matrix([[sv.sigma[i] if i == j else 0 for j in range(r)] for i in range(r)])
    out = ReduzierteSVDResult(decimal or sv.decimal)
    out.A, out.U, out.S, out.V, out.r, out.m, out.n, out.svd = A, Ur, Sr, Vr, r, m, n, sv
    out.werte_voll, out.werte_kompakt = m * n, (m + n + 1) * r
    out.summary = f"Rang r = {r}: U_r {m}×{r}, Σ_r {r}×{r}, V_rᵀ {r}×{n}."
    out.highlights = [("U_r", Ur), (r"\Sigma_r", Sr), ("V_r", Vr), (r"\operatorname{rg}(A)", r)]
    sig_tex = [(_tex_wurzel(e) if isinstance(e, Fraction) else tex_number(s, True))
               for e, s in zip(sv.eigenwerte[:r], sv.sigma[:r])]
    out.steps = [
        Step("Normale SVD", detail=f"A = U\\Sigma V^T,\\quad U: {m}\\times {m},\\;\\Sigma: {m}\\times {n},\\;V: {n}\\times {n}",
             note=f"Rang r = {r}: Σ hat nur {r} Singulärwerte ungleich 0 (Folie 7)."),
        Step("Nur die ersten r Spalten behalten",
             detail=r",\quad ".join(f"\\sigma_{i + 1} = {t}" for i, t in enumerate(sig_tex)),
             note="Die Spalten uᵣ₊₁ … uₘ und vᵣ₊₁ … vₙ werden mit Nullen multipliziert und fallen weg."),
        Step("Kompakte SVD",
             detail=f"A = U_r\\Sigma_r V_r^T = {_tex_matrix_spalten(sv.u[:r])}\\,{_tex_diag(sig_tex)}\\,{_tex_matrix_spalten(sv.v[:r])}^T",
             note="Wie Folie 8; die Vorzeichen können gemeinsam in uᵢ und vᵢ umgekehrt sein."),
        Step("Speicherbedarf", detail=f"m\\,n = {out.werte_voll}\\quad\\text{{gegen}}\\quad (m+n+1)\\,r = {out.werte_kompakt}",
             note="Die kompakte Form lohnt sich, wenn der Rang klein gegen m und n ist."),
    ]
    return out


def _tex_diag(werte: list[str]) -> str:
    n = len(werte)
    return r"\begin{pmatrix}" + r" \\ ".join(
        " & ".join(werte[i] if i == j else "0" for j in range(n)) for i in range(n)) + r"\end{pmatrix}"


# --------------------------------------------------------------------------
# Moore-Penrose-Pseudoinverse (Aufgaben 5, 6)
# --------------------------------------------------------------------------

class PseudoinverseResult(Result):
    title = "Moore-Penrose-Pseudoinverse A⁺"


def _pinv(sv):
    """A⁺ = Σᵢ vᵢvᵢᵀAᵀ/λᵢ: exakt, wenn alle vᵢ = w/√q und λᵢ rational sind, sonst Gleitkomma."""
    import numpy as np
    A, r = sv.A, sv.r
    exakt = all(sv.v[i].w is not None and isinstance(sv.eigenwerte[i], Fraction) for i in range(r))
    if exakt:
        P = Matrix.zeros(sv.n, sv.m)
        for i in range(r):
            w = Matrix([[x] for x in sv.v[i].w])
            P = P + (w @ w.T @ A.T).scaled(1 / (sv.v[i].q * sv.eigenwerte[i]))
        return P, True
    U, s, Vt = np.linalg.svd(_fl(A))
    P = sum((np.outer(Vt[i], U[:, i]) / s[i] for i in range(r)), np.zeros((sv.n, sv.m)))
    return Matrix(P.tolist()), False


def _gleich(P: Matrix, Q: Matrix, exakt: bool) -> bool:
    if P.shape != Q.shape:
        return False
    if exakt:
        return P == Q
    return float(abs(_fl(P) - _fl(Q)).max()) < 1e-9


def pseudoinverse(A, decimal: bool = False) -> PseudoinverseResult:
    """
    A⁺ = VΣ⁺Uᵀ (Folie 19, Aufgaben 5 und 6) mit Probe der vier Penrose-Bedingungen
    AA⁺A = A, A⁺AA⁺ = A⁺, (AA⁺)ᵀ = AA⁺, (A⁺A)ᵀ = A⁺A.
    """
    sv = singulaerwertzerlegung(A)
    A, m, n, r = sv.A, sv.m, sv.n, sv.r
    if r == 0:
        raise ValueError("Die Pseudoinverse der Nullmatrix ist die Nullmatrix (n×m)")
    P, exakt = _pinv(sv)
    out = PseudoinverseResult(decimal or not exakt)
    out.A, out.P, out.r, out.m, out.n, out.exakt, out.svd = A, P, r, m, n, exakt, sv
    AP, PA = A @ P, P @ A
    out.bedingungen = [_gleich(AP @ A, A, exakt), _gleich(PA @ P, P, exakt),
                       _gleich(AP.T, AP, exakt), _gleich(PA.T, PA, exakt)]
    out.summary = f"A⁺ ist {n}×{m}; Rang r = {r}."
    out.highlights = [("A^+", P)]
    sig_tex = [(_tex_wurzel(e) if isinstance(e, Fraction) else tex_number(s, True))
               for e, s in zip(sv.eigenwerte[:r], sv.sigma[:r])]
    kehr = [(f"\\frac{{1}}{{{t}}}") for t in sig_tex]
    out.steps = [
        Step("SVD von A", detail=f"A = U\\Sigma V^T,\\quad \\sigma_i = " + r",\; ".join(sig_tex),
             items=[("U", sv.U), ("V", sv.V)], note=f"Rang r = {r}."),
        Step("Σ⁺: Kehrwerte der Singulärwerte",
             detail=f"\\Sigma^+ = " + _tex_diag_rechteck(kehr, n, m),
             note=f"Σ⁺ ist {n}×{m}: transponierte Form von Σ, die r Singulärwerte σᵢ > 0 werden zu 1/σᵢ, "
                  "Nullen bleiben Nullen (Folie 19)."),
        Step("Pseudoinverse", detail=r"A^+ = V\Sigma^+U^T", items=[("A^+", P)],
             note="Gerechnet als A⁺ = Σᵢ vᵢvᵢᵀAᵀ/λᵢ; das ist dieselbe Matrix, aber exakt."
             if exakt else "Gleitkomma, gerundet auf vier Stellen."),
        Step("Die vier Bedingungen (Folie 19)",
             detail=r"AA^+A = A\;" + _ok(out.bedingungen[0]) + r",\quad A^+AA^+ = A^+\;" + _ok(out.bedingungen[1])
             + r",\quad (AA^+)^T = AA^+\;" + _ok(out.bedingungen[2]) + r",\quad (A^+A)^T = A^+A\;" + _ok(out.bedingungen[3]),
             items=[("AA^+", AP), ("A^+A", PA)],
             note="Die Pseudoinverse ist die einzige Matrix, die alle vier Bedingungen erfüllt."),
    ]
    if r == n:      # linear unabhängige Spalten: Linksinverse (Folie 21)
        L = _linksinverse(A)
        out.steps.append(Step("Spezialfall: Spalten linear unabhängig", detail=r"A^+ = (A^TA)^{-1}A^T",
                              items=[("(A^TA)^{-1}A^T", L)],
                              note="Linksinverse: A⁺A = I. " + ("Stimmt mit A⁺ überein." if _gleich(L, P, exakt) else "")))
    elif r == m:    # linear unabhängige Zeilen: Rechtsinverse (Folie 20)
        R = _rechtsinverse(A)
        out.steps.append(Step("Spezialfall: Zeilen linear unabhängig", detail=r"A^+ = A^T(AA^T)^{-1}",
                              items=[("A^T(AA^T)^{-1}", R)],
                              note="Rechtsinverse: AA⁺ = I. " + ("Stimmt mit A⁺ überein." if _gleich(R, P, exakt) else "")))
    return out


def _ok(ja: bool) -> str:
    return r"\checkmark" if ja else r"\times"


def _tex_diag_rechteck(werte: list[str], zeilen: int, spalten: int) -> str:
    return r"\begin{pmatrix}" + r" \\ ".join(
        " & ".join(werte[i] if i == j and i < len(werte) else "0" for j in range(spalten))
        for i in range(zeilen)) + r"\end{pmatrix}"


def _invers(M: Matrix) -> Matrix:
    from .inverse import inverse
    return inverse(M).inverse


def _linksinverse(A: Matrix) -> Matrix:
    return _invers(A.T @ A) @ A.T


def _rechtsinverse(A: Matrix) -> Matrix:
    return A.T @ _invers(A @ A.T)


class GrenzwertResult(Result):
    title = "Pseudoinverse als Grenzwert"


def pseudoinverse_grenzwert(A, decimal: bool = False, stufen: int = 6) -> GrenzwertResult:
    """
    A⁺ = lim_{δ²→0} (AᵀA + δ²I)⁻¹Aᵀ (Aufgabe 6, Folie 6 der Übung). Exakt gerechnet für
    δ² = 1, 1/10, …; mit SVD ist (AᵀA+δ²I)⁻¹Aᵀ = V diag(σᵢ/(σᵢ²+δ²)) Uᵀ → 1/σᵢ für σᵢ > 0, sonst 0.
    """
    A = A if isinstance(A, Matrix) else Matrix(A)
    A = A.coefficients() if A.augmented else A
    pi = pseudoinverse(A)
    P, exakt = pi.P, pi.exakt
    I = Matrix.identity(A.n)
    out = GrenzwertResult(decimal or not exakt)
    out.A, out.P, out.tabelle = A, P, []
    for k in range(stufen + 1):
        d2 = F(1, 10 ** k)
        B = _invers(A.T @ A + I.scaled(d2)) @ A.T
        fehler = float(abs(_fl(B) - _fl(P)).max())
        out.tabelle.append((d2, B, fehler))
    out.summary = "Für δ² → 0 strebt (AᵀA + δ²I)⁻¹Aᵀ gegen A⁺."
    out.highlights = [("A^+", P)]
    sig = pi.svd.sigma[:pi.r]
    out.steps = [
        Step("Der Grenzwert", detail=r"A^+ = \lim_{\delta^2\to 0}\left(A^TA + \delta^2 I\right)^{-1}A^T",
             items=[("A^T A", A.T @ A)], note="Für δ² > 0 ist AᵀA + δ²I immer invertierbar, auch wenn AᵀA singulär ist."),
        Step("Mit der SVD gerechnet",
             detail=r"(A^TA+\delta^2I)^{-1}A^T = V\,\mathrm{diag}\!\left(\frac{\sigma_i}{\sigma_i^2+\delta^2}\right)U^T",
             note="Für σᵢ > 0 strebt σᵢ/(σᵢ²+δ²) gegen 1/σᵢ, für σᵢ = 0 ist der Bruch 0: genau Σ⁺ (Folie 19). "
                  + "Hier: " + ", ".join(f"σ{i + 1} = {fmt(s, True)}" for i, s in enumerate(sig)) + "."),
    ]
    for d2, B, fehler in out.tabelle[:4]:
        out.steps.append(Step(f"δ² = {tex_ohne(d2)}", detail=f"\\delta^2 = {tex_number(d2)}",
                              items=[("B(\\delta^2)", B)], note=f"Grösste Abweichung zu A⁺: {fehler:.2e}."))
    out.steps.append(Step("Grenzwert", detail="A^+ = " + _ausgabe(P, out.decimal), items=[("A^+", P)],
                          note=f"Bei δ² = 10⁻{stufen} beträgt die Abweichung nur noch {out.tabelle[-1][2]:.1e}."))
    return out


def tex_ohne(x) -> str:
    return fmt(x, False)


def _ausgabe(P: Matrix, decimal: bool) -> str:
    from .render import tex_matrix
    return tex_matrix(P, decimal)


# --------------------------------------------------------------------------
# Link zur Regression (Folie 21)
# --------------------------------------------------------------------------

def regression_pseudoinverse(X, y, decimal: bool = False) -> Result:
    """
    b̂ = (XᵀX)⁺Xᵀy (Folie 21): die Normalgleichung XᵀXb̂ = Xᵀy auch dann lösen, wenn XᵀX
    nicht invertierbar ist (linear abhängige Spalten); b̂ ist die Lösung mit kleinster Norm.
    """
    X = _daten(X)
    y = y if isinstance(y, Matrix) else Matrix([[v] for v in y])
    if y.shape != (X.m, 1):
        raise ValueError(f"y muss {X.m} Einträge haben")
    G = X.T @ X
    Gp = pseudoinverse(G)
    b = Gp.P @ X.T @ y
    out = Result(decimal or not Gp.exakt)
    out.title = "Regression mit der Pseudoinverse b̂ = (XᵀX)⁺Xᵀy"
    out.rang = G.rank()
    out.b = b
    out.summary = ("XᵀX ist regulär: b̂ = (XᵀX)⁻¹Xᵀy." if out.rang == G.m else
                   "XᵀX ist singulär: die Pseudoinverse liefert die Lösung kleinster Norm.")
    out.highlights = [(r"\hat b", b)]
    out.steps = [
        Step("Normalgleichung", detail=r"X^TX\,\hat b = X^Ty", items=[("X^T X", G), ("X^T y", X.T @ y)]),
        Step("Pseudoinverse von XᵀX", detail=r"(X^TX)^+ = V\Sigma^+U^T", items=[("(X^T X)^+", Gp.P)],
             note=f"Rang von XᵀX: {out.rang} von {G.m}."),
        Step("Parametervektor", detail=r"\hat b = (X^TX)^+X^Ty", items=[(r"\hat b", b)]),
    ]
    return out


SW13_BEISPIEL_MATRIX = Matrix(SW13_BEISPIEL)
