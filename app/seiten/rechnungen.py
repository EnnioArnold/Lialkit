"""
Die Rechnungen der Rechner-Seiten, je Thema eine Liste. Jede Rechnung ruft
nur Funktionen aus lialkit (rechnen/, grafik/) auf; Notation wie in den Folien.
"""

from __future__ import annotations

from lialkit.rechnen.core import Matrix, Vector, fmt, parse_number
from lialkit.rechnen.render import Result, Step
from lialkit.rechnen import diagonalisierung as diag, eigen, pca, svd
from lialkit.grafik import plots_3d, plots_eigen, plots_raum

from .rechner import Feld, Rechnung, matrix, vektor, vektoren, zahlen


def _ja(w, key) -> bool:
    return bool(w.get(key))


def _ganz(text: str, name: str) -> int:
    z = parse_number(text)
    if z.denominator != 1:
        raise ValueError(f"{name} muss eine ganze Zahl sein")
    return int(z)


def _optional(text: str, lesen):
    return lesen(text) if text.strip() else None


def _mat_oder_vektor(text: str):
    """Eine Zeile ist ein Vektor a (Gerade), mehrere Zeilen die Matrix A (Spalten a₁, a₂, …)."""
    A = matrix(text)
    return Vector(A.rows[0]) if A.m == 1 else A


def _ergebnis(titel: str, summary: str, steps, highlights, decimal: bool) -> Result:
    out = Result(decimal)
    out.title, out.summary = titel, summary
    out.steps, out.highlights = list(steps), list(highlights)
    return out


def _beobachtungen(text: str):
    from lialkit_qt import parse_multi_data
    return parse_multi_data(text)


def _job(modul: str, name: str, *args, quality: str):
    import importlib
    return getattr(importlib.import_module(f"lialkit.grafik.{modul}"), name)(*args, quality=quality)


# --------------------------------------------------------------------------
# Animationsaufträge (je Rechnung ein kurzer Helfer; Text = keine Animation möglich)
# --------------------------------------------------------------------------

_QUADRAT = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]


def _job_abbildung_quadratisch(A: Matrix, q: str, note: str = ""):
    """2×2: Gitter und Einheitsquadrat (Szene abbild); 3×3: Einheitswürfel (abbild_3d)."""
    if A.shape == (2, 2):
        return _job("anim", "job_from_abbildung", A.rows, _QUADRAT, note, quality=q)
    if A.shape == (3, 3):
        return _job("anim_raum", "job_abbildung_3d", A, None, note, quality=q)
    return "Animiert werden 2×2- und 3×3-Matrizen (Ebene und Raum)."


def _job_linearkombination(w, q):
    vs, ks = vektoren(w["v"]), zahlen(w["k"])
    namen = w["namen"].split() or [f"v_{i + 1}" for i in range(len(vs))]
    if len(vs) != len(ks) or len(namen) != len(vs) or len({len(v) for v in vs}) != 1:
        return "Zu jedem Vektor gehören ein Koeffizient und ein Name; alle Vektoren gleich lang."
    if len(vs[0]) not in (2, 3):
        return "Animiert werden Vektoren der Ebene (2 Einträge) und des Raums (3 Einträge)."
    note = "w = " + " + ".join(f"{fmt(k)}·{n}" for k, n in zip(ks, namen))
    return _job("anim_linkomb", "job_from_linearkombination", [v.values for v in vs], ks, namen,
                note, quality=q)


def _job_kreuz(w, q):
    a, b = vektor(w["a"]), vektor(w["b"])
    if len(a) != 3 or len(b) != 3:
        return "Das Vektorprodukt gibt es nur im Raum (drei Einträge)."
    c = a.cross(b)
    note = "a × b = (" + ", ".join(fmt(x) for x in c.values) + ")"
    return _job("anim", "job_from_vectors", "vec_cross", [a.values, b.values, c.values],
                ["a", "b", "a × b"], note, quality=q)


def _job_gerade_ebene(w, q):
    vs = [vektor(w[k]) for k in ("gp", "gu", "ep", "eu", "ev")]
    if any(len(v) != 3 for v in vs):
        return "Gerade und Ebene brauchen Vektoren mit drei Einträgen."
    return _job("anim_raum", "job_gerade_ebene", *[v.values for v in vs], quality=q)


def _job_dyade(w, q):
    a, b = vektor(w["a"]), vektor(w["b"])
    if len(a) != len(b) or len(a) not in (2, 3):
        return "Animiert wird abᵀ für Vektoren der Ebene oder des Raums (gleich lang)."
    M = Matrix([[x * y for y in b.values] for x in a.values])
    return _job_abbildung_quadratisch(M, q, "A = a bᵀ: alle Bilder liegen auf der Geraden durch a")


def _job_abbildung_3d(w, q):
    A = matrix(w["A"])
    if A.shape != (3, 3):
        return "Dafür braucht es eine 3×3-Matrix."
    P = _optional(w["P"], matrix)
    return _job("anim_raum", "job_abbildung_3d", A, P, "x ↦ A·x im Raum", quality=q)


def _job_orthogonal(w, q):
    return _job_abbildung_quadratisch(matrix(w["A"]), q, "orthogonal: Längen und Winkel bleiben")


def _job_drehachse(w, q):
    return _job("anim_raum", "job_drehachse", vektor(w["r"]), float(parse_number(w["phi"])),
                vektor(w["p"]), quality=q)


def _job_spiegel(w, q):
    xs, r = vektoren(w["x"]), vektor(w["r"])
    if len(r) != 2 or any(len(x) != 2 for x in xs):
        return "Animiert wird in der Ebene: Richtung und Vektoren mit zwei Einträgen."
    return _job("anim_spiegel", "job_spiegel", r, xs, _ja(w, "refl"), quality=q)


def _job_posdef(w, q):
    A = matrix(w["A"])
    if A.shape != (2, 2):
        return "Animiert wird eine symmetrische 2×2-Matrix (bei 3×3 zeigt »Zeichnen« die Fläche)."
    return _job("anim_posdef", "job_posdef", A, quality=q)


def _job_potenz(w, q):
    A = matrix(w["A"])
    if A.shape != (2, 2):
        return "Animiert wird eine 2×2-Matrix mit Startvektor u₀."
    u0 = _optional(w["u0"], vektor) or Vector([1, 0])
    return _job("anim_potenz", "job_potenz", A, u0, _ganz(w["k"], "k"),
                f"A = ({'; '.join(' '.join(fmt(c) for c in r) for r in A.rows)}),  k = {w['k']}",
                quality=q)


def _job_spektral(w, q):
    A = matrix(w["A"])
    if A.shape != (2, 2):
        return "Animiert wird eine symmetrische 2×2-Matrix (A = QΛQᵀ als Gitterbewegung)."
    return _job("anim", "job_from_diagonalisierung", A, quality=q)


# ==========================================================================
# SW 1–2: Gauss im Raum
# ==========================================================================

def _gauss_ebenen(w, d):
    from lialkit.rechnen.solving import gauss_jordan
    Ab = matrix(w["Ab"], augmented=True)
    if Ab.n != 3:
        raise ValueError("Drei Unbekannte: jede Zeile hat vier Einträge (a b c | d)")
    return gauss_jordan(Ab, weg=True, decimal=d)


GAUSS_RAUM = [
    Rechnung(
        "Drei Ebenen schneiden",
        [Feld("Ab", "(A | b), 3 Unbekannte", "2 1 -1 8; -3 -1 2 -11; -2 1 2 -3",
              hilfe="Jede Zeile ist eine Ebene ax + by + cz = d.")],
        _gauss_ebenen,
        zeichne=lambda w: (plots_3d.plot_gauss_ebenen(matrix(w["Ab"], augmented=True)),
                           "Jede Zeile eine Ebene; die Lösungsmenge ist ihr Schnitt."),
        anim=lambda w, q: _job("anim_3d", "job_from_gauss_ebenen",
                               matrix(w["Ab"], augmented=True), quality=q),
        hinweis="SW 2: Ein LGS mit drei Unbekannten hat genau eine Lösung, wenn sich die "
                "drei Ebenen in einem Punkt schneiden."),
]


# ==========================================================================
# SW 1, 3, 6, 7: Vektoren im Raum
# ==========================================================================

def _linearkombination(w, d):
    vs, ks = vektoren(w["v"]), zahlen(w["k"])
    namen = w["namen"].split() or [f"v_{i + 1}" for i in range(len(vs))]
    if len(vs) != len(ks) or len(namen) != len(vs):
        raise ValueError("Zu jedem Vektor gehören genau ein Koeffizient und ein Name")
    if len({len(v) for v in vs}) != 1:
        raise ValueError("Alle Vektoren brauchen gleich viele Einträge")
    summe = Vector([0] * len(vs[0]))
    steps = []
    for k, v, n in zip(ks, vs, namen):
        summe = summe + v.scaled(k)
        steps.append(Step(f"{fmt(k)} · {n}", items=[(n, v), (f"{fmt(k)} {n}", v.scaled(k))]))
    formel = " + ".join(f"{fmt(k)} {n}" for k, n in zip(ks, namen))
    steps.append(Step("Summe", detail=formel, items=[("", summe)]))
    return _ergebnis("Linearkombination", "SW 1, Folie 17: λ₁v₁ + λ₂v₂ + … + λₙvₙ",
                     steps, [(formel, summe)], d)


def _plot_linearkombination(w):
    from lialkit.grafik.plots_3d import plot_linearkombination
    vs = vektoren(w["v"])
    return plot_linearkombination(vs, zahlen(w["k"]),
                                  w["namen"].split() or None)


def _gerade_ebene(w, d):
    from lialkit.rechnen.vectors import Line, Plane
    g = Line(vektor(w["gp"]), vektor(w["gu"]))
    return Plane(vektor(w["ep"]), u=vektor(w["eu"]), v=vektor(w["ev"])).intersect_line(g, decimal=d)


def _plot_gerade_ebene(w):
    from lialkit.grafik.plots_3d import plot_gerade_ebene
    return plot_gerade_ebene((vektor(w["gp"]), vektor(w["gu"])),
                             (vektor(w["ep"]), vektor(w["eu"]), vektor(w["ev"])))


def _kreuz(w, d):
    a, b = vektor(w["a"]), vektor(w["b"])
    if len(a) != 3 or len(b) != 3:
        raise ValueError("Das Vektorprodukt gibt es nur im Raum (drei Einträge)")
    c = a.cross(b)
    return _ergebnis("Vektorprodukt a × b", "SW 1: steht senkrecht auf a und b, Länge = Fläche "
                     "des Parallelogramms.",
                     [Step("Komponenten", detail=r"a \times b = (a_2b_3 - a_3b_2,\ a_3b_1 - a_1b_3,\ "
                           r"a_1b_2 - a_2b_1)", items=[("a", a), ("b", b), (r"a \times b", c)]),
                      Step("Probe", detail=f"(a × b) · a = {fmt(c.dot(a))},  (a × b) · b = {fmt(c.dot(b))}")],
                     [(r"a \times b", c)], d)


def _dyadisch(w, d):
    from lialkit.rechnen.skalarprodukt import dyadisches_produkt
    return dyadisches_produkt(vektor(w["a"]), vektor(w["b"]), decimal=d)


def _plot_kreuz(w):
    from lialkit.grafik.plots_3d import plot_kreuzprodukt
    return plot_kreuzprodukt(vektor(w["a"]), vektor(w["b"]))


VEKTOREN_RAUM = [
    Rechnung(
        "Linearkombination",
        [Feld("v", "Vektoren", "(4,1) (1,2) (-1,3)", hilfe="Eigene Vektoren als (x,y) oder (x,y,z)."),
         Feld("k", "Koeffizienten λᵢ", "3 -2 1"),
         Feld("namen", "Namen", "a b c")],
        _linearkombination, zeichne=_plot_linearkombination, anim=_job_linearkombination,
        hinweis="SW 1, Folie 17 · SW 6 Notiz: eigene Vektoren, z. B. (1,0,0) (0,1,0) mit 3 2."),
    Rechnung(
        "Vektorprodukt im Raum",
        [Feld("a", "a", "2 -3 6"), Feld("b", "b", "-1 4 8")],
        _kreuz, zeichne=_plot_kreuz, anim=_job_kreuz, hinweis="SW 1, Aufgabe 5."),
    Rechnung(
        "Gerade schneidet Ebene",
        [Feld("gp", "g: Stützvektor p", "1 1 7"), Feld("gu", "g: Richtung u", "2 3 4"),
         Feld("ep", "E: Stützvektor p", "1 2 4"), Feld("eu", "E: Spannvektor u", "1 0 1"),
         Feld("ev", "E: Spannvektor v", "0 1 -2")],
        _gerade_ebene, zeichne=_plot_gerade_ebene, anim=_job_gerade_ebene,
        hinweis="SW 1, Folie 21 / Aufgabe 4: g: r = p + λu, E: r = p + λu + µv."),
    Rechnung(
        "Dyadisches Produkt",
        [Feld("a", "a", "1 2 3"), Feld("b", "b", "4 5 6")],
        _dyadisch, anim=_job_dyade, hinweis="SW 7: aᵀb ist eine Zahl, abᵀ eine Matrix vom Rang 1."),
]


# ==========================================================================
# SW 6, 7: Abbildungen im Raum, homogene Koordinaten
# ==========================================================================

def _abbildung_3d(w, d):
    A = matrix(w["A"])
    if A.shape != (3, 3):
        raise ValueError("Dafür braucht es eine 3×3-Matrix")
    P = _optional(w["P"], matrix)
    if P is None:
        P = Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    if P.m != 3:
        raise ValueError("Punkte P spaltenweise, also drei Zeilen")
    Qm = A @ P
    return _ergebnis("Abbildung im Raum", "Q = A·P: die Bilder der Punkte stehen spaltenweise in Q.",
                     [Step("Abbilden", detail="Q = A P", items=[("A", A), ("P", P), ("Q", Qm)])],
                     [("Q", Qm)], d)


def _plot_abbildung_3d(w):
    from lialkit.grafik.plots_3d import plot_abbildung_3d
    return plot_abbildung_3d(matrix(w["A"]), _optional(w["P"], matrix))


def _orthogonal(w, d):
    from lialkit.rechnen.skalarprodukt import pruefe_orthogonal
    return pruefe_orthogonal(matrix(w["A"]), decimal=d, zeilen=_ja(w, "zeilen"))


def _drehung_achse_M(w):
    from lialkit.rechnen.homogen_3d import drehung_achse
    return drehung_achse(vektor(w["r"]), parse_number(w["phi"]), vektor(w["p"]))


def _drehung_achse(w, d):
    M = _drehung_achse_M(w)
    return _ergebnis(
        "Drehung um eine Achse", "SW 7, Aufgabe 9: M = T(p)·R·T(−p), R nach Rodrigues "
        "(cos φ·I + (1 − cos φ)·rrᵀ/rᵀr + sin φ/|r|·[r]×).",
        [Step("Achse", items=[("r", vektor(w["r"])), ("p", vektor(w["p"]))],
              detail=f"φ = {w['phi']}°"),
         Step("Homogene 4×4-Matrix", items=[("M", M)])], [("M", M)], d)


def _f_wuerfel(w, d):
    from lialkit.rechnen.homogen_3d import f_wuerfel
    return f_wuerfel(kante=parse_number(w["kante"]), decimal=d)


def _job_drehzentrum(w, q):
    c, pts = vektor(w["c"]), vektoren(w["P"])
    note = f"M = T(c)·A·T(−c), c = ({', '.join(fmt(v) for v in c.values)})"
    return _job("anim_sw79", "job_drehzentrum", matrix(w["A"]), c.values,
                [p.values for p in pts], note, quality=q)


def _um_zentrum(w, d):
    from lialkit.rechnen.homogen_3d import abbildung_um_zentrum
    pts = vektoren(w["P"])
    P = Matrix([list(x) for x in zip(*[p.values for p in pts])])
    return abbildung_um_zentrum(matrix(w["A"]), tuple(vektor(w["c"]).values), P, decimal=d)


ABBILDUNGEN_RAUM = [
    Rechnung(
        "Abbildung im Raum",
        [Feld("A", "A (3×3)", "1 1 0; 0 1 0; 0 0 2"),
         Feld("P", "Punkte P (optional, spaltenweise)", "",
              hilfe="Leer: Einheitswürfel. Sonst drei Zeilen x; y; z, z. B. 0 1 1 0; 0 0 1 1; 0 0 0 1")],
        _abbildung_3d, zeichne=_plot_abbildung_3d, anim=_job_abbildung_3d,
        hinweis="SW 6 Notiz: Q = A·P im Raum; e₁, e₂, e₃ gehen in die Spalten von A über."),
    Rechnung(
        "Orthogonal prüfen",
        [Feld("A", "A", "0 -1 0; 1 0 0; 0 0 1"),
         Feld("zeilen", "Zeilen statt Spalten prüfen", "1", art="bool")],
        _orthogonal, anim=_job_orthogonal, hinweis="SW 7: A ist orthogonal, wenn AᵀA = I (Spalten) bzw. AAᵀ = I (Zeilen)."),
    Rechnung(
        "Drehung um Achse",
        [Feld("r", "Richtung r", "1 1 1"), Feld("phi", "Winkel φ in Grad", "120"),
         Feld("p", "Punkt p auf der Achse", "0 0 0")],
        _drehung_achse, anim=_job_drehachse,
        zeichne=lambda w: plots_raum.plot_homogen_3d(_drehung_achse_M(w)),
        hinweis="SW 7, Aufgabe 9 (optional): Drehung um die Raumdiagonale um 120° vertauscht die Achsen.",
        dezimal=False),
    Rechnung(
        "F auf dem Würfel",
        [Feld("kante", "Kantenlänge", "6")], _f_wuerfel,
        zeichne=lambda w: plots_raum.plot_f_wuerfel(kante=parse_number(w["kante"])),
        hinweis="SW 7, Aufgabe 8: das F aus Aufgabe 6 auf allen sechs Würfelseiten."),
    Rechnung(
        "Abbildung um ein Zentrum",
        [Feld("A", "A (2×2)", "0 -1; 1 0"), Feld("c", "Zentrum c", "2 3"),
         Feld("P", "Punkte", "(0,0) (1,0) (1,1) (0,1)")],
        _um_zentrum, anim=_job_drehzentrum,
        hinweis="SW 7, Folie 23: erst nach c verschieben, dann A, dann zurück: M = T(c)·A·T(−c)."),
]


# ==========================================================================
# SW 8, 9: Projektion und Regression im Raum
# ==========================================================================

def _projektion(w, d):
    from lialkit.rechnen.regression import kleinste_quadrate
    return kleinste_quadrate(_mat_oder_vektor(w["A"]), vektor(w["b"]), decimal=d)


def _plot_projektion(w):
    from lialkit.grafik.plots_raum import plot_projektion_raum
    return plot_projektion_raum(_mat_oder_vektor(w["A"]), vektor(w["b"]))


def _job_projektion(w, q):
    A, b = _mat_oder_vektor(w["A"]), vektor(w["b"])
    if isinstance(A, Vector) and len(A) == len(b) and len(A) in (2, 3) and not A.is_zero():
        p = A.scaled(b.dot(A) / A.dot(A))          # Projektion von b auf die Gerade durch a
        note = "p = (" + ", ".join(fmt(x) for x in p.values) + ")"
        return _job("anim", "job_from_vectors", "vec_proj", [b.values, A.values, p.values],
                    ["u", "v", "p"], "u = b, v = a, " + note, quality=q)
    if not isinstance(A, Matrix) or A.shape != (3, 2):
        return "Animiert wird die Projektion auf eine Gerade (a) oder eine Ebene im R³ (A ist 3×2)."
    return _job("anim_sw79", "job_projektion_ebene", A, vektor(w["b"]), quality=q)


def _senkrecht(w, d):
    from lialkit.rechnen.regression import senkrecht_zu_spaltenraum
    A = _mat_oder_vektor(w["A"])
    basis = senkrecht_zu_spaltenraum(A)
    steps = [Step("Bedingung", detail=r"A^T b = 0 \Rightarrow P b = 0",
                  note="Notizen SW 9: genau diese b projiziert P auf den Nullvektor.")]
    steps += [Step(f"Basisvektor {i}", items=[(f"b_{i}", v)]) for i, v in enumerate(basis, 1)]
    return _ergebnis("Vektoren mit Projektion 0", "Basis aller b mit Aᵀb = 0 (ganzzahlig skaliert).",
                     steps, [(f"b_{i}", v) for i, v in enumerate(basis, 1)], d)


def _normalmatrix(w, d):
    from lialkit.rechnen.regression import normalmatrix
    return normalmatrix(_mat_oder_vektor(w["A"]), decimal=d)


def _regressionsebene(w, d):
    from lialkit.rechnen.multiple_regression import mehrfachregression
    X, y = _beobachtungen(w["daten"])
    return mehrfachregression(X, y, decimal=d)


def _plot_regressionsebene(w):
    X, y = _beobachtungen(w["daten"])
    if len(X[0]) != 2:
        return None, "Die Regressionsebene gibt es bei genau zwei Einflussgrössen."
    from lialkit.grafik.plots_raum import plot_regressionsebene
    return plot_regressionsebene(X, y)


def _job_regressionsebene(w, q):
    X, y = _beobachtungen(w["daten"])
    if len(X[0]) != 2:
        return "Die Regressionsebene gibt es bei genau zwei Einflussgrössen."
    return _job("anim_sw79", "job_regressionsebene", X, y, quality=q)


def _pqm(w, d):
    from lialkit.rechnen.multiple_regression import pruefe_pqm
    X, y = _beobachtungen(w["daten"])
    return pruefe_pqm(X, y, decimal=d)


_GEWICHTHEBER = "(2,1.1,93) (2,1.9,106) (4,2,146) (5,1.5,140) (7,2.1,158)"

PROJEKTION_RAUM = [
    Rechnung(
        "Projektion im Raum",
        [Feld("A", "a oder A (Spalten)", "1 0; 1 1; 1 2",
              hilfe="Eine Zeile = Vektor a (Gerade), sonst Matrix A, deren Spalten die Ebene aufspannen."),
         Feld("b", "b", "6 0 0")],
        _projektion, zeichne=_plot_projektion, anim=_job_projektion,
        hinweis="SW 8, Folien 13–17: p = Ax̂ mit x̂ = (AᵀA)⁻¹Aᵀb, Fehler e = b − p ⟂ C(A)."),
    Rechnung(
        "Vektoren mit Projektion 0",
        [Feld("A", "a oder A", "2 2 1")], _senkrecht,
        hinweis="SW 8, Aufgabe 2a: zu a = (2, 2, 1) gibt es zwei unabhängige solche b."),
    Rechnung(
        "Normalmatrix AᵀA",
        [Feld("A", "A", "1 2; 2 4; 3 6")], _normalmatrix,
        hinweis="SW 8, Aufgabe 6: abhängige Spalten ⇒ AᵀA nicht invertierbar."),
    Rechnung(
        "Regressionsebene",
        [Feld("daten", "Beobachtungen (x₁, x₂, y)", _GEWICHTHEBER)],
        _regressionsebene, zeichne=_plot_regressionsebene, anim=_job_regressionsebene,
        hinweis="SW 9, Folie 21 (Gewichtheber): y = b₀ + b₁x₁ + b₂x₂ als Ebene im Raum."),
    Rechnung(
        "P, Q, M prüfen",
        [Feld("daten", "Beobachtungen (x₁, …, xₙ, y)", _GEWICHTHEBER)], _pqm,
        hinweis="SW 9: P = X(XᵀX)⁻¹Xᵀ, Q = I − P, M zentriert; symmetrisch und idempotent."),
]


# ==========================================================================
# SW 10: Eigenwerte
# ==========================================================================

def _plot_eigen(w):
    from lialkit.grafik.plots_eigen import plot_eigen, plot_eigen_3d
    A = matrix(w["A"])
    if A.shape == (2, 2):
        return plot_eigen(A), "Links Ax = λx auf den Eigenrichtungen, rechts der Eigenvektor-Stern."
    if A.shape == (3, 3):
        return plot_eigen_3d(A)
    return None, "Gezeichnet werden 2×2- und 3×3-Matrizen."


def _job_eigen(w, q):
    A = matrix(w["A"])
    if A.shape != (2, 2):
        return "Die Eigenvektor-Animation zeigt 2×2-Matrizen."
    return _job("anim_eigen", "job_from_eigen", A.rows, quality=q)


def _projektion_reflexion(w, d):
    xs, r = vektoren(w["x"]), vektor(w["r"])
    if len(r) != 2 or any(len(x) != 2 for x in xs):
        raise ValueError("In der Ebene: Richtung und Vektoren mit zwei Einträgen")
    if r.is_zero():
        raise ValueError("Die Richtung darf nicht 0 sein")
    rr = r.dot(r)
    P = Matrix([[r[i] * r[j] / rr for j in range(2)] for i in range(2)])
    R = Matrix([[2 * P[i, j] - (i == j) for j in range(2)] for i in range(2)])
    steps = [Step("Projektion und Reflexion", detail=r"P = \frac{r r^T}{r^T r}, \quad R = 2P - I",
                  items=[("P", P), ("R", R)],
                  note="Eigenwerte: P hat 1 (auf der Geraden) und 0 (senkrecht), R hat 1 und −1.")]
    hl = []
    for k, x in enumerate(xs, 1):
        Px, Rx = Vector((P @ x.as_matrix()).column(0)), Vector((R @ x.as_matrix()).column(0))
        steps.append(Step(f"Vektor {k}", items=[("x", x), ("Px", Px), ("Rx", Rx)]))
        hl += [(f"P x_{k}", Px), (f"R x_{k}", Rx)]
    return _ergebnis("Projektion und Reflexion an einer Geraden", "SW 10, Aufgaben 1 und 5.",
                     steps, [("P", P), ("R", R)] + hl, d)


def _plot_proj_refl(w):
    from lialkit.grafik.plots_eigen import plot_projektion_reflexion
    return plot_projektion_reflexion(*[tuple(float(c) for c in x) for x in vektoren(w["x"])],
                                     richtung=tuple(float(c) for c in vektor(w["r"])),
                                     reflexion=_ja(w, "refl"))


def _spektral(w, d):
    from lialkit.rechnen.eigen import spektralzerlegung
    return spektralzerlegung(matrix(w["A"]), absteigend=_ja(w, "ab"), decimal=d)


EIGEN = [
    Rechnung(
        "Eigenwerte und Eigenvektoren",
        [Feld("A", "A (2×2 oder 3×3)", "2 1; 1 2"),
         Feld("ab", "absteigend sortieren (λ₁ ≥ λ₂)", "1", art="bool")],
        lambda w, d: eigen.eigenwerte(matrix(w["A"]), absteigend=_ja(w, "ab"), decimal=d),
        zeichne=_plot_eigen, anim=_job_eigen,
        hinweis="SW 10: det(A − λI) = 0 ist die charakteristische Gleichung; dann (A − λI)x = 0."),
    Rechnung(
        "Charakteristisches Polynom",
        [Feld("A", "A", "2 1; 1 2")],
        lambda w, d: eigen.charakteristisches_polynom(matrix(w["A"]), decimal=d),
        hinweis="SW 10: p(λ) = det(A − λI)."),
    Rechnung(
        "Eigenschaften",
        [Feld("A", "A", "2 1; 1 2"), Feld("k", "Potenz k", "2"), Feld("c", "Verschiebung c", "1")],
        lambda w, d: eigen.eigenwert_eigenschaften(matrix(w["A"]), _ganz(w["k"], "k"), parse_number(w["c"]), decimal=d),
        hinweis="SW 10: Aᵏ hat λᵏ, A + cI hat λ + c, A⁻¹ hat 1/λ; Spur = Σλ, det = Πλ."),
    Rechnung(
        "Spektralzerlegung",
        [Feld("A", "A (symmetrisch)", "1 3; 3 1"),
         Feld("ab", "absteigend sortieren (λ₁ ≥ λ₂)", "1", art="bool")],
        _spektral, anim=_job_spektral,
        zeichne=lambda w: plots_eigen.plot_spektralzerlegung(matrix(w["A"]), absteigend=_ja(w, "ab")),
        hinweis="SW 10: A = QΛQᵀ = Σ λᵢ qᵢqᵢᵀ, nur für symmetrische A."),
    Rechnung(
        "Projektion und Reflexion",
        [Feld("x", "Vektoren x", "(1,3)"), Feld("r", "Richtung der Geraden", "1 1"),
         Feld("refl", "Reflexion R = 2P − I zeigen", "1", art="bool")],
        _projektion_reflexion, zeichne=_plot_proj_refl, anim=_job_spiegel,
        hinweis="SW 10, Aufgaben 1 und 5: Standard ist die Gerade x₂ = x₁."),
]


# ==========================================================================
# SW 11: Diagonalisierung
# ==========================================================================

def _plot_pd(w):
    from lialkit.grafik import plots_diagonalisierung as P
    A = matrix(w["A"])
    if A.shape == (2, 2):
        return P.plot_quadratische_form(A)
    if A.shape == (3, 3):
        return P.plot_quadratische_form_3d(A)
    return None, "Gezeichnet werden 2×2- und 3×3-Matrizen."


def _plot_potenz(w):
    A, u0 = matrix(w["A"]), _optional(w["u0"], vektor)
    if A.shape != (2, 2) or u0 is None:
        return None, "Die Potenzfolge wird für 2×2 mit Startvektor u₀ gezeichnet."
    from lialkit.grafik.plots_diagonalisierung import plot_potenzfolge
    return plot_potenzfolge(A.rows, tuple(u0.values), _ganz(w["k"], "k"))


def _plot_diag(w):
    A = matrix(w["A"])
    if A.shape != (2, 2):
        return None, "Gezeichnet wird A = VΛV⁻¹ für 2×2-Matrizen."
    from lialkit.grafik.plots_diagonalisierung import plot_diagonalisierung
    return plot_diagonalisierung(A.rows)


def _job_diag(w, q):
    A = matrix(w["A"])
    if A.shape != (2, 2):
        return "Animiert wird eine diagonalisierbare 2×2-Matrix."
    return _job("anim", "job_from_diagonalisierung", A, quality=q)


def _markov_A() -> str:
    from lialkit.rechnen.diagonalisierung import PAGERANK_A
    return "; ".join(" ".join(fmt(v) for v in row) for row in PAGERANK_A.rows)


DIAGONALISIERUNG = [
    Rechnung(
        "Positiv definit",
        [Feld("A", "A (symmetrisch)", "1 -2; -2 6")],
        lambda w, d: diag.positiv_definit(matrix(w["A"]), decimal=d),
        zeichne=_plot_pd, anim=_job_posdef,
        hinweis="SW 11: xᵀAx > 0 für alle x ≠ 0 ⇔ alle Eigenwerte > 0 ⇔ alle oberen linken "
                "Determinanten > 0."),
    Rechnung(
        "Diagonalisieren",
        [Feld("A", "A", "2 1; 6 1")],
        lambda w, d: diag.diagonalisieren(matrix(w["A"]), decimal=d),
        zeichne=_plot_diag, anim=_job_diag,
        hinweis="SW 11: A = VΛV⁻¹ bzw. Λ = V⁻¹AV; sonst Jordan-Form A = MJM⁻¹."),
    Rechnung(
        "Ähnlich",
        [Feld("A", "A", "2 1; 6 1"), Feld("B", "B", "4 0; 0 -1"),
         Feld("M", "M (optional)", "", hilfe="Mit M wird MB = AM geprüft.")],
        lambda w, d: diag.aehnlich(matrix(w["A"]), matrix(w["B"]), _optional(w["M"], matrix), decimal=d),
        hinweis="SW 11, Folie 17: B = M⁻¹AM; ähnliche Matrizen haben gleiche Spur, "
                "Determinante und Eigenwerte."),
    Rechnung(
        "Potenzen",
        [Feld("A", "A", "1 2; 1 0"), Feld("k", "k", "5"), Feld("u0", "u₀ (optional)", "1 0")],
        lambda w, d: diag.potenz(matrix(w["A"]), _ganz(w["k"], "k"), _optional(w["u0"], vektor), decimal=d),
        zeichne=_plot_potenz, anim=_job_potenz,
        hinweis="SW 11, Folien 21–25: Aᵏ = VΛᵏV⁻¹, uₖ = Aᵏu₀."),
    Rechnung(
        "Markov (PageRank)",
        [Feld("A", "A (Spalten summieren zu 1)", _markov_A()), Feld("x0", "x₀", "1 0 0 0")],
        lambda w, d: diag.markov(matrix(w["A"]), vektor(w["x0"]), decimal=d),
        hinweis="SW 11, Folie 26: xₖ₊₁ = Axₖ strebt gegen den stationären Vektor (A − I)x = 0.",
        dezimal=True),
    Rechnung(
        "Matrixprodukt auf drei Arten",
        [Feld("A", "A", "1 2; 3 4"), Feld("B", "B", "5 6; 7 8")],
        lambda w, d: diag.matrixprodukt_drei_arten(matrix(w["A"]), matrix(w["B"]), decimal=d),
        hinweis="SW 11: Zeile mal Spalte, Spaltenkombinationen und Summe von Spalte mal Zeile."),
]


# ==========================================================================
# SW 12: Singulärwertzerlegung
# ==========================================================================

def _plot_svd(w):
    from lialkit.grafik import plots_svd as P
    A = matrix(w["A"])
    figs = []
    if A.shape == (2, 2):
        figs.append(P.plot_svd_abbildung(A))
    elif A.shape == (3, 3):
        figs.append(P.plot_svd_kugel(A))
    figs.append(P.plot_singulaerwerte(A, k=None))
    return figs, "Oben: Kreis bzw. Kugel → Ellipse (2×2, 3×3). Unten: σ₁ ≥ σ₂ ≥ … ≥ 0."


def _job_svd(w, q):
    A = matrix(w["A"])
    if A.shape != (2, 2):
        return "Animiert wird eine 2×2-Matrix (Kreis → Vᵀ → Σ → U → Ellipse)."
    return _job("anim", "job_from_svd", A, quality=q)


def _plot_kompression(w):
    from lialkit.grafik.plots_svd import plot_bildkompression
    ks = tuple(_ganz(str(k), "k") for k in zahlen(w["ks"]))
    return plot_bildkompression(ks=ks), "Testbild 49×83 mit k Singulärwerten (Folie 6)."


SVD = [
    Rechnung(
        "Singulärwertzerlegung",
        [Feld("A", "A (m×n)", "4 4; -3 3")],
        lambda w, d: svd.singulaerwertzerlegung(matrix(w["A"]), decimal=d),
        zeichne=_plot_svd, anim=_job_svd,
        hinweis="SW 12: A = UΣVᵀ; σᵢ = √λᵢ(AᵀA), vᵢ Eigenvektoren von AᵀA, uᵢ = Avᵢ/σᵢ."),
    Rechnung(
        "Bildkompression",
        [Feld("m", "m (Zeilen)", "49"), Feld("n", "n (Spalten)", "83"), Feld("r", "r (Rang)", "10"),
         Feld("ks", "k für die Zeichnung", "5 10 15 20 25")],
        lambda w, d: svd.bildkompression(_ganz(w["m"], "m"), _ganz(w["n"], "n"), _ganz(w["r"], "r"), decimal=d),
        zeichne=_plot_kompression,
        hinweis="SW 12, Folie 8: (m + 1 + n)·r statt m·n Werte."),
]


# ==========================================================================
# SW 13: Singulärwertzerlegung II, PCA, Pseudoinverse
# ==========================================================================

_BAKTERIEN = "0 0; 1 1; 1 2; 2 1; 2 3; 3 2; 3 4; 4 3; 4 4; 5 5"


def _np(M: Matrix):
    import numpy as np
    return np.array([[float(x) for x in r] for r in M.rows])


def _zeichne_pca(fn_namen):
    """Zeichnungen aus plots_pca; sie gibt es nur für zwei Variablen (Ebene)."""
    def zeichne(w):
        from lialkit.grafik import plots_pca as P
        X = matrix(w["X"])
        if X.n != 2:
            return None, "Gezeichnet werden Daten mit zwei Variablen (zwei Spalten)."
        Z = _np(pca.zentrierte_datenmatrix(X).X)
        figs = []
        for name in fn_namen:
            if name == "zentrierung":
                figs.append(P.plot_pca_zentrierung(_np(X)))
            elif name == "hauptachsen":
                figs.append(P.plot_pca_hauptachsen(Z))
            elif name == "projektion":
                figs.append(P.plot_pca_projektion(Z, k=1))
            elif name == "scores":
                figs.append(P.plot_pca_scores(Z))
        return figs, "Rohdaten, Schwerpunkt und zentrierte Daten." if fn_namen == ["zentrierung"] else \
            "Hauptachsen vᵢ (Länge √λᵢ), Projektion auf die erste Hauptachse, Scores im Hauptachsensystem."
    return zeichne


def _plot_pseudoinverse(w):
    from lialkit.grafik import plots_pca as P
    A = matrix(w["A"])
    if A.shape != (2, 2):
        return None, "Gezeichnet wird eine 2×2-Matrix: Einheitskreis unter A und unter A⁺."
    return P.plot_pseudoinverse(_np(A)), "Links: Bild des Einheitskreises unter A, rechts unter A⁺."


PCA_SEITE = [
    Rechnung(
        "Zentrierte Datenmatrix",
        [Feld("X", "X̃ (Samples in Zeilen, Variablen in Spalten)", _BAKTERIEN)],
        lambda w, d: pca.zentrierte_datenmatrix(matrix(w["X"]), decimal=d),
        zeichne=_zeichne_pca(["zentrierung"]),
        hinweis="SW 13, Folie 12: X = MX̃ mit M = I − (1/m)11ᵀ; (1/m)11ᵀX̃ enthält die Spaltenmittelwerte."),
    Rechnung(
        "Kovarianzmatrix",
        [Feld("X", "X̃ (nicht zentriert)", _BAKTERIEN)],
        lambda w, d: pca.kovarianzmatrix(matrix(w["X"]), decimal=d),
        zeichne=_zeichne_pca(["hauptachsen"]),
        hinweis="SW 13, Folie 13: C = XᵀX/(m−1); Diagonale = Varianzen, daneben Kovarianzen."),
    Rechnung(
        "Hauptkomponentenanalyse",
        [Feld("X", "X̃ (nicht zentriert)", _BAKTERIEN), Feld("k", "k (Hauptkomponenten, leer = ≥ 90 %)", "")],
        lambda w, d: pca.hauptkomponentenanalyse(
            matrix(w["X"]), k=_optional(w["k"], lambda t: _ganz(t, "k")), decimal=d),
        zeichne=_zeichne_pca(["hauptachsen", "projektion", "scores"]),
        hinweis="SW 13, Folien 16, 17: C = VΛVᵀ oder X = UΣVᵀ mit λᵢ = σᵢ²/(m−1); Scores UΣ = XV."),
    Rechnung(
        "Eigenwertzerlegung C = VΛVᵀ",
        [Feld("A", "C (symmetrisch)", "5/2 13/6; 13/6 5/2")],
        lambda w, d: pca.eigenwertzerlegung_symmetrisch(matrix(w["A"]), decimal=d),
        hinweis="SW 13, Folie 16: orthonormale Eigenvektoren von C sind die Hauptachsen."),
    Rechnung(
        "Kompakte SVD",
        [Feld("A", "A (m×n)", "1 1; -1 -1")],
        lambda w, d: pca.reduzierte_svd(matrix(w["A"]), decimal=d),
        hinweis="SW 13, Folien 7, 8: A = UᵣΣᵣVᵣᵀ, nur die r Singulärwerte ungleich 0."),
    Rechnung(
        "Pseudoinverse",
        [Feld("A", "A (m×n)", "1 1; -1 -1")],
        lambda w, d: pca.pseudoinverse(matrix(w["A"]), decimal=d),
        zeichne=_plot_pseudoinverse,
        hinweis="SW 13, Folien 19 bis 21: A⁺ = VΣ⁺Uᵀ; AA⁺A = A, A⁺AA⁺ = A⁺, AA⁺ und A⁺A symmetrisch."),
    Rechnung(
        "Pseudoinverse als Grenzwert",
        [Feld("A", "A (m×n)", "1 1; 2 2")],
        lambda w, d: pca.pseudoinverse_grenzwert(matrix(w["A"]), decimal=d),
        hinweis="SW 13, Blatt Aufgabe 6: A⁺ = lim (AᵀA + δ²I)⁻¹Aᵀ für δ² → 0."),
    Rechnung(
        "Regression mit Pseudoinverse",
        [Feld("X", "X (Designmatrix, erste Spalte 1)", "1 0; 1 1; 1 2"), Feld("y", "y", "1 2 4")],
        lambda w, d: pca.regression_pseudoinverse(matrix(w["X"]), zahlen(w["y"]), decimal=d),
        hinweis="SW 13, Folie 21: b̂ = (XᵀX)⁺Xᵀy, auch wenn XᵀX nicht invertierbar ist."),
]
