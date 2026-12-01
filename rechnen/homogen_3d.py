#!/usr/bin/env python3
"""
Homogene Koordinaten in 3D und Drehung um ein beliebiges Zentrum (SW 7).

Die 2D-Bausteine (`homogen`, `verschiebung`, `zusammensetzen`) stehen in
abbildung.py. Hier kommen die 4×4-Matrizen der Folien 25 und 26 dazu und die
Übung von Folie 23: erst das Zentrum in den Ursprung schieben, dann drehen,
dann zurückschieben, also M = T(c) · R(φ) · T(−c).

Winkel im Gradmass, positiv gegen den Uhrzeigersinn (Rechte-Hand-Regel um die
jeweilige Achse). Bei Vielfachen von 90° bleiben die Einträge exakt.
"""

from __future__ import annotations

from .abbildung import (_glatt, BUCHSTABE_F_AUFGABE, BUCHSTABE_F_FOLIEN, ZusammensetzungResult, drehung, homogen,
                        homogen_punkte, punkte, verschiebung, zusammensetzen)
from fractions import Fraction

from .core import Matrix, Vector, parse_number
from .render import Result, Step

#: Drehzentrum der Übung auf Folie 23.
ZENTRUM_FOLIE_23 = (2, 3)


def drehung_3d(achse: str, winkel_grad) -> Matrix:
    """
    4×4-Matrix der Drehung um die x-, y- oder z-Achse in homogenen Koordinaten
    (Folie 25). `achse` ist "x", "y" oder "z".

    Rot_y hat das Vorzeichen anders als Rot_x und Rot_z: [[c, 0, s], [0, 1, 0], [−s, 0, c]].
    """
    d = drehung(winkel_grad)
    c, s = d[0, 0], d[1, 0]
    if achse == "x":
        zeilen = [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]]
    elif achse == "y":
        zeilen = [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]]
    elif achse == "z":
        zeilen = [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    else:
        raise ValueError("achse ist 'x', 'y' oder 'z'")
    return Matrix(zeilen)


def verschiebung_3d(u, v, w) -> Matrix:
    """4×4-Matrix der Verschiebung um (u, v, w) in homogenen Koordinaten (Folie 26)."""
    u, v, w = parse_number(u), parse_number(v), parse_number(w)
    return Matrix([[1, 0, 0, u], [0, 1, 0, v], [0, 0, 1, w], [0, 0, 0, 1]])


def abbildung_um_zentrum(A, zentrum=ZENTRUM_FOLIE_23, P=None, namen=("T(-c)", "A", "T(c)"),
                         decimal: bool = False) -> ZusammensetzungResult:
    """
    Eine 2×2-Abbildung A (Drehung, Spiegelung, Skalierung, …) um das Zentrum c
    statt um den Ursprung: M = T(c)·A·T(−c), wie in der Übung von Folie 23.

    Rechenweg: T(−c) schiebt c in den Ursprung, A wirkt, T(c) schiebt zurück;
    das Zentrum bleibt fest. P sind die Punkte spaltenweise (Standard: der
    Buchstabe F von Folie 23; die Zeile mit den Einsen wird ergänzt).
    `.matrix` ist die 3×3-Matrix in homogenen Koordinaten.
    """
    cx, cy = parse_number(zentrum[0]), parse_number(zentrum[1])
    P = BUCHSTABE_F_FOLIEN if P is None else punkte(P)
    P = homogen_punkte(P) if P.m == 2 else P
    out = zusammensetzen(verschiebung(-cx, -cy), homogen(A), verschiebung(cx, cy),
                         namen=namen, P=P, decimal=decimal)
    out.title = "Abbildung um ein beliebiges Zentrum"
    out.summary = ("M = T(c)·A·T(−c): erst das Zentrum in den Ursprung, dann "
                   "abbilden, dann zurückschieben.")
    out.zentrum = (cx, cy)
    out.steps.append(Step(
        "Das Zentrum bleibt fest",
        detail=r"M \cdot (c_x, c_y, 1)^T = (c_x, c_y, 1)^T",
        items=[("M\\,c", out.matrix @ Matrix([[cx], [cy], [1]]))],
        note="Probe: der Fixpunkt ist das Zentrum."))
    return out


def drehung_um_zentrum(winkel_grad, zentrum=ZENTRUM_FOLIE_23, P=None,
                       decimal: bool = False) -> ZusammensetzungResult:
    """
    Drehung um das Zentrum c statt um den Ursprung (Übung Folie 23):
    M = T(c)·Rot(φ)·T(−c). P wie bei `abbildung_um_zentrum`.
    """
    out = abbildung_um_zentrum(drehung(winkel_grad), zentrum, P,
                               namen=("T(-c)", "R", "T(c)"), decimal=decimal)
    out.title = "Drehung um ein beliebiges Zentrum"
    out.summary = ("M = T(c)·R·T(−c): erst das Zentrum in den Ursprung, dann "
                   "drehen, dann zurückschieben.")
    return out


# ==========================================================================
# Übungsblatt SW7, Aufgaben 6 bis 9
# ==========================================================================

#: Buchstabe F der Aufgaben 6 und 7 (SW7): das F aus SW5 Aufgabe 2, um (−2, −2)
#: verschoben, so dass es um den Ursprung liegt (abgelesen aus der Zeichnung).
BUCHSTABE_F_SW7 = Matrix([[v - 2 for v in r] for r in BUCHSTABE_F_AUFGABE.rows])


def drehung_achse(richtung, winkel_grad, punkt=(0, 0, 0)) -> Matrix:
    """
    4×4-Matrix der Drehung um eine beliebige Gerade (SW7 Aufgabe 9, Wikipedia
    »Drehung um eine Ursprungsgerade«): Achse durch `punkt` mit Richtung r.

    R = cos φ·I + (1 − cos φ)·rrᵀ/(rᵀr) + sin φ/|r|·[r]×, dann wie bei Folie 23
    M = T(p)·R·T(−p). Für r = e₁, e₂, e₃ und p = 0 kommt drehung_3d heraus.
    """
    r = Vector(richtung)
    if len(r) != 3 or r.is_zero():
        raise ValueError("Die Richtung braucht drei Einträge und darf nicht 0 sein")
    d = drehung(winkel_grad)
    c, s = d[0, 0], d[1, 0]
    rr = r.norm_squared()
    l = r.norm()
    l = l if isinstance(l, Fraction) else Fraction(l).limit_denominator(10 ** 12)
    x, y, z = r.values
    kreuz = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
    R3 = [[c * (i == j) + (1 - c) * r[i] * r[j] / rr + s / l * kreuz[i][j]
           for j in range(3)] for i in range(3)]
    R = Matrix([row + [0] for row in R3] + [[0, 0, 0, 1]])
    p = [parse_number(v) for v in punkt]
    return _glatt(verschiebung_3d(*p) @ R @ verschiebung_3d(*[-v for v in p]))


def abbilden_3d(M, P) -> Matrix:
    """Punkte P (3×n, spaltenweise) mit der 4×4-Matrix M abbilden; Ergebnis 3×n."""
    M = M if isinstance(M, Matrix) else Matrix(M)
    Q = M @ homogen_punkte(punkte(P))
    return Matrix(Q.rows[:3])


#: Die sechs Seiten des Würfels in Aufgabe 8: Name und Drehung um den Mittelpunkt.
_WUERFEL_SEITEN = (("Boden z = 0", None), ("Deckel", ("x", 180)),
                   ("Seite y", ("x", 90)), ("Seite y gegenüber", ("x", -90)),
                   ("Seite x", ("y", -90)), ("Seite x gegenüber", ("y", 90)))


class WuerfelResult(Result):
    title = "Der Buchstabe F auf den sechs Würfelseiten"

    def __init__(self, seiten, kante, decimal: bool = False):
        super().__init__(decimal)
        self.seiten, self.kante = seiten, kante
        self.summary = ("Jede Seite entsteht aus dem F am Boden: M = T(c)·Rot·T(−c), "
                        "gedreht um den Würfelmittelpunkt c.")
        self.highlights = [(n.replace(" ", r"\ "), M) for n, M, _ in seiten[1:3]]


def f_wuerfel(F=BUCHSTABE_F_AUFGABE, kante=6, decimal: bool = False) -> WuerfelResult:
    """
    SW7 Aufgabe 8: das F auf alle sechs Seiten eines Würfels mit Kante `kante`.

    Das F liegt um (1, 1) verschoben am Boden (z = 0); die anderen Seiten
    entstehen durch 4×4-Drehungen (Folie 25) um den Mittelpunkt c des Würfels,
    M = T(c)·Rot·T(−c). Die Lösung verweist auf ein Notebook, das nicht
    vorliegt; die Lage der F ist aus der Zeichnung des Blatts nachgebaut.
    `.seiten` ist eine Liste (Name, M, Bildpunkte 3×n).
    """
    F = punkte(F)
    k = parse_number(kante)
    boden = Matrix([[v + 1 for v in F.rows[0]], [v + 1 for v in F.rows[1]],
                    [0] * F.width])
    c = k / 2
    seiten, steps = [], [Step("Das F am Boden (z = 0)", items=[("F", boden)],
                              note="Aus dem F von SW5 Aufgabe 2, um (1, 1) verschoben.")]
    for name, rot in _WUERFEL_SEITEN:
        M = Matrix.identity(4) if rot is None else (
            verschiebung_3d(c, c, c) @ drehung_3d(*rot) @ verschiebung_3d(-c, -c, -c))
        seiten.append((name, M, abbilden_3d(M, boden)))
        if rot is not None:
            steps.append(Step(f"{name}: Drehung um die {rot[0]}-Achse um {rot[1]}°",
                              detail=r"M = T(c)\,\mathrm{Rot}_" + rot[0] + r"\,T(-c)",
                              items=[("M", M)]))
    out = WuerfelResult(seiten, k, decimal)
    out.steps = steps
    return out
