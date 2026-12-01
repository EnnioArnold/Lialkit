#!/usr/bin/env python3
"""
Die Übungsaufgaben aus den Semesterwochen 1 bis 9.

Die Aufgaben stehen hier als Daten, nicht als fertige Antworten. Du holst
dir eine Aufgabe, rechnest selbst und vergleichst — das ist der Zweck.
`loese(...)` rechnet sie durch, wenn du kontrollieren willst.

    from lialkit.exercises import aufgabe, liste, loese

    liste("SW3")              # was es gibt
    a = aufgabe("SW3.1a")     # die Daten
    loese("SW3.1a")           # mit Rechenweg
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from ..rechnen.abbildung import (BUCHSTABE_F_AUFGABE, BUCHSTABE_F_FOLIEN, EINHEITSQUADRAT,
                                 PHI_REIHE)
from ..rechnen.core import Matrix, Vector


@dataclass
class Exercise:
    """Eine Aufgabe mit ihren Daten und dem passenden Verfahren."""
    key: str
    week: str
    title: str
    task: str
    data: dict = field(default_factory=dict)
    method: str = ""
    note: str = ""

    def __repr__(self) -> str:
        lines = [f"{self.key} — {self.title}", f"  {self.task}"]
        for name, value in self.data.items():
            if isinstance(value, Matrix):
                lines.append(f"  {name} = {value!r}")
            elif isinstance(value, Vector):
                lines.append(f"  {name} = {value!r}")
            else:
                lines.append(f"  {name} = {value}")
        if self.note:
            lines.append(f"  Hinweis: {self.note}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        import html
        rows = []
        for name, value in self.data.items():
            if isinstance(value, (Matrix, Vector)):
                from ..rechnen.render import tex_any
                rows.append(f"<div>$$ {name} = {tex_any(value)} $$</div>")
            else:
                rows.append(f"<div>{html.escape(name)} = "
                            f"{html.escape(str(value))}</div>")
        note = (f"<p style='color:#86868b;font-size:12px'>"
                f"{html.escape(self.note)}</p>" if self.note else "")
        return (
            "<div style=\"font-family:-apple-system,BlinkMacSystemFont,"
            "'Segoe UI',Helvetica,sans-serif\">"
            f"<p style='font-weight:600;margin:0'>{html.escape(self.key)} — "
            f"{html.escape(self.title)}</p>"
            f"<p style='color:#6e6e73;font-size:13px;margin:2px 0 10px'>"
            f"{html.escape(self.task)}</p>" + "".join(rows) + note + "</div>")


# ==========================================================================
# Die Sammlung
# ==========================================================================

def _m(rows, augmented=False) -> Matrix:
    return Matrix(rows, augmented)


EXERCISES: dict[str, Exercise] = {}


def _add(ex: Exercise):
    EXERCISES[ex.key] = ex


# -- Semesterwoche 1: Vektoren, Geraden, Ebenen ----------------------------

_add(Exercise(
    "SW1.2", "SW1", "Gleichungssystem in Stufenform",
    "Erweiterte Koeffizientenmatrix angeben und das System lösen.",
    {"A|b": _m([[2, 5, -2, -3], [0, 3, 2, 7], [0, 0, 5, 10]], True)},
    "gauss",
    "Die Matrix steht schon in Stufenform — reines Rückwärtseinsetzen."))

_add(Exercise(
    "SW1.3", "SW1", "Schnittpunkt zweier Geraden",
    "Schnittpunkt von g und h bestimmen.",
    {"g": ((1, 1), (2, 1)), "h": ((1, 4), (1, -1))},
    "lines",
    "Gleichsetzen führt auf zwei Gleichungen für λ und μ."))

_add(Exercise(
    "SW1.4", "SW1", "Gerade schneidet Ebene",
    "Schnittpunkt der Geraden g mit der Ebene E bestimmen.",
    {"g": ((1, 1, 7), (2, 3, 4)),
     "E": ((1, 2, 4), (1, 0, 1), (0, 1, -2))},
    "line_plane",
    "Erst die Ebene in Koordinatenform, dann die Gerade einsetzen."))

_add(Exercise(
    "SW1.5", "SW1", "Skalar- und Vektorprodukt",
    "Längen, Skalarprodukt, Winkel und Vektorprodukt von u und v.",
    {"u": Vector([2, -3, 6]), "v": Vector([-1, 4, 8])},
    "vectors",
    "Beide Längen gehen hier exakt auf — 49 und 81 sind Quadratzahlen."))

# -- Semesterwoche 2: Gauss-Elimination ------------------------------------

_add(Exercise(
    "SW2.3", "SW2", "System mit eindeutiger Lösung",
    "Erweiterte Matrix angeben, auf Zeilenstufenform bringen, lösen.",
    {"A|b": _m([[6, -1, -1, 4], [1, 1, 10, -6], [2, -1, 1, -2]], True)},
    "gauss"))

_SW2_4 = [
    ([[1, 1, 2, 8], [-1, -2, 3, 1], [3, -7, 4, 10]], "eindeutig"),
    ([[2, 2, 2, 0], [-2, 5, 2, 1], [8, 1, 4, -1]], "eindeutig"),
    ([[1, -1, 2, -1, -1], [2, 1, -2, -2, -2], [-1, 2, -4, 1, 1],
      [3, 0, 0, -3, -3]], "unendlich viele"),
    ([[0, -2, 3, 1], [3, 6, -3, -2], [6, 6, 3, 5]], "eindeutig"),
    ([[2, -3, -2], [2, 1, 1], [3, 2, 1]], "überbestimmt"),
    ([[3, 2, -1, -15], [5, 3, 2, 0], [3, 1, 3, 11], [-6, -4, 2, 30]],
     "überbestimmt"),
    ([[4, -8, 12], [3, -6, 9], [-2, 4, -6]], "unendlich viele"),
    ([[0, 10, -4, 1, 1], [1, 4, -1, 1, 2], [3, 2, 1, 2, 5],
      [-2, -8, 2, -2, -4], [1, -6, 3, 0, 1]], "unendlich viele"),
]
for _i, (_rows, _kind) in enumerate(_SW2_4, 1):
    _add(Exercise(
        f"SW2.4.{_i}", "SW2", f"Lösungsmenge bestimmen ({_i})",
        "Die Lösungsmenge des Gleichungssystems bestimmen.",
        {"A|b": _m(_rows, True)}, "gauss",
        f"Erwartet: {_kind}."))

# -- Semesterwoche 3: LR-Zerlegung -----------------------------------------

_add(Exercise(
    "SW3.1a", "SW3", "LR-Zerlegung, 2×2",
    "Das System mittels LR-Zerlegung lösen.",
    {"A": _m([[3, -6], [-2, 5]]), "b": Vector([0, 1])}, "lu"))

_add(Exercise(
    "SW3.1b", "SW3", "LR-Zerlegung, 3×3",
    "Das System mittels LR-Zerlegung lösen.",
    {"A": _m([[2, 6, 2], [-3, -8, 0], [4, 9, 2]]), "b": Vector([2, 2, 3])},
    "lu"))

_add(Exercise(
    "SW3.1c", "SW3", "LR-Zerlegung, 4×4",
    "Das System mittels LR-Zerlegung lösen.",
    {"A": _m([[2, -1, 3, 4], [1, 0, -2, 7], [3, -3, 1, 5], [2, 1, 4, 4]]),
     "b": Vector([9, 11, 8, 10])}, "lu"))

_add(Exercise(
    "SW3.3", "SW3", "Eigener LR-Algorithmus",
    "Einen Algorithmus zur LR-Zerlegung programmieren, Schleifen ausschreiben.",
    {}, "program",
    "Diese Aufgabe sollst du selbst programmieren. In lialkit.uebung "
    "liegt ein Gerüst mit Tests, an denen du deine Fassung prüfen kannst."))

# -- Semesterwoche 4: Inverse und Determinanten ----------------------------

for _key, _rows in [("a", [[4, 3], [8, 6]]), ("b", [[4, 3], [8, 7]]),
                    ("c", [[6, 6], [6, 6]]),
                    ("d", [[1, 0, 0], [1, 1, 0], [1, 1, 1]])]:
    _add(Exercise(
        f"SW4.1{_key}", "SW4", f"Regulär oder singulär? ({_key})",
        "Die Inverse berechnen, falls sie existiert — sonst begründen, "
        "warum nicht.",
        {"A": _m(_rows)}, "inverse"))

for _key, _rows in [("a", [[0, 3], [4, 0]]), ("b", [[2, 0], [4, 2]]),
                    ("c", [[3, 4], [5, 7]])]:
    _add(Exercise(
        f"SW4.2{_key}", "SW4", f"Inverse direkt und mit Gauss-Jordan ({_key})",
        "Die Inverse einmal direkt mit den Einheitsvektoren als rechten "
        "Seiten und einmal mit Gauss-Jordan berechnen.",
        {"A": _m(_rows)}, "inverse"))

_add(Exercise(
    "SW4.3", "SW4", "Nicht invertierbar",
    "Zeigen, dass die Matrix nicht invertierbar ist.",
    {"A": _m([[1, 2], [3, 6]])}, "inverse",
    "Die zweite Zeile ist das Dreifache der ersten."))

_add(Exercise(
    "SW4.4", "SW4", "Determinante eines Vielfachen",
    "Wie hängt det(λ·A) von det(A) ab? Entspricht das der Anschauung?",
    {"A": _m([[1, 2, 3], [4, 5, 7], [7, 8, 10]]), "lambda": 3},
    "det_scale",
    "Jede der n Zeilen wird mit λ multipliziert — darum λ^n."))

_add(Exercise(
    "SW4.5", "SW4", "Gilt det(−A) = −det(A)?",
    "Die Aussage prüfen und begründen.",
    {"A2": _m([[1, 2], [3, 5]]), "A3": _m([[1, 2, 3], [4, 5, 7], [7, 8, 10]])},
    "det_negate",
    "Ein Sonderfall von Aufgabe 4 mit λ = −1: es gilt (−1)^n."))

_add(Exercise(
    "SW4.6", "SW4", "Determinante der Inversen",
    "Wie berechnet man det(A⁻¹), wenn det(A) bekannt ist?",
    {"A": _m([[4, 3], [8, 7]])}, "det_inverse",
    "Aus A·A⁻¹ = E folgt det(A)·det(A⁻¹) = 1."))


# -- Semesterwoche 5: Lineare Abbildungen ----------------------------------
# Die Bilder des Einheitsquadrats (Ecken (0,0), (1,0), (1,1), (0,1), (0,0))
# gibt das Blatt nur als Zeichnung; hier stehen sie so, wie sie aus den
# Matrizen der Musterlösung folgen. Das Vektorprodukt (Lernziel SW 5) liegt
# in lialkit.vectors: cross(u, v).

_SW5_1 = {
    "a": ([[0, 2, 2, 0, 0], [0, 0, 2, 2, 0]], "Gestreckt um den Faktor 2."),
    "b": ([[0, 1, 1, 0, 0], [0, 0, 2, 2, 0]], "Nur in y-Richtung gestreckt."),
    "c": ([[0, 1, 2, 1, 0], [0, 0, 2, 2, 0]], "Ein Parallelogramm mit Ecke im Ursprung."),
    "d": ([[1, 2, 1, 0, 1], [0, 0, 2, 2, 0]],
          "Der Nullpunkt liegt nicht mehr im Ursprung — geht es mit "
          "homogenen Koordinaten?"),
    "e": ([[1, 2, 1, 0, 1], [0, 2, 3, 1, 0]],
          "Der Nullpunkt liegt nicht mehr im Ursprung — geht es mit "
          "homogenen Koordinaten?"),
}
for _key, (_rows, _note) in _SW5_1.items():
    _add(Exercise(
        f"SW5.1{_key}", "SW5", f"Einfache lineare Abbildung ({_key})",
        "Gibt es eine lineare Abbildung, die das Einheitsquadrat in die "
        "Figur Q abbildet? Matrix angeben oder begründen, warum nicht.",
        {"P": _m(EINHEITSQUADRAT.rows), "Q": _m(_rows)}, "abbildung",
        _note))

for _key, _rule in (("a", "Rot(φ)·(F + T)"), ("b", "F + Rot(φ)·T")):
    _add(Exercise(
        f"SW5.2{_key}", "SW5", f"Zusammengesetzte Abbildungen, Plot {_key})",
        f"Rotationsmatrix Rot(φ) schreiben und damit F für φ = 0°, 30°, …, "
        f"330° als {_rule} zeichnen.",
        {"F": BUCHSTABE_F_AUFGABE, "T": Vector([15, 0]),
         "phi": list(PHI_REIHE)}, f"rotationsreihe_{_key}",
        "Zeichnen: plot_rotationsreihe(variante)."))

# -- Semesterwoche 6: dasselbe Blatt wie SW5 --------------------------------
# lial-sw-06-uebungen.pdf und -loesungen.pdf sind inhaltlich gleich zu SW5
# (nur das Datum ist ein anderes). Die Aufgaben stehen darum als SW6.* noch
# einmal da, mit denselben Daten und Verfahren.

for _k in [k for k in EXERCISES if k.startswith("SW5.")]:
    _e = EXERCISES[_k]
    _add(Exercise(_k.replace("SW5", "SW6", 1), "SW6", _e.title, _e.task,
                  dict(_e.data), _e.method,
                  (_e.note + " " if _e.note else "") + f"Dieselbe Aufgabe wie {_k}."))

# -- Semesterwoche 7 und 8: Fragen aus den Folien ------------------------------
# Die Folien stellen eigene Fragen (Folie 23 der SW7, Folien 14, 18, 19 der
# SW8). Die Übungsblätter mit Musterlösung stehen weiter unten (SW7.1a …,
# SW8.1a …, SW9.1a …); diese Folienfragen deckt die Musterlösung nicht ab,
# die Zahlen der Folien und der Nachmittags-Notizen dienen als Kontrolle.

_FOLIE = ("Frage aus den Folien (nicht auf dem Übungsblatt); die Musterlösung deckt sie "
          "nicht ab, loese() rechnet sie.")

_add(Exercise(
    "SW7.F23", "SW7", "Drehung um ein beliebiges Zentrum",
    "Den Buchstaben F (Eckpunkte in homogenen Koordinaten) um das Zentrum "
    "(2, 3) drehen: Zentrum in den Ursprung schieben, drehen, zurückschieben.",
    {"F": BUCHSTABE_F_FOLIEN, "zentrum": (2, 3), "phi": 90},
    "drehzentrum",
    "Der Drehwinkel steht nicht auf der Folie; hier φ = 90° gewählt, "
    "drehung_um_zentrum(phi, zentrum) nimmt jeden Winkel. " + _FOLIE))

_add(Exercise(
    "SW8.F14", "SW8", "Projektion auf die Einheitsvektoren",
    "Die Projektion von b = (1, 2, 3) auf die Einheitsvektoren e₁, e₂, e₃ "
    "mit der Formel p = aaᵀb / aᵀa berechnen.",
    {"b": Vector([1, 2, 3]),
     "a": [Vector([1, 0, 0]), Vector([0, 1, 0]), Vector([0, 0, 1])]},
    "projektion_einheitsvektoren",
    "Kontrolle (Notizen SW9): (1, 0, 0), (0, 2, 0), (0, 0, 3); mit b = (3, 4, 4) ist es "
    "Aufgabe SW8.2b. " + _FOLIE))

_add(Exercise(
    "SW8.F18", "SW8", "Beste Lösung x̂ zu den Punkten (0,6), (1,0), (2,0)",
    "Wie lautet die Lösung x̂ = (AᵀA)⁻¹Aᵀb des Regressionsproblems?",
    {"t": [0, 1, 2], "b": [6, 0, 0]}, "regression",
    "Kontrolle (Notizen SW8/SW9): C = 5, D = −3, b = 5 − 3t. " + _FOLIE))

_add(Exercise(
    "SW8.F19", "SW8", "Projektionsmatrix zur Datenmatrix",
    "Wie lautet die Projektionsmatrix P = A(AᵀA)⁻¹Aᵀ für A = (1 0; 1 1; 1 2)?",
    {"A": _m([[1, 0], [1, 1], [1, 2]])}, "projektionsmatrix",
    "Kontrolle (Notizen SW9): P = ⅙(5 2 −1; 2 2 2; −1 2 5); dieselbe Matrix steht in "
    "der Musterlösung zu SW8 Aufgabe 4e. " + _FOLIE))

# SW9: nur Folien, keine Aufgabenstellung und keine Musterlösung. Das einzige
# durchgerechnete Beispiel (Gewichtheber, Folien 5 bis 21) wird als Aufgabe
# aufgenommen; die Zahlen auf den Folien dienen als Kontrolle.
_add(Exercise(
    "SW9.F5", "SW9", "Gewichtheber: multiple lineare Regression (Folien 5 bis 21)",
    "Aus Training (h/Woche) und Proteinzufuhr (g/kg/Tag) das maximale Gewicht "
    "vorhersagen: b̂, P, Q, SQT, SQR und das Bestimmtheitsmass R² berechnen.",
    {"X": Matrix([["2", "1.1"], ["2", "1.9"], ["4", "2"], ["5", "1.5"], ["7", "2.1"]]),
     "y": Vector([93, 106, 146, 140, 158])},
    "mehrfachregression",
    "Die Folien stellen keine Frage; die Teilaufgaben sind aus dem Beispiel abgeleitet. "
    "Kontrolle (Folien 14, 15, 21): SQT = 3075.2, R² ≈ 0.9061. Das Übungsblatt nimmt "
    "dieselbe Datenmatrix X in SW9.1a und SW9.2. " + _FOLIE))


# -- Übungsblätter SW7, SW8, SW9 (mit Musterlösung) --------------------------
# Aus lial-sw-07/08/09-uebungen.pdf; die erwarteten Ergebnisse im Hinweis
# stammen aus den zugehörigen -loesungen.pdf. Wo die Musterlösung nur auf ein
# Notebook verweist oder sich widerspricht, steht das im Hinweis.

import math as _math
from fractions import Fraction as _Fr

from ..rechnen.abbildung import spiegelung_y as _spiegelung_y
from ..rechnen.homogen_3d import BUCHSTABE_F_SW7


def _wurzel2(faktor, rows) -> Matrix:
    """Matrix faktor·rows, in rows steht 'w' für √2 und '-w' für −√2 (auf 12 Stellen genau)."""
    w = _math.sqrt(2)
    zahl = {"w": w, "-w": -w}
    return Matrix([[_Fr(float(faktor) * zahl.get(v, v)).limit_denominator(10 ** 12)
                    for v in r] for r in rows])


_L7 = "Musterlösung (lial-sw-07-loesungen.pdf): "
_A7_3 = [[1, "w", -1], ["-w", 0, "-w"], [-1, "w", 1]]

_add(Exercise(
    "SW7.1a", "SW7", "Translation linear?",
    "Ist die Translation f(x) = x + (0, 2)ᵀ linear? Begründen.",
    {"t": Vector([0, 2])}, "translation_linear",
    _L7 + "Nein: f(0) = (0, 2)ᵀ. Wäre f linear, müsste f(0) = 0 sein."))

_add(Exercise(
    "SW7.1b", "SW7", "Translation als Matrix?",
    "Könnte die Translation g(x) = x + (−8, −8)ᵀ durch eine Matrix beschrieben werden?",
    {"t": Vector([-8, -8])}, "translation_linear",
    _L7 + "Nein: g bildet den Nullvektor nicht auf sich selbst ab, ist also nicht "
    "linear und keine Matrix (in homogenen Koordinaten aber schon)."))

_add(Exercise(
    "SW7.2a", "SW7", "Orthogonale Abbildung?",
    "Ist h(x) = Ax mit A = 1/√2·(1 1; 1 1) eine orthogonale Abbildung?",
    {"A": _wurzel2(1 / _math.sqrt(2), [[1, 1], [1, 1]])}, "orthogonal",
    _L7 + "Nein: die Spalten haben zwar die Länge 1, stehen aber nicht senkrecht aufeinander."))

_add(Exercise(
    "SW7.2b", "SW7", "Länge nicht erhalten",
    "Zeigen, dass h aus 2a die Länge im Allgemeinen nicht erhält: ∃v: |v| ≠ |h(v)|.",
    {"A": _wurzel2(1 / _math.sqrt(2), [[1, 1], [1, 1]]), "v": Vector([1, 1])},
    "laengentreu",
    _L7 + "v = (1, 1)ᵀ; beide Längen verschieden, also nicht orthogonal. ACHTUNG: die "
    "Musterlösung nennt als Bild (1/√2, 1/√2)ᵀ, nachgerechnet ist h(v) = (√2, √2)ᵀ "
    "(Länge 2 statt √2). Die Aussage stimmt trotzdem."))

for _k, (_f, _rows, _ja) in {"a": ("1/2", _A7_3, True),
                             "b": ("1/4", [[1, "w", 1], ["-w", 0, "-w"], [-1, "w", 1]], False),
                             "c": ("1/2", [[1, "w", 1], ["-w", 0, "-w"], [-1, "w", 1]], False)}.items():
    _name = {"a": "A", "b": "B", "c": "C"}[_k]
    _add(Exercise(
        f"SW7.3{_k}", "SW7", f"Orthogonale Matrix? ({_name})",
        f"Ist {_name} = {_f}·(1 √2 ±1; −√2 0 −√2; −1 √2 1) orthogonal?",
        {_name: _wurzel2(_Fr(_f), _rows)}, "orthogonal",
        _L7 + f"{_name} ist {'' if _ja else 'nicht '}orthogonal."))

_add(Exercise(
    "SW7.4a", "SW7", "Zeilen normiert",
    "Zeigen, dass die Zeilen der Matrix A aus Aufgabe 3 normiert sind.",
    {"A": _wurzel2(_Fr(1, 2), _A7_3)}, "orthogonal_zeilen", _L7 + "Nachrechnen."))

_add(Exercise(
    "SW7.4b", "SW7", "Zeilen paarweise orthogonal",
    "Zeigen, dass jede Zeile von A aus Aufgabe 3 zu jeder anderen Zeile orthogonal ist.",
    {"A": _wurzel2(_Fr(1, 2), _A7_3)}, "orthogonal_zeilen", _L7 + "Nachrechnen."))

_add(Exercise(
    "SW7.4c", "SW7", "Inverse einer orthogonalen Matrix",
    "Hat B = 1/√2·(1 −1; 1 1) eine Inverse? Falls ja, bestimmen.",
    {"B": _wurzel2(1 / _math.sqrt(2), [[1, -1], [1, 1]])}, "orthogonal",
    _L7 + "Ja: B⁻¹ = 1/√2·(1 1; −1 1) = Bᵀ."))

_add(Exercise(
    "SW7.4d", "SW7", "Determinante −1 heisst orthogonal?",
    "Ist jede Matrix, deren Determinante den Wert −1 hat, orthogonal?",
    {"M": _m([[1, 1], [0, 1]])}, "orthogonal",
    _L7 + "Nein, Gegenbeispiel M = (1 1; 0 1): Determinante 1, die Spalten sind nicht "
    "orthogonal. (Die Musterlösung nimmt ein Gegenbeispiel mit det = 1, gefragt ist −1.)"))

_add(Exercise(
    "SW7.5a", "SW7", "Drehung um 45° homogen",
    "Eine homogene Matrix angeben, die eine Drehung um 45° beschreibt.",
    {"phi": 45}, "homogen_drehung",
    "Die Musterlösung wiederholt hier nur die Frage; keine Musterlösung vorhanden, "
    "loese() rechnet sie."))

for _k, _t in (("b", "Die Abbildung f (Spiegelung des Smileys an der Achse x = 1) als "
                     "Komposition von Translationen und linearen Abbildungen darstellen."),
               ("c", "Die Abbildung f aus 5b als Matrix in homogenen Koordinaten angeben.")):
    _add(Exercise(
        f"SW7.5{_k}", "SW7", f"Spiegelung an x = 1 ({_k})", _t,
        {"A": _spiegelung_y(), "c": (1, 0)}, "spiegelung_zentrum",
        _L7 + "1. Spiegelachse in die y-Achse schieben, 2. an der y-Achse spiegeln "
        "A = (−1 0; 0 1), 3. zurückschieben; f = (1 0 1; 0 1 0; 0 0 1)(−1 0 0; 0 1 0; 0 0 1)"
        "(1 0 −1; 0 1 0; 0 0 1) = (−1 0 2; 0 1 0; 0 0 1). Die Vorzeichen der Translationen "
        "im Text von 5b (x − (−1, 0) und x − (1, 0)) passen nicht zu dieser Matrix; die "
        "Matrix stimmt. Das Smiley steht nur als Foto auf dem Blatt, darum keine Punkte."))

for _k, _v, _w in (("6", "a", "Rot(φ)·(F + T): das F dreht sich mit"),
                   ("7", "b", "F + Rot(φ)·T: das F behält seine Ausrichtung")):
    _add(Exercise(
        f"SW7.{_k}", "SW7", f"Homogene Koordinaten ({int(_k) - 4}): Drehreihe",
        f"Die Zeichnung des Blatts erzeugen: F für φ = 0°, 30°, …, 330°, {_w}.",
        {"F": BUCHSTABE_F_SW7, "T": Vector([15, 0]), "phi": list(PHI_REIHE)},
        f"rotationsreihe_{_v}",
        _L7 + "»Siehe Notebook« (liegt nicht vor). F und T sind aus der Zeichnung "
        f"abgelesen. Zeichnen: plot_rotationsreihe('{_v}', BUCHSTABE_F_SW7)."))

_add(Exercise(
    "SW7.8", "SW7", "Homogene Koordinaten (4): F auf dem Würfel",
    "Die räumliche Zeichnung des Blatts erzeugen: das F auf den sechs Seiten eines Würfels.",
    {"F": BUCHSTABE_F_AUFGABE, "kante": 6}, "f_wuerfel",
    _L7 + "»Siehe Notebook« (liegt nicht vor); die Lage ist aus der Zeichnung nachgebaut. "
    "Zeichnen: plot_f_wuerfel()."))

_add(Exercise(
    "SW7.9", "SW7", "Drehung um beliebige Achsen (optional)",
    "Funktion für die homogene 4×4-Matrix einer Drehung um eine Ursprungsgerade, dann "
    "um eine beliebige Gerade im Raum; testen.",
    {"r": Vector([1, 1, 1]), "phi": 120, "punkt": Vector([0, 0, 0])}, "drehachse",
    _L7 + "»Siehe Notebook« (liegt nicht vor). Test: um (1, 1, 1) mit 120° werden die "
    "Achsen zyklisch vertauscht; um e₁, e₂, e₃ kommt drehung_3d heraus."))

_L8 = "Musterlösung (lial-sw-08-loesungen.pdf): "
for _k, _t, _l in (("a", "Zeigen, dass das Skalarprodukt von a und b nichts anderes als aᵀb ist.",
                    "aᵀb = 1·2 + 2·1 + 3·3 = 13."),
                   ("b", "Zeigen, dass abᵀ eine Matrix ist, und sie berechnen.",
                    "abᵀ = (2 1 3; 4 2 6; 6 3 9).")):
    _add(Exercise(
        f"SW8.1{_k}", "SW8", f"Skalarprodukt und dyadisches Produkt ({_k})", _t,
        {"a": Vector([1, 2, 3]), "b": Vector([2, 1, 3])}, "dyadisch", _L8 + _l))

_add(Exercise(
    "SW8.2a", "SW8", "Projektion auf einen Vektor",
    "b = (3, 4, 4) auf die Gerade durch a = (2, 2, 1) projizieren, b − p ⟂ a prüfen, "
    "P angeben und zwei Vektoren finden, deren Projektion der Nullvektor ist.",
    {"A": Vector([2, 2, 1]), "b": Vector([3, 4, 4])}, "projektion",
    _L8 + "aᵀa = 9, P = ⅑(4 4 2; 4 4 2; 2 2 1), p = Pb = (4, 4, 2), b − p = (−1, 0, 2) "
    "mit aᵀ(b − p) = 0. Die zwei Vektoren mit Projektion 0 gibt die Musterlösung nicht "
    "an; loese() nimmt die Lösungen von aᵀb = 0."))

_add(Exercise(
    "SW8.2b", "SW8", "Projektion auf die Einheitsvektoren",
    "b = (3, 4, 4) auf eₓ, e_y, e_z projizieren; Projektionsmatrizen angeben und ihre Form begründen.",
    {"b": Vector([3, 4, 4]),
     "a": [Vector([1, 0, 0]), Vector([0, 1, 0]), Vector([0, 0, 1])]},
    "projektion_einheitsvektoren",
    _L8 + "Pₓ = diag(1, 0, 0), P_y = diag(0, 1, 0), P_z = diag(0, 0, 1): sie fischen die "
    "richtige Komponente heraus und eliminieren die restlichen."))

_add(Exercise(
    "SW8.3a", "SW8", "Projektion auf eine Ebene",
    "b = (3, 4, 4) auf die Ebene durch a₁ = (2, 2, 1) und a₂ = (1, 0, 0) projizieren, "
    "b − p ⟂ a₁, a₂ prüfen, P angeben, einen Vektor mit Projektion 0 finden.",
    {"A": _m([[2, 1], [2, 0], [1, 0]]), "b": Vector([3, 4, 4])}, "projektion",
    _L8 + "(AᵀA)⁻¹ = ⅕(1 −2; −2 9), P = ⅕(5 0 0; 0 4 2; 0 2 1), p = (3, 4.8, 2.4), "
    "b − p = (0, −0.8, 1.6). Den Vektor mit Projektion 0 gibt die Musterlösung nicht an; "
    "loese() nimmt die Lösung von Aᵀb = 0. Zeichnen: plot_projektion_raum(A, b)."))

_add(Exercise(
    "SW8.3b", "SW8", "Projektion auf einen Vektor als Sonderfall",
    "Zeigen, dass die Projektionsmatrix auf einen eindimensionalen Teilraum aus der "
    "auf einen mehrdimensionalen folgt.",
    {"A": Vector([2, 2, 1])}, "projektionsmatrix",
    _L8 + "Mit A = (a): P = A(AᵀA)⁻¹Aᵀ = aaᵀ/aᵀa."))

_add(Exercise(
    "SW8.4", "SW8", "Einfache lineare Regression (1)",
    "Regressionsgerade durch (0, 1), (1, 2), (2, 2): a) A und b, b) AᵀA, c) x̂ = (AᵀA)⁻¹Aᵀb, "
    "d) zeichnen, e) Projektionsmatrix P.",
    {"t": [0, 1, 2], "b": [1, 2, 2]}, "regression",
    _L8 + "AᵀA = (3 3; 3 5), (AᵀA)⁻¹ = ⅙(5 −3; −3 3), x̂ = ⅙(7, 3), "
    "P = ⅙(5 2 −1; 2 2 2; −1 2 5). Zeichnen: plot_regression(t, b)."))

_add(Exercise(
    "SW8.5", "SW8", "Einfache lineare Regression (2)",
    "Dazu der Punkt (3, 3): dieselben Rechnungen, jetzt im R⁴.",
    {"t": [0, 1, 2, 3], "b": [1, 2, 2, 3]}, "regression",
    _L8 + "AᵀA = (4 6; 6 14), (AᵀA)⁻¹ = 1/10·(7 −3; −3 2), x̂ = 1/10·(11, 6), "
    "b = 11/10 + 6/10·t, P = 1/10·(7 4 1 −2; 4 3 2 1; 1 2 3 4; −2 1 4 7)."))

_add(Exercise(
    "SW8.6", "SW8", "Singuläre Datenmatrix",
    "Zeigen: hat A zwei linear abhängige Spalten, ist AᵀA nicht invertierbar (3×2-Beispiel).",
    {"A": _m([[1, 2], [1, 2], [1, 2]])}, "normalmatrix",
    _L8 + "AᵀA = (3 6; 6 12): die zweite Zeile ist das Doppelte der ersten, also nicht invertierbar."))

_L9 = "Musterlösung (lial-sw-09-loesungen.pdf): "
_GX = Matrix([["2", "1.1"], ["2", "1.9"], ["4", "2"], ["5", "1.5"], ["7", "2.1"]])
_GY = Vector([93, 106, 146, 140, 158])

_add(Exercise(
    "SW9.1a", "SW9", "Fehler orthogonal zum Spaltenraum",
    "Für die Gewichtheber-Datenmatrix X zeigen: xᵢᵀe = 0 für alle Spalten ist 0 = Xᵀe = Xᵀ(y − Xb̂).",
    {"X": _GX, "y": _GY}, "pqm",
    _L9 + "0 = e₁+…+e₅, 0 = 2e₁+2e₂+4e₃+5e₄+7e₅, 0 = 1.1e₁+1.9e₂+2e₃+1.5e₄+2.1e₅, "
    "kompakt 0 = Xᵀe."))

_add(Exercise(
    "SW9.1b", "SW9", "Form der Datenmatrix",
    "Welche Form hat X bei 4 Einflussgrössen und 100 Beobachtungen?",
    {"n": 4, "m": 100}, "datenmatrix_form",
    _L9 + "100 × 5-Matrix, denn zu den vier Spalten kommt die Spalte mit lauter Einsen."))

_add(Exercise(
    "SW9.1c", "SW9", "Die Einserspalte",
    "Weshalb enthält die Datenmatrix als erste Spalte lauter Einsen?",
    {"loesung": "Bei n Einflussgrössen ist die Zielgrösse y = b₀·1 + b₁x₁ + … + bₙxₙ: "
                "die Einserspalte trägt den Achsenabschnitt b₀."},
    "antwort", _L9 + "y = b₀1 + b₁x₁ + b₂x₂ + ⋯ + bₙxₙ."))

for _k, _t, _l in (("a", "Zeigen, dass die Prädiktionsmatrix P = X(XᵀX)⁻¹Xᵀ symmetrisch und idempotent ist.",
                    "Pᵀ = P mit (AB)ᵀ = BᵀAᵀ und (Aᵀ)⁻¹ = (A⁻¹)ᵀ; P² = P, weil (XᵀX)⁻¹XᵀX = I."),
                   ("b", "Zeigen, dass die Residualmatrix Q = I − P symmetrisch und idempotent ist.",
                    "Qᵀ = Iᵀ − Pᵀ = I − P; Q² = I − 2P + P² = I − P."),
                   ("c", "Die zentrierende Matrix M = I − (1/m)11ᵀ für m = 5 aufschreiben; Mᵀ = M, "
                         "M² = M, My = y − ȳ und SQT = yᵀMy zeigen.",
                    "M = I − ⅕·11ᵀ; Mᵀ = M, M² = M, My = y − ȳ, SQT = (My)ᵀ(My) = yᵀM²y = yᵀMy.")):
    _add(Exercise(
        f"SW9.2{_k}", "SW9", f"Prädiktions-, Residual- und zentrierende Matrix ({_k})", _t,
        {"X": _GX, "y": _GY}, "pqm",
        _L9 + _l + " Die Musterlösung beweist allgemein; loese() rechnet es am Gewichtheber-Beispiel nach."))

_add(Exercise(
    "SW9.3", "SW9", "Multiple lineare Regression",
    "Datenpunkte ((1,1),1), ((2,1),2), ((2,2),3), ((1,2),3): a) X und y, b) XᵀX, c) b̂, "
    "d) P, Q, M, e) ŷ = Py und e (auch mit Q), f) R².",
    {"X": _m([[1, 1], [2, 1], [2, 2], [1, 2]]), "y": Vector([1, 2, 3, 3])},
    "mehrfachregression",
    _L9 + "XᵀX = (4 6 6; 6 10 9; 6 9 10), b̂ = ¼(−3, 2, 6), P = ¼(3 1 −1 1; 1 3 1 −1; −1 1 3 1; "
    "1 −1 1 3), ŷ = (1.25, 1.75, 3.25, 2.75), e = (−0.25, 0.25, −0.25, 0.25), SQR = 0.25, "
    "SQT = 2.75, R² = 1 − 0.25/2.75 = 0.91. Zeichnen: plot_regressionsebene(X, y)."))


# ==========================================================================
# Zugriff
# ==========================================================================

def liste(week: str | None = None) -> list[str]:
    """Alle Aufgabenschlüssel, auf Wunsch nur einer Woche."""
    keys = sorted(EXERCISES)
    if week:
        keys = [k for k in keys if EXERCISES[k].week == week.upper()]
    return keys


def aufgabe(key: str) -> Exercise:
    """Eine Aufgabe mit ihren Daten."""
    if key not in EXERCISES:
        near = [k for k in EXERCISES if k.lower().startswith(key.lower()[:5])]
        hint = f" Gemeint war vielleicht: {', '.join(near[:5])}" if near else ""
        raise KeyError(f"Aufgabe '{key}' gibt es nicht.{hint}")
    return EXERCISES[key]


def loese(key: str, weg: bool = True, decimal: bool = False):
    """
    Rechnet eine Aufgabe durch.

    Gedacht zum Kontrollieren, nachdem du selbst gerechnet hast — der
    Rechenweg ist dieselbe Abfolge, die auf dem Papier stünde.
    """
    from ..rechnen.factor import lu, solve_lu
    from ..rechnen.inverse import inverse
    from ..rechnen.determinant import det
    from ..rechnen.solving import gauss_jordan
    from ..rechnen.vectors import Line, Plane, angle, cross, dot

    ex = aufgabe(key)
    data = ex.data

    if ex.method == "gauss":
        return gauss_jordan(data["A|b"], weg=weg, decimal=decimal)

    if ex.method == "lu":
        decomposition = lu(data["A"], decimal=decimal)
        if "b" in data:
            return solve_lu(decomposition, data["b"], decimal=decimal)
        return decomposition

    if ex.method == "inverse":
        return inverse(data["A"], decimal=decimal)

    if ex.method == "lines":
        g = Line(*data["g"])
        h = Line(*data["h"])
        return g.intersect(h, decimal=decimal)

    if ex.method == "line_plane":
        g = Line(*data["g"])
        point, u, v = data["E"]
        return Plane(point, u=u, v=v).intersect_line(g, decimal=decimal)

    if ex.method == "vectors":
        from ..rechnen.render import Result, Step
        u, v = data["u"], data["v"]
        out = Result(decimal)
        out.title = ex.title
        out.summary = ex.task
        out.steps = [
            Step("Längen",
                 detail=(f"|u| = {u.norm()}, \\quad |v| = {v.norm()}"),
                 items=[("u", u), ("v", v)]),
            Step("Skalarprodukt", detail=f"u \\cdot v = {u.dot(v)}"),
            Step("Winkel", detail=f"\\varphi = {u.angle(v):.4f}^\\circ"),
            Step("Vektorprodukt", items=[("u \\times v", u.cross(v))]),
        ]
        out.highlights = [(r"u \cdot v", u.dot(v)),
                          (r"u \times v", u.cross(v))]
        return out

    if ex.method in ("det_scale", "det_negate", "det_inverse"):
        return _det_property(ex, decimal)

    if ex.method == "abbildung":
        from ..rechnen.abbildung import finde_abbildung
        return finde_abbildung(data["Q"], decimal=decimal)

    if ex.method.startswith("rotationsreihe_"):
        from ..rechnen.abbildung import rotationsreihe
        return rotationsreihe(ex.method[-1], data["F"], data["T"],
                              data["phi"], decimal=True)

    if ex.method == "drehzentrum":
        from ..rechnen.homogen_3d import drehung_um_zentrum
        return drehung_um_zentrum(data["phi"], data["zentrum"], data["F"], decimal=decimal)

    if ex.method == "projektion_einheitsvektoren":
        from ..rechnen.regression import kleinste_quadrate
        from ..rechnen.render import Result, Step
        out = Result(decimal)
        out.title, out.summary = ex.title, ex.task
        for k, a in enumerate(data["a"], 1):
            r = kleinste_quadrate(a, data["b"], decimal)
            out.steps.append(Step(f"Auf e_{k} projizieren",
                                  detail=f"p = \\frac{{a a^T}}{{a^T a}}\\,b",
                                  items=[(f"P_{k}", r.P), ("p", r.p)]))
            out.highlights.append((f"p_{k}", r.p))
        return out

    if ex.method == "regression":
        from ..rechnen.regression import regression
        return regression(data["t"], data["b"], decimal=decimal)

    if ex.method == "mehrfachregression":
        from ..rechnen.multiple_regression import mehrfachregression
        return mehrfachregression(data["X"], data["y"], decimal=decimal)

    if ex.method == "projektionsmatrix":
        from ..rechnen.regression import projektionsmatrix
        return projektionsmatrix(data["A"], decimal=decimal)

    if ex.method in _SW79:
        return _SW79[ex.method](ex, decimal)

    if ex.method == "program":
        raise ValueError(
            "Diese Aufgabe sollst du selbst programmieren. Das Gerüst mit "
            "Tests steht in lialkit.uebung — ruf dort pruefe_lr(deine_funktion) "
            "auf.")

    raise ValueError(f"Für '{ex.method}' gibt es noch keinen Rechenweg")


def _det_property(ex: Exercise, decimal: bool):
    """Die drei Determinanten-Eigenschaften aus SW4 am Beispiel."""
    from ..rechnen.determinant import det
    from ..rechnen.inverse import inverse
    from ..rechnen.render import Result, Step

    out = Result(decimal)
    out.title = ex.title
    out.summary = ex.task

    if ex.method == "det_scale":
        A, lam = ex.data["A"], ex.data["lambda"]
        base = det(A).value
        scaled = det(A.scaled(lam)).value
        size = A.n
        out.steps = [
            Step("Determinante von A", detail=f"\\det(A) = {base}", items=[("A", A)]),
            Step(f"Jede Zeile mit {lam} multiplizieren",
                 items=[(f"{lam}A", A.scaled(lam))],
                 note=f"Das sind {size} Zeilen, also {size} Faktoren {lam}."),
            Step("Ergebnis",
                 detail=(f"\\det({lam}A) = {lam}^{{{size}}} \\cdot \\det(A) = "
                         f"{lam ** size} \\cdot {base} = {scaled}")),
            Step("Anschauung",
                 note=f"Die Determinante misst ein Volumen. Streckt man alle "
                      f"{size} Richtungen um {lam}, wächst das Volumen um "
                      f"{lam}^{size} = {lam ** size}."),
        ]
        out.highlights = [(f"\\det({lam}A)", scaled)]
        return out

    if ex.method == "det_negate":
        A2, A3 = ex.data["A2"], ex.data["A3"]
        d2, d2n = det(A2).value, det(A2.scaled(-1)).value
        d3, d3n = det(A3).value, det(A3.scaled(-1)).value
        out.steps = [
            Step("2×2 geprüft",
                 detail=(f"\\det(A) = {d2}, \\quad \\det(-A) = {d2n}, \\quad "
                         f"-\\det(A) = {-d2}"),
                 items=[("A", A2)],
                 note=("Hier gilt det(−A) = +det(A) — die Behauptung stimmt "
                       "also nicht.")),
            Step("3×3 geprüft",
                 detail=(f"\\det(A) = {d3}, \\quad \\det(-A) = {d3n}, \\quad "
                         f"-\\det(A) = {-d3}"),
                 items=[("A", A3)],
                 note="Hier stimmt sie."),
            Step("Allgemein",
                 detail=r"\det(-A) = (-1)^n \det(A)",
                 note="Die Aussage gilt genau dann, wenn n ungerade ist. "
                      "Bei geradem n ist det(−A) = +det(A)."),
        ]
        out.summary = ("Nein — es gilt det(−A) = (−1)ⁿ·det(A), die Behauptung "
                       "stimmt nur für ungerades n.")
        return out

    A = ex.data["A"]
    base = det(A).value
    inv = inverse(A)
    inv_det = det(inv.inverse).value
    out.steps = [
        Step("Determinante von A", detail=f"\\det(A) = {base}", items=[("A", A)]),
        Step("Produktregel anwenden",
             detail=r"A \cdot A^{-1} = E \;\Rightarrow\; "
                    r"\det(A) \cdot \det(A^{-1}) = 1"),
        Step("Umstellen",
             detail=(r"\det(A^{-1}) = \frac{1}{\det(A)} = "
                     r"\frac{1}{" + str(base) + "} = " + str(inv_det)),
             items=[("A^{-1}", inv.inverse)],
             note="Nachgerechnet stimmt es mit der direkten Determinante "
                  "der Inversen überein."),
    ]
    out.highlights = [(r"\det(A^{-1})", inv_det)]
    return out


# ==========================================================================
# Rechenwege zu den Blättern SW7 bis SW9
# ==========================================================================

def _ergebnis(ex: Exercise, decimal: bool):
    from ..rechnen.render import Result
    out = Result(decimal)
    out.title, out.summary = ex.title, ex.task
    return out


def _translation_linear(ex, decimal):
    from ..rechnen.abbildung import pruefe_linear
    t = ex.data["t"]
    out = pruefe_linear(lambda v: v + t, decimal=decimal)
    out.title = f"Ist x ↦ x + ({', '.join(str(v) for v in t)})ᵀ linear?"
    return out


def _orthogonal(ex, decimal, zeilen=False):
    from ..rechnen.skalarprodukt import pruefe_orthogonal
    name, A = next((k, v) for k, v in ex.data.items() if isinstance(v, Matrix))
    out = pruefe_orthogonal(A, decimal, zeilen=zeilen)
    if name != "A":        # Buchstabe wie auf dem Blatt (B, C, M)
        out.art = out.summary = out.art.replace("A ist", f"{name} ist", 1)
        out.steps[-1].note = out.art
    return out


def _laengentreu(ex, decimal):
    from ..rechnen.render import Step
    A, v = ex.data["A"], ex.data["v"]
    hv = (A @ v.as_matrix()).column(0)
    out = _ergebnis(ex, decimal)
    lv, lh = float(v.norm()), float(hv.norm())
    out.steps = [Step("Bild von v", detail=r"h(v) = A\,v", items=[("v", v), ("h(v)", hv)]),
                 Step("Längen vergleichen", detail=f"|v| = {lv:.4f}, \\quad |h(v)| = {lh:.4f}",
                      note="Verschieden: h erhält die Länge nicht, ist also nicht orthogonal."
                      if abs(lv - lh) > 1e-9 else "Gleich lang.")]
    out.highlights = [("h(v)", hv)]
    out.decimal = True
    return out


def _homogen_drehung(ex, decimal):
    from ..rechnen.abbildung import drehung, homogen
    from ..rechnen.render import Step
    H = homogen(drehung(ex.data["phi"]))
    out = _ergebnis(ex, True)
    out.steps = [Step("Drehmatrix in die linke obere Ecke, Verschiebung 0",
                      detail=r"\begin{pmatrix} R & 0 \\ 0 & 1 \end{pmatrix}", items=[("H", H)],
                      note="cos 45° = sin 45° = 1/√2 ≈ 0.7071.")]
    out.highlights = [("H", H)]
    return out


def _spiegelung_zentrum(ex, decimal):
    from ..rechnen.homogen_3d import abbildung_um_zentrum
    out = abbildung_um_zentrum(ex.data["A"], ex.data["c"], namen=("T(-c)", "A", "T(c)"),
                               decimal=decimal)
    out.title = "Spiegelung an der Achse x = 1 (Aufgabe 5)"
    return out


def _f_wuerfel(ex, decimal):
    from ..rechnen.homogen_3d import f_wuerfel
    return f_wuerfel(ex.data["F"], ex.data["kante"], decimal)


def _drehachse(ex, decimal):
    from ..rechnen.homogen_3d import drehung_3d, drehung_achse
    from ..rechnen.render import Step
    r, phi, p = ex.data["r"], ex.data["phi"], ex.data["punkt"]
    M = drehung_achse(r, phi, p)
    out = _ergebnis(ex, decimal)
    proben = all(drehung_achse(e, 90) == drehung_3d(n, 90)
                 for e, n in (((1, 0, 0), "x"), ((0, 1, 0), "y"), ((0, 0, 1), "z")))
    out.steps = [
        Step("Drehung um die Ursprungsgerade (Rodrigues)",
             detail=r"R = \cos\varphi\, I + (1-\cos\varphi)\,\frac{r r^T}{r^T r} + "
                    r"\frac{\sin\varphi}{|r|}\,[r]_\times",
             items=[("r", r), ("M", M)]),
        Step("Beliebige Gerade durch den Punkt p", detail=r"M = T(p)\,R\,T(-p)",
             items=[("p", p)], note="Wie Folie 23, nur mit 4×4-Matrizen."),
        Step("Test", note="Um e₁, e₂, e₃ mit 90° kommt drehung_3d heraus: "
             + ("stimmt." if proben else "ACHTUNG, weicht ab.")),
    ]
    out.highlights = [("M", M)]
    return out


def _dyadisch(ex, decimal):
    from ..rechnen.skalarprodukt import dyadisches_produkt
    return dyadisches_produkt(ex.data["a"], ex.data["b"], decimal)


def _projektion(ex, decimal):
    from ..rechnen.regression import kleinste_quadrate, senkrecht_zu_spaltenraum
    from ..rechnen.render import Step
    out = kleinste_quadrate(ex.data["A"], ex.data["b"], decimal)
    out.title = "Orthogonale Projektion von b"
    null = senkrecht_zu_spaltenraum(ex.data["A"])
    out.steps.append(Step(
        "Vektoren mit Projektion 0", detail=r"A^T b = 0 \;\Rightarrow\; P b = 0",
        items=[(f"n_{k}", v) for k, v in enumerate(null, 1)],
        note="Alle Vektoren senkrecht auf C(A) (Notizen SW9); nicht in der Musterlösung."))
    return out


def _normalmatrix(ex, decimal):
    from ..rechnen.regression import normalmatrix
    return normalmatrix(ex.data["A"], decimal)


def _pqm(ex, decimal):
    from ..rechnen.multiple_regression import pruefe_pqm
    return pruefe_pqm(ex.data["X"], ex.data["y"], decimal=decimal)


def _datenmatrix_form(ex, decimal):
    from ..rechnen.render import Step
    n, m = ex.data["n"], ex.data["m"]
    out = _ergebnis(ex, decimal)
    out.steps = [Step("Eine Zeile je Beobachtung, eine Spalte je Parameter",
                      detail=f"X \\in \\mathbb{{R}}^{{{m} \\times {n + 1}}}",
                      note=f"{n} Einflussgrössen plus die Einserspalte für b₀: {n + 1} Spalten.")]
    out.highlights = [("X", f"{m} \\times {n + 1}")]
    return out


def _antwort(ex, decimal):
    from ..rechnen.render import Step
    out = _ergebnis(ex, decimal)
    out.steps = [Step("Antwort", note=ex.data["loesung"])]
    return out


_SW79 = {
    "translation_linear": _translation_linear, "orthogonal": _orthogonal,
    "orthogonal_zeilen": lambda ex, d: _orthogonal(ex, d, zeilen=True),
    "laengentreu": _laengentreu, "homogen_drehung": _homogen_drehung,
    "spiegelung_zentrum": _spiegelung_zentrum, "f_wuerfel": _f_wuerfel,
    "drehachse": _drehachse, "dyadisch": _dyadisch, "projektion": _projektion,
    "normalmatrix": _normalmatrix, "pqm": _pqm, "datenmatrix_form": _datenmatrix_form,
    "antwort": _antwort,
}
