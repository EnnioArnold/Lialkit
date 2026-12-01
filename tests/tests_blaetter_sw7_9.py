#!/usr/bin/env python3
"""
Tests zu den Übungsblättern SW7, SW8, SW9: Werte aus lial-sw-07/08/09-loesungen.pdf,
den Folien und den Nachmittags-Notizen. Aufruf: python3 tests/tests_blaetter_sw7_9.py
"""
import os
import sys
from fractions import Fraction as F

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

import lialkit as lk
from lialkit.aufgaben.exercises import aufgabe, liste, loese
from lialkit.grafik import anim
from lialkit.grafik.anim_sw79 import job_drehzentrum, job_projektion_ebene, job_regressionsebene
from lialkit.rechnen.core import Matrix, Vector

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FEHLER:", msg)


def nah(M, rows, tol=1e-9):
    return all(abs(float(a) - b) < tol for r, s in zip(M.rows, rows) for a, b in zip(r, s))


print("SW7 Lösung 1–4")
check(not loese("SW7.1a").linear and not loese("SW7.1b").linear, "Translationen nicht linear")
check(not loese("SW7.2a") and "nicht senkrecht" in loese("SW7.2a").art, "2a: Spalten nicht senkrecht")
r = loese("SW7.2b")
check(abs(float(r.highlights[0][1].norm()) - 2) < 1e-9, "2b: |h((1,1))| = 2 ≠ √2")
check(bool(loese("SW7.3a")) and not loese("SW7.3b") and not loese("SW7.3c"), "3: nur A orthogonal")
check(bool(loese("SW7.4a")) and "Zeilen" in loese("SW7.4a").steps[0].title, "4a/b: Zeilen")
inv = loese("SW7.4c").highlights[-1][1]
w = 2 ** -0.5
check(nah(inv, [[w, w], [-w, w]]), "4c: B⁻¹ = 1/√2·(1 1; −1 1)")
r = loese("SW7.4d")
check(not r and r.det == 1 and r.summary.startswith("M"), "4d: M nicht orthogonal, det 1")

print("SW7 Lösung 5, Aufgaben 6–9")
check(nah(loese("SW7.5a").highlights[0][1], [[w, -w, 0], [w, w, 0], [0, 0, 1]]), "5a: Drehung 45° homogen")
check(loese("SW7.5c").matrix == Matrix([[-1, 0, 2], [0, 1, 0], [0, 0, 1]]), "5c: (−1 0 2; 0 1 0; 0 0 1)")
r6 = dict(loese("SW7.6").reihe)
check(r6[270].rows[0][0] == -2 and r6[270].rows[1][0] == -13, "6: F bei 270° unten (Zeichnung)")
r7 = dict(loese("SW7.7").reihe)
check(r7[90].rows[0][0] == -2 and r7[90].rows[1][0] == 13, "7: F nur verschoben")
wf = loese("SW7.8")
check(len(wf.seiten) == 6 and all(max(map(float, Q.rows[i])) <= 6 and min(map(float, Q.rows[i])) >= 0
                                  for _, _, Q in wf.seiten for i in range(3)), "8: alle F im Würfel")
check(lk.drehung_achse((1, 1, 1), 120) == Matrix([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]),
      "9: (1,1,1), 120° vertauscht die Achsen")
check(lk.drehung_achse((0, 0, 1), 90, (1, 0, 0)) @ Matrix([[1], [0], [0], [1]]) == Matrix([[1], [0], [0], [1]]),
      "9: Punkt auf der Achse bleibt fest")
check("Musterlösung" in aufgabe("SW7.1a").note and "keine Musterlösung" not in aufgabe("SW7.3a").note,
      "Hinweis mit Musterlösung")

print("Notizen SW7: a = (2, 3), b = (5, 1)")
sp = lk.skalarprodukt([2, 3], [5, 1])
check(sp.wert == 13 and abs(sp.winkel - 45) < 1e-9, "a·b = 13, φ = 45°")

print("SW8 Lösung 1–6")
d = lk.dyadisches_produkt([1, 2, 3], [2, 1, 3])
check(d.wert == 13 and d.matrix == Matrix([[2, 1, 3], [4, 2, 6], [6, 3, 9]]), "1: aᵀb = 13, abᵀ")
r = loese("SW8.2a")
check(r.P == Matrix([[4, 4, 2], [4, 4, 2], [2, 2, 1]]).scaled(F(1, 9)), "2a: P")
check(r.p == Vector([4, 4, 2]) and r.e == Vector([-1, 0, 2]), "2a: p, b − p")
null = lk.senkrecht_zu_spaltenraum([2, 2, 1])
check(len(null) == 2 and all(lk.projektionsmatrix([2, 2, 1]).P @ n.as_matrix() == Matrix([[0]] * 3)
                             for n in null), "2a: zwei Vektoren mit Projektion 0")
r = loese("SW8.2b")
check([h[1] for h in r.highlights] == [Vector([3, 0, 0]), Vector([0, 4, 0]), Vector([0, 0, 4])], "2b")
r = loese("SW8.3a")
check(r.P == Matrix([[5, 0, 0], [0, 4, 2], [0, 2, 1]]).scaled(F(1, 5)), "3a: P")
check(r.p == Vector([3, F(24, 5), F(12, 5)]) and r.e == Vector([0, F(-4, 5), F(8, 5)]), "3a: p, e")
check(lk.senkrecht_zu_spaltenraum([[2, 1], [2, 0], [1, 0]]) == [Vector([0, -1, 2])], "3a: Aᵀb = 0")
check(lk.projektionsmatrix([2, 2, 1]).P == Matrix([[4, 4, 2], [4, 4, 2], [2, 2, 1]]).scaled(F(1, 9)),
      "3b: aaᵀ/aᵀa")
r = loese("SW8.4")
check(r.x == Vector([F(7, 6), F(1, 2)]) and r.P == Matrix([[5, 2, -1], [2, 2, 2], [-1, 2, 5]]).scaled(F(1, 6)),
      "4: x̂ = ⅙(7, 3), P")
r = loese("SW8.5")
check(r.x == Vector([F(11, 10), F(6, 10)]), "5: x̂ = 1/10·(11, 6)")
check(r.P == Matrix([[7, 4, 1, -2], [4, 3, 2, 1], [1, 2, 3, 4], [-2, 1, 4, 7]]).scaled(F(1, 10)), "5: P")
r = loese("SW8.6")
check(r.AtA == Matrix([[3, 6], [6, 12]]) and not r.invertierbar, "6: AᵀA singulär")
lin = lk.regression([(0, 6), (1, 0), (2, 0)])
check(any(s.title == "Linearkombination der Spalten" and "5\\,a_{1} - 3\\,a_{2}" in s.detail
          for s in lin.steps), "Notizen: p = 5a₁ − 3a₂")
check(any(s.title == "Sonderfall" for s in lk.kleinste_quadrate([[2, 1], [2, 0], [1, 0]], [0, -1, 2]).steps),
      "Notizen SW9: Aᵀb = 0 ⇒ Pb = 0")

print("SW9 Lösung 1–3")
r = loese("SW9.1a")
check("stimmt" in r.steps[0].note and all("stimmt" in s.note for s in r.steps[1:5]), "1a, 2: Proben")
check(abs(float(r.highlights[-1][1]) - 3075.2) < 1e-9, "SQT = 3075.2 (Folie 21)")
check("100 \\times 5" in loese("SW9.1b").highlights[0][1], "1b: 100 × 5")
r = loese("SW9.3")
check(r.b == Vector([F(-3, 4), F(1, 2), F(3, 2)]), "3c: b̂ = ¼(−3, 2, 6)")
check(r.P == Matrix([[3, 1, -1, 1], [1, 3, 1, -1], [-1, 1, 3, 1], [1, -1, 1, 3]]).scaled(F(1, 4)), "3d: P")
check(r.yhat == Vector([F(5, 4), F(7, 4), F(13, 4), F(11, 4)]), "3e: ŷ")
check(r.e == Vector([F(-1, 4), F(1, 4), F(-1, 4), F(1, 4)]), "3e: e")
check(r.sqr == F(1, 4) and r.sqt == F(11, 4) and abs(float(r.r2) - 0.91) < 0.001, "3f: R² ≈ 0.91")

print("Alle Aufgaben lösbar und anzeigbar")
for k in liste("SW7") + liste("SW8") + liste("SW9"):
    try:
        x = loese(k)
        check(x.latex() and x._repr_html_() and repr(aufgabe(k)), k)
    except Exception as exc:  # noqa: BLE001
        check(False, f"{k}: {exc!r}")

print("Zeichnungen")
for fig in (lk.plot_homogen_3d(), lk.plot_f_wuerfel(), lk.plot_projektion_raum([[2, 1], [2, 0], [1, 0]], [3, 4, 4]),
            lk.plot_projektion_raum([2, 2, 1], [3, 4, 4]),
            lk.plot_regressionsebene([[1, 1], [2, 1], [2, 2], [1, 2]], [1, 2, 3, 3]),
            lk.plot_rotationsreihe("a", lk.BUCHSTABE_F_SW7)):
    check(fig.axes, "Figur hat Achsen")
for bad in (lambda: lk.plot_projektion_raum([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [1, 2, 3]),
            lambda: lk.plot_regressionsebene([[1], [2], [3]], [1, 2, 4]),
            lambda: lk.drehung_achse((0, 0, 0), 30)):
    try:
        bad()
        check(False, "ValueError erwartet")
    except ValueError:
        pass

print("Animationen (nur Aufträge)")
j = job_drehzentrum(lk.drehung(90), (2, 3), [(1, 1), (2, 1), (2, 2)])
check(j.scene == "drehzentrum" and j.matrix == [[0.0, -1.0, 2.0], [1.0, 0.0, 3.0]], "Drehzentrum")
check(anim.AnimationJob.from_json(j.to_json()).matrix == j.matrix, "JSON")
j = job_projektion_ebene([[2, 1], [2, 0], [1, 0]], [3, 4, 4])
check(j.vectors[3] == [3.0, 4.8, 2.4], "Projektion: p")
j = job_regressionsebene([[1, 1], [2, 1], [2, 2], [1, 2]], [1, 2, 3, 3])
check(j.matrix == [[-0.75, 0.5, 1.5]], "Regressionsebene: b̂")
check(all(anim.SCENE_NAMES[k] and anim._BUILDERS[k] == "_build_sw79_scenes"
          for k in ("drehzentrum", "proj_ebene", "regr_ebene")), "Szenen registriert")

print()
print("Alle Tests bestanden." if not FAILS else f"{len(FAILS)} Fehler")
sys.exit(1 if FAILS else 0)
