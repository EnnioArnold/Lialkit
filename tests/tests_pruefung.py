#!/usr/bin/env python3
"""
Tests für die Wolfram-Prüfung, die Tabs und die Einstellungen (ohne Netz, Wolfram wird nachgestellt).
Start: python3 tests/tests_pruefung.py
"""
import os
import sys

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("MPLBACKEND", "Agg")
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
sys.path.insert(0, os.path.join(os.path.dirname(_here), "app"))

try:
    import PySide6  # noqa: F401
except ImportError:
    print("SKIP: PySide6 nicht installiert")
    sys.exit(0)

import lialkit_qt as Q  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from seiten import pruefung as P, rechnungen as R  # noqa: E402

_app = QApplication.instance() or QApplication([])
if Q.FONTS is None:
    Q.FONTS = Q.Fonts()

alle = [r for l in (R.GAUSS_RAUM, R.VEKTOREN_RAUM, R.ABBILDUNGEN_RAUM, R.PROJEKTION_RAUM,
                    R.EIGEN, R.DIAGONALISIERUNG, R.SVD, R.PCA_SEITE) for r in l]
ohne = [r.name for r in alle if r.name not in P.PRUEFUNGEN]
assert ohne == ["F auf dem Würfel"], ohne          # nur reine Geometrie bleibt ungeprüft

# Zahlen lesen
assert P.zahlen_aus("{3.61803, 1.38197}") == [3.61803, 1.38197]
assert P.zahlen_aus("{−0.5, 1.2×10^-16, 3/4}") == [-0.5, 1.2e-16, 0.75]
assert P._gleich([3, 1], [1.000001, 3.0], sort=True)
assert not P._gleich([3, 1], [1, 3], sort=False)

# Jede Rechnung baut mit den Vorgaben Prüfpunkte; Wolfram antwortet hier mit unseren eigenen Zahlen.
def echo(_appid, queries):
    return {k: "{" + ", ".join(f"{x:.9g}" for x in checks[int(k)].ours) + "}"
            if not isinstance(checks[int(k)].ours, bool) else "is a matrix" for k in queries}

P.Q._ask = echo
for r in alle:
    f = P.PRUEFUNGEN.get(r.name)
    if f is None:
        continue
    checks = f({x.key: x.default for x in r.felder})
    assert checks, r.name
    rep = P.lauf("x", [c for c in checks if c.ours != []])
    assert rep.verdict == "ok", (r.name, [(c.name, c.status, c.ours, c.theirs) for c in rep.checks])

# Ein falscher Wert wird erkannt
checks = P.PRUEFUNGEN["Eigenwerte und Eigenvektoren"]({"A": "2 1; 1 2", "ab": "1"})
P.Q._ask = lambda *_: {str(i): "{99}" for i in range(len(checks))}
assert P.lauf("x", checks).verdict == "bad"

# Tabs: Zeichnung/Animation nur, wenn es sie gibt; Wolfram dort, wo geprüft wird
w = Q.MainWindow()
seiten = {type(p).__name__: p for p in w.findChildren(Q.QWidget) if hasattr(p, "seg_out")}
rs = [p for p in w.findChildren(Q.QWidget) if type(p).__name__ == "RechnerSeite"]
for p in rs:
    for rechnung in p.rechnungen:
        p.set_op(rechnung.name)
        names = [Q.TAB_NAMES[t] for t in p.tabs]
        assert ("Zeichnung" in names) == (rechnung.zeichne is not None), (rechnung.name, names)
        assert ("Wolfram" in names) == (rechnung.name in P.PRUEFUNGEN), (rechnung.name, names)

# Aufgaben: ein Knopf zeigt und verbirgt die Lösung
from seiten.aufgaben import AufgabenSeite  # noqa: E402
a = [p for p in w.findChildren(Q.QWidget) if isinstance(p, AufgabenSeite)][0]
a.liste.setCurrentRow(0)
assert a.btn.text() == "Lösung zeigen"
a.umschalten()
assert a.btn.text() == "Lösung verbergen" and a.gezeigt
a.umschalten()
assert a.btn.text() == "Lösung zeigen" and not a.gezeigt

# Einstellungen öffnen sich mit allen Abschnitten
d = Q.EinstellungenDialog(w, "wolfram")
assert d.field is not None and d.seg_fmt is not None and d.drop_q.value in Q.ANIM_QUALITY
print("OK tests_pruefung")
