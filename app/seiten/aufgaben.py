"""
Aufgaben aus den Übungsblättern (aufgaben/exercises.py): links die Liste je
Woche, rechts Aufgabe und Lösung. Beweis- und Verständnisfragen haben keine
Rechnung; dort steht der Hinweis (note) statt eines Fehlers.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QVBoxLayout, QWidget

import lialkit_qt as Q
from lialkit.aufgaben import exercises as E
from lialkit.rechnen.core import Matrix, Vector
from lialkit.rechnen.render import Result, Step

OHNE_RECHNUNG = ("beweis", "frage", "program", "antwort")


def aufgabe_als_result(ex) -> Result:
    """Die Aufgabe selbst (gegebene Grössen) im Format des Rechenwegs."""
    out = Result()
    out.title, out.summary = f"{ex.key} — {ex.title}", ex.task
    gross = [(k, v) for k, v in ex.data.items() if isinstance(v, (Matrix, Vector))]
    rest = [f"{k} = {v}" for k, v in ex.data.items() if not isinstance(v, (Matrix, Vector))]
    if gross or rest:
        out.steps.append(Step("Gegeben", detail="\n".join(rest), items=gross))
    if ex.note:
        out.warnings.append(ex.note)
    return out


def _woche(key: str) -> int:
    return int(key.split(".")[0][2:])


class AufgabenSeite(QWidget):
    def __init__(self, window, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.win = window
        self.decimal = Q.einstellung("dezimal", False, bool)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 28, 32, 32)
        outer.setSpacing(0)
        outer.addWidget(Q.label("SW 1 – SW 12", 12, "ter", weight=QFont.DemiBold))
        outer.addSpacing(4)
        outer.addWidget(Q.label("Aufgaben", 40, weight=QFont.Bold, display=True))
        outer.addSpacing(8)
        outer.addWidget(Q.label("Alle Aufgaben der Übungsblätter mit Lösungsweg — erst selbst "
                                "rechnen, dann vergleichen. Lösungen nur aus den Musterlösungen.",
                                16, "sec", wrap=True))
        outer.addSpacing(24)
        cols = QHBoxLayout()
        cols.setSpacing(24)
        outer.addLayout(cols, 1)

        self.card_list = Q.Card()
        cols.addWidget(self.card_list, 2)
        lay = self.card_list.lay
        top = QHBoxLayout()
        top.addWidget(Q.label("Woche", 16, weight=QFont.DemiBold))
        top.addStretch(1)
        wochen = ["Alle"] + [f"SW{n}" for n in range(1, 13)]
        self.drop = Q.Dropdown(wochen, value="Alle")
        self.drop.setFixedWidth(120)
        self.drop.picked.connect(self.filter)
        top.addWidget(self.drop)
        lay.addLayout(top)
        lay.addSpacing(12)
        self.liste = QListWidget()
        self.liste.setFont(Q.FONTS.f(14))
        self.liste.setMinimumHeight(420)
        self.liste.currentRowChanged.connect(self.zeigen)
        lay.addWidget(self.liste, 1)

        self.card_out = Q.Card()
        cols.addWidget(self.card_out, 3)
        olay = self.card_out.lay
        row = QHBoxLayout()
        row.setSpacing(8)
        self.gezeigt = False
        self.btn = Q.pill("Lösung zeigen", "primary", self.umschalten)
        row.addWidget(self.btn)
        self.seg_fmt = Q.Segmented(["Brüche", "Dezimal"], int(self.decimal))
        self.seg_fmt.changed.connect(self._format)
        row.addWidget(self.seg_fmt)
        row.addStretch(1)
        olay.addLayout(row)
        olay.addSpacing(16)
        self.view = Q.ResultView()
        olay.addWidget(self.view, 1)
        self.filter("Alle")

    def filter(self, woche: str):
        keys = E.liste(None if woche == "Alle" else woche)
        self.keys = sorted(keys, key=lambda k: (_woche(k), k))
        self.liste.blockSignals(True)
        self.liste.clear()
        for k in self.keys:
            self.liste.addItem(f"{k}   {E.EXERCISES[k].title}")
        self.liste.blockSignals(False)
        if self.keys:
            self.liste.setCurrentRow(0)

    def key(self) -> str:
        return self.keys[max(0, self.liste.currentRow())]

    def _knopf(self):
        self.btn.setText("Lösung verbergen" if self.gezeigt else "Lösung zeigen")

    def umschalten(self):
        """Ein Knopf: erst Lösung zeigen, danach wieder verbergen."""
        if self.gezeigt:
            self.zeigen()
        else:
            self.loesen()

    def zeigen(self, _row=None):
        self.gezeigt = False
        self._knopf()
        ex = E.aufgabe(self.key())
        self.view.show_result(aufgabe_als_result(ex), self.decimal)
        self.btn.setEnabled(ex.method not in OHNE_RECHNUNG)
        self.btn.setToolTip("" if self.btn.isEnabled() else "Ohne Rechnung — siehe Hinweis.")

    def _format(self, i: int):
        self.decimal = bool(i)
        self.loesen() if self.gezeigt else self.zeigen()

    def loesen(self):
        ex = E.aufgabe(self.key())
        if ex.method in ("beweis", "frage"):          # loese() wirft hier ValueError
            self.zeigen()
            return
        try:
            res = E.loese(ex.key, decimal=self.decimal)
        except (ValueError, ZeroDivisionError) as exc:
            self.view.show_error(f"{ex.note}\n\n{exc}" if ex.note else str(exc))
            self.gezeigt = True
            self._knopf()
            return
        if not hasattr(res, "steps"):                 # manche Aufgaben geben eine Zahl/Matrix
            out = Result(self.decimal)
            out.title, out.summary, out.highlights = ex.title, ex.task, [("", res)]
            res = out
        self.view.show_result(res, self.decimal)
        self.gezeigt = True
        self._knopf()
        Q.funken_bei(self.btn)

    def restyle(self):
        if self.keys:
            self.zeigen()
