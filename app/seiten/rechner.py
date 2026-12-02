"""
Eine Rechner-Seite für viele Rechnungen: links Auswahl und Eingabe, rechts
Rechenweg, Zeichnung und Animation (dieselbe Karte wie auf den alten Seiten).

Eine Rechnung ist nur Daten (`Rechnung`): Felder, eine Funktion, die ein
lialkit-Result liefert, und optional Zeichnung und Animationsauftrag. Die
Listen je Thema stehen in `rechnungen.py`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLineEdit, QPushButton,
                               QVBoxLayout, QWidget)

import lialkit_qt as Q
from lialkit.rechnen.core import Matrix, Vector, parse_number


# --------------------------------------------------------------------------
# Eingabe lesen
# --------------------------------------------------------------------------

def zahlen(text: str) -> list:
    """»1 2 -3/4« oder »1, 2, 0.5« als Brüche (Komma trennt, Dezimalpunkt)."""
    teile = [t for t in re.split(r"[,\s]+", text.strip().strip("()[]")) if t]
    if not teile:
        raise ValueError("Bitte Zahlen eingeben, z. B. 1 2 3")
    return [parse_number(t) for t in teile]


def matrix(text: str, augmented: bool = False) -> Matrix:
    """Zeilen mit »;« oder Zeilenumbruch trennen: »2 1; 1 2«."""
    zeilen = [zahlen(z) for z in re.split(r"[;\n]+", text) if z.strip()]
    if not zeilen or len({len(z) for z in zeilen}) != 1:
        raise ValueError("Jede Zeile braucht gleich viele Einträge, Zeilen mit ; trennen")
    return Matrix(zeilen, augmented=augmented)


def vektor(text: str) -> Vector:
    return Vector(zahlen(text))


def vektoren(text: str) -> list[Vector]:
    """Mehrere Vektoren: »(1,0,0) (0,1,0)« oder mit ; getrennt."""
    gruppen = re.findall(r"\(([^()]*)\)", text) or [g for g in text.split(";") if g.strip()]
    if not gruppen:
        raise ValueError("Vektoren als (1,0,0) (0,1,0) eingeben")
    return [vektor(g) for g in gruppen]


# --------------------------------------------------------------------------
# Beschreibung einer Rechnung
# --------------------------------------------------------------------------

@dataclass
class Feld:
    key: str
    label: str
    default: str = ""
    art: str = "text"           # text | bool
    hilfe: str = ""


@dataclass
class Rechnung:
    name: str
    felder: list[Feld]
    rechne: Callable            # (werte: dict, decimal: bool) -> Result
    zeichne: Callable | None = None   # (werte) -> Figur oder (Figur, Hinweis)
    anim: Callable | None = None      # (werte, quality) -> AnimationJob oder Text
    hinweis: str = ""
    dezimal: bool = False             # Näherungen: gleich dezimal zeigen


# --------------------------------------------------------------------------
# Die Seite
# --------------------------------------------------------------------------

class RechnerSeite(QWidget):
    """Seite mit einer Liste von Rechnungen; jede mit Eingabe, Rechenweg, Zeichnung, Animation."""

    ANIM_SUBTITLE = "Zeigt die Rechnung als kurzen Film, gerendert mit manimgx im Hintergrund."

    def __init__(self, window, woche: str, titel: str, lede: str,
                 rechnungen: list[Rechnung], parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.win = window
        self.titel = titel
        self.rechnungen = rechnungen
        self.op = rechnungen[0]
        self.decimal = False
        self.werte: dict[str, dict[str, str]] = {r.name: {f.key: f.default for f in r.felder}
                                                  for r in rechnungen}
        self.edits: dict[str, QLineEdit | QCheckBox] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 28, 32, 32)
        outer.setSpacing(0)
        outer.addWidget(Q.label(woche, 12, "ter", weight=QFont.DemiBold))
        outer.addSpacing(4)
        outer.addWidget(Q.label(titel, 40, weight=QFont.Bold, display=True))
        outer.addSpacing(8)
        outer.addWidget(Q.label(lede, 16, "sec", wrap=True))
        outer.addSpacing(24)
        cols = QHBoxLayout()
        cols.setSpacing(24)
        outer.addLayout(cols, 1)
        left = QVBoxLayout()
        left.setSpacing(16)
        cols.addLayout(left, 2)
        right = QVBoxLayout()
        cols.addLayout(right, 3)

        # Auswahl: Pillen untereinander, die aktive orange
        self.card_ops = Q.Card()
        left.addWidget(self.card_ops)
        self.card_ops.lay.addWidget(Q.label("Rechnung", 16, weight=QFont.DemiBold))
        self.card_ops.lay.addSpacing(12)
        self.chips: list[QPushButton] = []
        for r in rechnungen:
            b = Q.pill(r.name, "chip", lambda _=False, r=r: self.set_op(r.name), small=True)
            b.setCheckable(True)
            self.chips.append(b)
            self.card_ops.lay.addWidget(b)
            self.card_ops.lay.addSpacing(6)

        # Eingabe
        self.card_in = Q.Card()
        left.addWidget(self.card_in)
        lay = self.card_in.lay
        lay.addWidget(Q.label("Eingabe", 16, weight=QFont.DemiBold))
        lay.addSpacing(4)
        lay.addWidget(Q.label("Zahlen mit Leerzeichen oder Komma trennen, Zeilen mit ; — "
                              "Brüche wie 3/4, Dezimalpunkt.", 12, "ter", wrap=True))
        lay.addSpacing(12)
        self.form = QVBoxLayout()
        self.form.setSpacing(6)
        lay.addLayout(self.form)
        lay.addSpacing(16)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.btn = Q.pill("Rechnen", "primary", self.compute)
        row.addWidget(self.btn)
        self.seg_fmt = Q.Segmented(["Brüche", "Dezimal"], 0)
        self.seg_fmt.changed.connect(self.set_format)
        row.addWidget(self.seg_fmt)
        row.addStretch(1)
        lay.addLayout(row)
        self.lbl_err = Q.label("", 13, "red", wrap=True)
        lay.addWidget(self.lbl_err)
        self.lbl_note = Q.label("", 12, "ter", wrap=True)
        lay.addSpacing(8)
        lay.addWidget(self.lbl_note)
        left.addStretch(1)

        Q.output_card(self, right)
        self.wolfram = Q.WolframPanel(
            self._wolfram_run,
            "Rechnet die wesentlichen Grössen dieser Rechnung bei Wolfram|Alpha nach "
            "und vergleicht Zahl für Zahl.")
        Q.add_wolfram_tab(self, self.wolfram)
        self.set_op(rechnungen[0].name)

    # -- Auswahl und Eingabe ------------------------------------------------

    def _merken(self):
        for key, ed in self.edits.items():
            self.werte[self.op.name][key] = (
                "1" if ed.isChecked() else "") if isinstance(ed, QCheckBox) else ed.text()

    def set_op(self, name: str):
        if self.edits:
            self._merken()
        self.op = next(r for r in self.rechnungen if r.name == name)
        for b in self.chips:
            b.setChecked(b.text() == name)
        Q.clear_layout(self.form)
        self.edits = {}
        for f in self.op.felder:
            wert = self.werte[name][f.key]
            if f.art == "bool":
                ed = QCheckBox(f.label)
                ed.setFont(Q.FONTS.f(14))
                ed.setChecked(bool(wert))
                ed.toggled.connect(lambda _=None: self.anim.refresh())
                self.form.addWidget(ed)
            else:
                self.form.addWidget(Q.label(f.label, 13, weight=QFont.DemiBold))
                ed = QLineEdit(wert)
                ed.setObjectName("field")
                ed.setFont(Q.FONTS.f(14, mono=True))
                ed.setFixedHeight(40)
                ed.setAccessibleName(f.label)
                ed.returnPressed.connect(self.compute)
                ed.textChanged.connect(lambda _=None: self.anim.refresh())
                self.form.addWidget(ed)
                if f.hilfe:
                    self.form.addWidget(Q.label(f.hilfe, 12, "ter", wrap=True))
                self.form.addSpacing(6)
            self.edits[f.key] = ed
        self.lbl_note.setText(self.op.hinweis)
        self.lbl_err.setText("")
        self.decimal = self.op.dezimal or Q.einstellung("dezimal", False, bool)
        self.seg_fmt.set_value(int(self.decimal))
        self.view._placeholder("Noch nichts gerechnet — »Rechnen« drücken.")
        self.plot.show_message("Die Zeichnung erscheint nach »Rechnen«.")
        from .pruefung import PRUEFUNGEN
        self.wolfram_tab = self.op.name in PRUEFUNGEN
        self.wolfram.invalidate()
        Q.update_tabs(self, self.op.zeichne is not None, self.op.anim is not None)
        Q.show_view(self, 0)
        self.anim.refresh()

    def set_format(self, index: int):
        self.decimal = bool(index)
        self.compute()

    def values(self) -> dict:
        self._merken()
        return dict(self.werte[self.op.name])

    # -- Rechnen --------------------------------------------------------------

    def result(self):
        return self.op.rechne(self.values(), self.decimal)

    def compute(self):
        try:
            res = self.result()
        except (ValueError, ZeroDivisionError, KeyError, IndexError) as exc:
            self.lbl_err.setText(str(exc))
            self.view.show_error(str(exc))
            Q.show_view(self, 0)
            return
        self.lbl_err.setText("")
        self.wolfram.invalidate()
        self.view.show_result(res, self.decimal)
        Q.show_view(self, 0)
        Q.funken_bei(self.btn)
        Q.auto_draw(self)
        if Q.einstellung("anim_auto", False, bool) and 2 in self.tabs:
            self.anim.render()

    def draw(self, show: bool = True):
        if self.op.zeichne is None:
            return
        if not Q.PlotCanvas.available():
            self.plot.show_message("Zum Zeichnen fehlt Matplotlib (pip install matplotlib).")
            return
        try:
            out = self.op.zeichne(self.values())
        except Exception as exc:          # Zeichnung darf die Rechnung nicht stören
            self.plot.show_message(f"Zeichnen ging nicht: {exc}")
            return
        fig, hint = out if isinstance(out, tuple) else (out, "")
        if fig is None:
            self.plot.show_message(hint)
            return
        figs = fig if isinstance(fig, list) else [fig]
        if any(hasattr(ax, "zaxis") for f in figs for ax in f.axes):
            hint = (hint + " " if hint else "") + "Mit gedrückter Maustaste drehen."
        self.plot.show_figure(fig, hint)
        if show:
            Q.show_view(self, 1)

    # -- Wolfram ----------------------------------------------------------------

    def _wolfram_run(self, appid: str):
        from .pruefung import PRUEFUNGEN, lauf
        checks = PRUEFUNGEN[self.op.name](self.values())
        return lambda: lauf(appid, checks)

    # -- Animation --------------------------------------------------------------

    def anim_key(self):
        return (self.op.name, tuple(sorted(self.values().items())))

    def build_job(self, _scene: str, quality: str):
        if self.op.anim is None:
            return ("Für diese Rechnung gibt es keine Animation — die Zeichnung zeigt das Bild"
                    if self.op.zeichne else "Für diese Rechnung gibt es keine Animation.")
        return self.op.anim(self.values(), quality)

    def restyle(self):
        self.view._placeholder("Nach dem Themawechsel neu rechnen.")
        self.plot.restyle()
        self.anim.restyle()
        self.wolfram.restyle()
