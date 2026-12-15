"""
Startseite: Hero-Band (Orange mit Glow und Pink-Verlauf) und die
Semesterwochen SW1–SW13 als Kacheln; ein Klick öffnet die passende Seite.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QRadialGradient
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QPushButton,
                               QVBoxLayout, QWidget)

import lialkit_qt as Q
from lialkit import design as D

# (Woche, Titel, Inhalt, Ziel in der Navigation)
WOCHEN = [
    ("SW 1", "Vektoren, Geraden, Ebenen", "Linearkombination, Skalar- und Vektorprodukt, Schnitte",
     "Vektoren im Raum"),
    ("SW 2", "Gauss-Elimination", "Stufenform, Lösungsmenge, drei Ebenen im Raum", "Gauss-Elimination"),
    ("SW 3", "LR-Zerlegung", "A = LR, Vorwärts- und Rückwärtseinsetzen", "LR-Zerlegung"),
    ("SW 4", "Inverse, Determinante", "Gauss-Jordan, Sarrus, Laplace, Volumen", "Inverse"),
    ("SW 5", "Lineare Abbildungen", "Drehung, Spiegelung, Scherung, Zusammensetzen", "Abbildungen"),
    ("SW 6", "Abbildungen im Raum", "Transponierte, eigene Punkte, Q = A·P in R³", "Abbildungen im Raum"),
    ("SW 7", "Skalarprodukt, homogen", "Länge, Winkel, orthogonal, Drehung um Achse", "Skalarprodukt"),
    ("SW 8", "Regression, Projektion", "x̂ = (AᵀA)⁻¹Aᵀb, P, Projektion im Raum", "Regression"),
    ("SW 9", "Multiple Regression", "b̂, P, Q, M, R², Regressionsebene", "Projektion im Raum"),
    ("SW 10", "Eigenwerte", "charakteristische Gleichung, Spektralzerlegung", "Eigenwerte"),
    ("SW 11", "Diagonalisierung", "A = VΛV⁻¹, positiv definit, Potenzen, Markov", "Diagonalisierung"),
    ("SW 12", "Singulärwertzerlegung", "A = UΣVᵀ, vier Teilräume, Bildkompression", "SVD"),
    ("SW 13", "PCA, Pseudoinverse", "Zentrieren, Kovarianz, Hauptachsen, A⁺", "PCA"),
]


class HeroBand(QFrame):
    """Orange Fläche mit warmem Glow oben rechts und Pink-Verlauf unten links (nur Atmosphäre)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(300)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        path = QPainterPath()
        path.addRoundedRect(r, D.RADIUS["lg"], D.RADIUS["lg"])
        p.setClipPath(path)
        p.fillRect(r, QColor(D.PRIMARY))
        for fx, fy, rad, farbe, a in ((0.85, 0.1, 0.65, D.HERO_GLOW, 0.95),
                                      (0.1, 1.05, 0.55, D.HERO_PINK, 0.75),
                                      (0.55, 1.2, 0.4, D.HERO_GLOW, 0.5)):
            c = QColor(farbe)
            g = QRadialGradient(QPointF(fx * r.width(), fy * r.height()), rad * r.width())
            c.setAlphaF(a)
            g.setColorAt(0, c)
            c.setAlphaF(0)
            g.setColorAt(1, c)
            p.fillRect(r, g)


class Kachel(QPushButton):
    """Eine Semesterwoche; flach, Hairline, beim Überfahren Tinten-Rand."""

    def __init__(self, woche, titel, text, parent=None):
        super().__init__(parent)
        self.setObjectName("tile")
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(132)
        self.setAccessibleName(f"{woche}: {titel}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(6)
        lay.addWidget(Q.label(woche, 12, "blue", weight=QFont.DemiBold))
        lay.addWidget(Q.label(titel, 18, weight=QFont.DemiBold, wrap=True))
        lay.addWidget(Q.label(text, 13, "sec", wrap=True))
        lay.addStretch(1)
        for lb in self.findChildren(Q.QLabel):
            lb.setAttribute(Qt.WA_TransparentForMouseEvents)
            lb.setTextInteractionFlags(Qt.NoTextInteraction)


class StartSeite(QWidget):
    gehe = Signal(str)          # Name des Navigationseintrags

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 32, 32, 48)
        outer.setSpacing(0)

        self.hero = HeroBand()
        hl = QVBoxLayout(self.hero)
        hl.setContentsMargins(48, 44, 48, 44)
        hl.setSpacing(0)
        hl.addWidget(self._weiss(Q.label("LIAL · HSLU · Lineare Algebra", 14, weight=QFont.DemiBold)))
        hl.addSpacing(16)
        hl.addWidget(self._weiss(Q.label("Lineare Algebra,\nSchritt für Schritt.", 56,
                                         weight=QFont.Bold, display=True, wrap=True)))
        hl.addSpacing(16)
        hl.addWidget(self._weiss(Q.label(
            "Jede Rechnung mit Eingabe, exaktem Rechenweg, Zeichnung in 2D und 3D und "
            "Animation — Notation wie in den Folien.", 18, wrap=True)))
        hl.addSpacing(28)
        row = QHBoxLayout()
        row.setSpacing(12)
        self.btn_los = Q.pill("Mit SW 1 beginnen", "hero", lambda: self.gehe.emit("Vektoren im Raum"))
        self.btn_aufg = Q.pill("Aufgaben öffnen", "heroghost", lambda: self.gehe.emit("Aufgaben"))
        row.addWidget(self.btn_los)
        row.addWidget(self.btn_aufg)
        row.addStretch(1)
        hl.addLayout(row)
        hl.addStretch(1)
        outer.addWidget(self.hero)

        outer.addSpacing(48)
        outer.addWidget(Q.label("Semesterwochen", 32, weight=QFont.Bold, display=True))
        outer.addSpacing(8)
        outer.addWidget(Q.label("Wähle eine Woche — die Seite öffnet mit der passenden Rechnung.",
                                16, "sec", wrap=True))
        outer.addSpacing(24)
        grid = QGridLayout()
        grid.setSpacing(16)
        self.kacheln = []
        for i, (woche, titel, text, ziel) in enumerate(WOCHEN):
            k = Kachel(woche, titel, text)
            k.clicked.connect(lambda _=False, z=ziel: self.gehe.emit(z))
            grid.addWidget(k, i // 3, i % 3)
            self.kacheln.append(k)
        outer.addLayout(grid)
        outer.addStretch(1)

    @staticmethod
    def _weiss(lb):
        lb.setProperty("colorKey", None)
        lb.setStyleSheet(f"color: {D.ON_DARK}; background: transparent;")
        return lb

    def form_mitte(self) -> QPointF:
        """Wo der Staub auf dem Hero-Band seine Form bildet (Fensterkoordinaten)."""
        r = self.hero.rect()
        pt = self.hero.mapTo(self.window(), r.topRight())
        return QPointF(pt.x() - 150, pt.y() + r.height() / 2)

    def restyle(self):
        pass
