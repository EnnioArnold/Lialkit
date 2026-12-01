# lialkit

Lern-Kit für LIAL (HSLU, Lineare Algebra), Sprache Deutsch (Docstrings, Rechenwege, UI).
Der Repo-Ordner heisst nicht immer `lialkit`, importiert wird aber `lialkit`:
darum muss ein Ordner `lialkit` (oder Symlink darauf) im Elternordner liegen / auf
`PYTHONPATH` stehen. Tests: `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python3 tests/tests_<modul>.py`.

## Aufbau
`rechnen/` Rechenkern (exakt mit Brüchen, Ergebnis-Klassen `*Result` mit `steps`/`highlights`),
`grafik/` Matplotlib-Zeichnungen (`plots*.py`, Original Charcoal, Bild Orange), Manim-Animationen (`anim.py`, je Thema `anim_<thema>.py`) und Partikel (`particles.py`),
`aufgaben/` Übungsaufgaben (`exercises.py`, Schlüssel `SW<n>.<aufgabe>`), `design.py` Tokens (Replicate-Look; Farben, Radien, Schriften: nur hier ändern), `assets/fonts/` mitgelieferte Schriften, `app/lialkit_qt.py` Fenster, `tests/` ein Skript je Modul.

## Woche hinzufügen (Checkliste)
1. Material lesen (Folien, Übungen, Lösungen, Notiz-md in `Week n/`). Mit Vorwoche per Textvergleich prüfen: manchmal ist der Stoff identisch (SW6 = SW5).
2. Rechnen: neue Funktionen in `rechnen/<thema>.py` (Name deutsch, Docstring, Rückgabe `*Result` mit `Step`s, `decimal=`-Argument, keine Breaking Changes).
3. Export: in `__init__.py` importieren, in `__all__`, in `info()` und im Modul-Docstring eintragen.
4. Grafik/Animation: `grafik/plots_*.py` (Dekorator `@_swiss`, Farben aus `design.py`), ggf. Szene in `grafik/anim_<thema>.py` (in `anim.py` registrieren).
5. Aufgaben: in `aufgaben/exercises.py` als `Exercise("SW<n>.<x>", "SW<n>", ...)` mit Daten aus dem Blatt; `loese()` um neue `method` erweitern; Lösungen nur aus `lial-sw-0n-loesungen.pdf`, Unklares als TODO. Fragen aus den Folien, die nicht auf dem Blatt stehen, zusätzlich als `SW<n>.F<folie>` aufnehmen, im `note` als »keine Musterlösung vorhanden« kennzeichnen und nichts erfinden.
6. App: Rechnung/Seite in `app/lialkit_qt.py` registrieren (z. B. `VECTOR_OPS`, `MAP_OPS`, Hilfedialog; neue Seite hinten an `seg_page`/`stack` anhängen und in den drei Schleifen über die Seiten nachtragen), bestehende Indizes nicht verschieben.
7. Doku: README (Wochenzahl, Abschnitt, Fenster, »Geprüft gegen«, Tests), Docstring-Kopf `__init__.py`.
8. Tests: neues `tests/tests_<thema>.py` mit Beispielen aus Folien/Lösungen; ganze Suite laufen lassen (alle `tests/tests_*.py`), App headless prüfen.
9. Git: kleine Conventional Commits (`feat:`, `test:`, `docs:`), Branch `feat/week-n`; Modul-Aliase in `__init__.py` nicht für Namen anlegen, die schon Funktionen sind (`homogen` ist eine Funktion, darum heisst das Modul `homogen_3d`).
