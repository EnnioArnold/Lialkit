# lialkit

Lineare Algebra mit nachvollziehbarem Rechenweg, gebaut zum Modul
I.BA_LIAL_MM.20 der HSLU. Deckt die Semesterwochen 1 bis 13 ab: Gauss, LR-Zerlegung,
Inverse und Determinante, Vektorrechnung (SW1 bis SW4), lineare Abbildungen (SW5 und SW6),
Skalarprodukt, orthogonale Abbildungen und homogene Koordinaten (SW7),
lineare Regression mit orthogonaler Projektion (SW8), multiple lineare
Regression mit Bestimmtheitsmass (SW9), Eigenwerte und Spektralzerlegung (SW10),
Diagonalisierung und Spektralsatz (SW11), die Singulärwertzerlegung (SW12) sowie
Hauptkomponentenanalyse und Pseudoinverse (SW13).

## Installieren

Nötig ist nur Python. Für die Zeichnungen und die App kommt dazu:

```bash
pip install -r requirements.txt      # numpy, matplotlib, plotly, PySide6
pip install manimgx                  # Animationen, freiwillig (Python 3.13+)
```

manimgx rendert auf der GPU und schreibt das MP4 ohne ffmpeg. Als Rückfall
geht Manim CE (`brew install cairo pango pkg-config ffmpeg`, `pip install manim`).
Die Videos folgen dem Design der App (siehe »Design«).

Der Ordner `lialkit/` liegt neben deinen Wochen-Ordnern. Aus einem
Notebook in `Week 3/` heraus:

```python
import sys
sys.path.insert(0, '..')
import lialkit as lk
```

## Aufbau

![Notebook und Fenster rechnen mit demselben Modul](docs/architektur.svg)

Notebook und Fenster teilen sich den Rechenkern, darum können ihre Ergebnisse
nicht auseinanderlaufen.

```
app/        das Fenster (lialkit_qt.py)
rechnen/    Rechenkern: core, render, solving, factor, inverse, determinant, vectors (SW1–4),
            abbildung (SW5/6), skalarprodukt und homogen_3d (SW7), regression (SW8),
            multiple_regression (SW9), eigen (SW10), diagonalisierung (SW11), svd (SW12),
            pca (SW13: Zentrierung, Kovarianz, PCA, kompakte SVD, Pseudoinverse)
grafik/     Zeichnungen: plots, plots_3d (SW1–6), plots_abbildung (SW5/6),
            plots_projektion (SW7–9), plots_raum (Blätter SW7–9), plots_eigen (SW10),
            plots_diagonalisierung (SW11), plots_svd (SW12), plots_pca (SW13)
            Animationen: anim (Einstieg, render), anim_kern (gemeinsame Grundlage), anim_3d (SW1–6),
            anim_linkomb, anim_raum (Abbildung 3×3, Drehung um Achse, Gerade und Ebene),
            anim_sw79 (SW7–9), anim_regression (SW8), anim_eigen, anim_spiegel (SW10),
            anim_diagonalisierung, anim_posdef, anim_potenz (SW11), anim_svd (SW12);
            particles (Partikel für Funken und Staub)
aufgaben/   Übungsaufgaben (exercises) und Vorlage zum Selbstprüfen (uebung)
design.py   Farben, Radien, Schriften (eine Stelle für App, Zeichnungen, Animationen)
assets/     mitgelieferte Schriften (fonts/)
docs/       Architektur-Diagramm
tests/      ein Testskript je Modul
```

Im Notebook bleiben die kurzen Namen: `import lialkit as lk`,
`from lialkit.exercises import liste`, `lialkit.anim` und so weiter.

## Zeichnungen und Animationen zu SW1 bis SW6 (flach und räumlich)

```python
lk.plot_gauss_ebenen(A, b)              # SW2: drei Ebenen; Schnittpunkt, -gerade oder leer
lk.plot_gerade_ebene(g, E)              # SW1 Folie 21 / Aufgabe 4: g: r = p + λu trifft E
lk.plot_linearkombination([a, b, c], [3, -2, 1], ["a", "b", "c"])   # SW1 Folie 17
lk.plot_kreuzprodukt(u, v)              # a × b senkrecht, |a × b| = Fläche (SW5/6)
lk.plot_determinante(A)                 # SW4 Folie 20/22: |det A| als Fläche bzw. Spatvolumen
lk.plot_lr(A)                           # SW3: Schritte E21, E31, … und P·A = L·R als Zahlenbild
lk.plot_inverse(A)                      # SW4: x → y = A·x und zurück y → x = A⁻¹·y
lk.plot_abbildung_3d(A)                 # Einheitswürfel und sein Bild unter A ∈ R³ˣ³
```

Manim-Szenen (`grafik/anim_3d.py`, gerendert mit `anim.render`):
`job_from_gauss_ebenen(A|b)` (Szene `gauss_ebenen`) und `job_from_determinante(A)`
(Szene `det_volumen`, Einheitswürfel → Spat).

Weitere Szenen im Stil von 3Blue1Brown (Gitter geht mit, Basisvektoren, Erklärzeile unten):
`linkomb`/`linkomb_3d` (Linearkombination und Spanne), `abbild_3d`, `drehachse`, `gerade_ebene`,
`posdef` (Q(x) = xᵀAx über dem Winkel), `regr_gerade` (Fehlerquadrate), `spiegel` (P und R),
`potenz` (uₖ = Aᵏu₀); je ein `job_*`-Helfer in der zugehörigen Datei, Test `tests/tests_anim_neu.py`.

Notation wie auf Folien und in den Notizen: Gerade r = p + λu (`Line.u` = `Line.d`),
Spat als Determinante der Spalten a, b, c, Eliminationsmatrizen E21, E31, E32 im
LR-Rechenweg, Spiegelung S = R(φ)·S_x·R(−φ). Ergänzt sind die Aufgaben SW1.1a–c,
SW2.1, SW2.2, SW3.2a/b (ohne Musterlösung; SW3.2b ist als TODO markiert).

## Lineare Abbildungen (SW5, SW6)

```python
lk.drehung(30)                         # Matrix der Drehung um 30°
lk.spiegelung_achse(30)                # Spiegelung an der Achse bei 30°
lk.abbilden(lk.scherung(1), lk.BUCHSTABE_F_FOLIEN)   # Bildpunkte Q = A·P
lk.zusammensetzen(A, B)                # erst A, dann B, also B·A
lk.finde_abbildung([(0,0),(1,0),(1,1),(0,1),(0,0)])   # Matrix aus der Bildfigur
lk.plot_abbildung(A)                   # Original Charcoal, Bild Orange
```

**SW6** behandelt denselben Stoff wie SW5 (gleiche Folien, gleiches Blatt, nur
das Datum ist ein anderes). Neu im Kit sind zwei Wünsche aus den Notizen:

```python
lk.transponierte_abbildung(A, P)       # was A^T mit denselben Punkten macht
lk.plot_abbildung(A, [(0,0),(2,1),(3,3)], transponiert=True)   # eigene Punkte, A^T gestrichelt
```

Die Zeilen von A sind die Spalten von A^T. Der Rechenweg ordnet ein: Ist A
symmetrisch, sind A und A^T dieselbe Abbildung; bei Drehungen und Spiegelungen
ist A^T die Umkehrung. Die Fläche (|det|) bleibt gleich. Im Fenster gibt es
unter »Abbildungen« die Rechnung »Transponierte« und das Objekt »Eigene«, in
das du Punkte wie `(0,0) (2,1) (3,3)` tippst.

`finde_abbildung` löst Aufgabe 1 vom Blatt: Es liest A aus den Bildern von e₁ und
e₂ ab, prüft die Ecke (1,1) und begründet sonst, warum es keine lineare Abbildung
gibt (der Nullpunkt bleibt nicht fest). Dann liefert es die 3×3-Matrix in
homogenen Koordinaten.

## Skalarprodukt, orthogonale Abbildungen, homogene Koordinaten (SW7)

```python
lk.skalarprodukt([1, 2], [3, -1])      # a·b, Längen, Winkel, Projektionslängen, parallel/senkrecht
lk.laenge([4, 3])                      # |a| = 5 (Folie 5)
lk.normieren([4, 3])                   # a⁰ = (4/5, 3/5) (Folie 6)
lk.senkrechter_vektor([4, 3])          # (−3, 4) und (3, −4) (Folie 15)
lk.pruefe_orthogonal(lk.drehung(30))   # längen- und winkeltreu? AᵀA = E, det = ±1 (Folie 17)
lk.drehung_um_zentrum(90, (2, 3))      # Übung Folie 23: M = T(c)·R·T(−c)
lk.abbildung_um_zentrum(A, (2, 3))     # dasselbe mit beliebiger 2×2-Matrix A
lk.drehung_3d("y", 90)                 # 4×4 in homogenen Koordinaten (Folie 25)
lk.verschiebung_3d(1, 2, 3)            # 4×4 (Folie 26)
lk.plot_skalarprodukt([4, 3], [1, 5])  # a, b und die Projektion von b auf a
```

`dot`, `angle` und `projection` aus SW1 bleiben, wie sie waren; `skalarprodukt`
zeigt zusätzlich alle Formen von Folie 15 auf einmal. Die 2D-Bausteine
(`homogen`, `verschiebung`, `zusammensetzen`) gab es schon aus SW5; wie auf
Folie 22 gilt T·R ≠ R·T, die zuerst wirkende Abbildung steht rechts.

Dazu das Übungsblatt (Aufgaben SW7.1a bis SW7.9):

```python
lk.pruefe_orthogonal(A, zeilen=True)   # Aufgabe 4a/b: Zeilen normiert und senkrecht, AAᵀ = I
lk.rotationsreihe("a", lk.BUCHSTABE_F_SW7)   # Aufgaben 6 und 7: F auf dem Kreis, Radius 15
lk.f_wuerfel()                         # Aufgabe 8: F auf den sechs Würfelseiten, M = T(c)·Rot·T(−c)
lk.drehung_achse((1, 1, 1), 120, punkt=(0, 0, 0))   # Aufgabe 9: Drehung um eine beliebige Gerade (4×4)
lk.plot_homogen_3d(lk.verschiebung_3d(1, 1, 0) @ lk.drehung_3d("z", 45))   # Würfel vorher/nachher
lk.plot_f_wuerfel()                    # Zeichnung von Aufgabe 8
```

Die Einheitsmatrix heisst wie in den Notizen und Lösungen I (AᵀA = I, A⁻¹ = Aᵀ).
Die Animation »drehzentrum« (`grafik/anim_sw79.py`) zeigt T(−c), A und T(c)
nacheinander.

## Regression und Projektion (SW8)

```python
r = lk.regression([(0, 6), (1, 0), (2, 0)])   # Folie 9
r.C, r.D, r.sqr                               # 5, −3, 6: b = 5 − 3t
r.p, r.e                                      # Projektion (5, 2, −1), Fehler (1, −2, 1)
r.vorhersage(3)                               # Wert der Geraden bei t = 3
lk.kleinste_quadrate(A, b)                    # x̂ = (AᵀA)⁻¹Aᵀb für beliebiges A
lk.projektionsmatrix(A)                       # P = A(AᵀA)⁻¹Aᵀ; ein Vektor a gibt aaᵀ/aᵀa
lk.plot_regression([(0, 6), (1, 0), (2, 0)])  # Gerade, Fehler; bei drei Punkten auch C(A) im Raum
```

Sind die Spalten von A linear abhängig, bricht die Rechnung mit der
Begründung von Folie 22 ab (AᵀA ist dann nicht invertierbar).

Übungsblatt und Wünsche aus den Notizen (Aufgaben SW8.1a bis SW8.6):

```python
lk.dyadisches_produkt([1, 2, 3], [2, 1, 3])   # Aufgabe 1: aᵀb = 13 und abᵀ
lk.kleinste_quadrate([[2, 1], [2, 0], [1, 0]], [3, 4, 4])   # Aufgabe 3a: p, e, P
lk.senkrecht_zu_spaltenraum([2, 2, 1])        # alle b mit Aᵀb = 0, also Pb = 0
lk.normalmatrix([[1, 2], [1, 2], [1, 2]])     # Aufgabe 6: AᵀA singulär
lk.plot_projektion_raum([[2, 1], [2, 0], [1, 0]], [3, 4, 4])   # b, p, e ⟂ C(A) im Raum
```

Der Rechenweg zeigt p als Linearkombination der Spalten (p = Ĉ·a₁ + D̂·a₂),
bei einem Vektor die Formel P = aaᵀ/aᵀa = a(aᵀa)⁻¹aᵀ und die Sonderfälle
Pb = b (b in C(A)) und Aᵀb = 0 ⇒ Pb = 0. Die Animation »proj_ebene« lässt b
auf die Ebene C(A) fallen.

## Multiple lineare Regression (SW9)

```python
r = lk.mehrfachregression(lk.GEWICHTHEBER_X, lk.GEWICHTHEBER_Y)   # Folien 5 bis 21
r.b                                  # b̂ = (XᵀX)⁻¹Xᵀy, Einserspalte wird ergänzt
r.yhat, r.e                          # ŷ = Py, e = Qy
r.P, r.Q, r.M                        # Hut-Matrix, Residualmatrix, zentrierende Matrix
r.sqt, r.sqe, r.sqr, r.r2            # 3075.2, …, 288.70, R² = 1 − SQR/SQT ≈ 0.9061
r.vorhersage([3, 1.5])               # Zielgrösse zu einem Einflussvektor
lk.zentriermatrix(5)                 # M = I − 11ᵀ/m (Folie 21)
lk.residualmatrix(X)                 # Q = I − X(XᵀX)⁻¹Xᵀ (Folie 13)
lk.plot_mehrfachregression(X, y)     # y gegen ŷ und SQT = SQE + SQR
```

Sind die Einflussgrössen korreliert (Spalten von X linear abhängig), bricht die
Rechnung mit der Begründung von Folie 22 ab. Der Rechenweg prüft P² = P, Pᵀ = P
und Xᵀe = 0.

Übungsblatt (Aufgaben SW9.1a bis SW9.3):

```python
lk.pruefe_pqm(lk.GEWICHTHEBER_X, lk.GEWICHTHEBER_Y)   # Aufgaben 1a, 2: Xᵀe = 0, P, Q, M, SQT = yᵀMy
lk.mehrfachregression([[1, 1], [2, 1], [2, 2], [1, 2]], [1, 2, 3, 3])   # Aufgabe 3: b̂ = ¼(−3, 2, 6), R² ≈ 0.91
lk.plot_regressionsebene([[1, 1], [2, 1], [2, 2], [1, 2]], [1, 2, 3, 3])   # Ebene durch die Punkte
```

Die Animation »regr_ebene« zeigt die Punktwolke, die Ebene und die Residuen.

**Offen zu SW7 bis SW9 (TODO):** Die Musterlösung zu SW7 Aufgaben 6 bis 9 verweist nur auf ein
Notebook, das nicht vorliegt; F und T der Aufgaben 6/7 sind aus der Zeichnung
abgelesen, die Würfel-Lage von Aufgabe 8 ist nachgebaut. Die Lösung zu SW7.5a
wiederholt nur die Frage. Drei Stellen der Musterlösung passen nicht zur Rechnung
und sind im Hinweis der Aufgabe vermerkt: SW7.2b (das Bild von (1, 1) ist
(√2, √2), nicht (1/√2, 1/√2)), SW7.4d (Gegenbeispiel mit det = 1 statt −1) und
SW7.5b (Vorzeichen der Translationen; die Matrix in 5c stimmt). Die Vektoren mit
Projektion 0 in SW8.2a/3a gibt die Musterlösung nicht an. Auf Folie 23 steht
kein Drehwinkel; SW7.F23 nimmt 90°. Die 3D-Szenen in manimgx stehen etwas links
im Bild (gilt auch für die älteren Vektorszenen).

## Eigenwerte, Eigenvektoren und Spektralzerlegung (SW10)

```python
e = lk.eigenwerte([[2, 1], [1, 2]])      # Folien 9/10: λ1 = 3, λ2 = 1
e.eigenwerte, e.eigenwerte_tex           # exakt; irrational als Wurzelform, z. B. 2 + \sqrt{2}
e.richtungen                             # (1, 1)ᵀ, (1, −1)ᵀ  exakt (Gauss aus (A − λi I)x = 0)
e.eigenvektoren, e.V, e.Lambda           # auf Länge 1 normiert (1/√2 als Gleitkomma), V, Λ
lk.eigenwerte(A, absteigend=False)       # Reihenfolge aufsteigend (Lösung 6)
lk.charakteristisches_polynom(A)         # det(A − λI) exakt, auch 3×3 (Laplace)
lk.eigenwert_eigenschaften(A, k=2, c=1)  # spur = Σλ, det = Πλ, A + cI, A^k, A⁻¹, Aᵀ, Dreiecksmatrix
s = lk.spektralzerlegung([[1, 3], [3, 1]])   # A = VΛVᵀ = Σ λi xi xiᵀ (Folien 19–23)
s.terme                                  # die Rang-1-Matrizen xi xiᵀ, exakt (z. B. ½·(1 1; 1 1))
lk.plot_eigen(A)                         # Einheitsquadrat → Raute, Eigengeraden, Eigenvektor-Stern
lk.plot_eigen_3d(A3)                     # Einheitskugel → Ellipsoid, Eigenvektoren als Achsen
lk.plot_spektralzerlegung(A)             # Bild von A als Summe der Rang-1-Bilder (2D und 3D)
lk.plot_projektion_reflexion((1, 3))     # Aufgaben 1 und 5: Px und Rx = (2P − I)x
```

Rationale Eigenwerte werden über rationale Nullstellen und Polynomdivision
exakt gefunden; bleibt ein quadratischer Rest, löst ihn die pq-Formel wie in
den Notizen (λ1,2 = 2 ± √(2² − 3)). Irrationale Eigenwerte stehen im Rechenweg
in Wurzelform, ihre Eigenvektoren sind numerisch (vier Stellen, mit Hinweis).
Komplexe Eigenwerte und nicht diagonalisierbare Matrizen werden gemeldet.
Das Vorzeichen der Eigenvektoren ist frei; das Kit wählt den ersten Eintrag
positiv (Lösung 4 schreibt x2 = 1/√13·(−3, 2)ᵀ, das Kit 1/√13·(3, −2)ᵀ).
Aufgaben: `loese("SW10.1")` bis `loese("SW10.6")`. Animation: Szene `eigen`
(`grafik/anim_eigen.py`, `job_from_eigen(A)`): ein Kranz von Vektoren dreht
sich unter A, nur die Eigenrichtungen bleiben und leuchten auf.

## Diagonalisierung, Spektralsatz (SW11)

```python
r = lk.positiv_definit([[1, -2], [-2, 6]])   # Aufgabe 2
r.pivots, r.oben_links_determinanten     # [1, 2], [1, 2]
r.eigenwerte, r.art                      # λ₁ + λ₂ = 7, λ₁λ₂ = 2; 'positiv definit'
r.quadratisch_ergaenzt                   # '(x₁ − 2x₂)² + 2x₂²'
r.form([-2, 1])                          # xᵀAx an einer Stelle
d = lk.diagonalisieren([[2, 1], [6, 1]]) # Aufgabe 3: λ₁ = 4, λ₂ = −1
d.V, d.Lambda, d.V_inv, d.V_normiert     # A = VΛV⁻¹, Λ = V⁻¹AV (Folie 12)
lk.diagonalisieren([[2, 1], [0, 2]]).J   # Jordan-Form, M = I (Folie 15)
lk.aehnlich(A, B)                        # B = M⁻¹AM, M = M_A M_B⁻¹ (Folien 17/18)
lk.potenz([[5, 1], [0, 4]], 3).formel    # [['5^k', '5^k − 4^k'], ['0', '4^k']] (Aufgabe 7)
lk.potenz(lk.FIBONACCI_A, 100, [1, 0])   # u₁₀₀ = [F₁₀₁, F₁₀₀], c = V⁻¹u₀ (Folien 23 bis 25)
lk.markov(lk.PAGERANK_A, [1, 0, 0, 0])   # x₂₀ und x∞ = [12, 4, 9, 6]/31 (Folien 26/27)
lk.matrixprodukt_drei_arten(A, B)        # Aufgabe 8: elementweise, zeilenweise, Rang 1
lk.plot_quadratische_form(A)             # xᵀAx = 1: Ellipse/Hyperbel mit Hauptachsen
lk.plot_quadratische_form_3d(A1, A2)     # Schüssel/Sattel; 3×3: Ellipsoid
lk.plot_potenzfolge(A, u0), lk.plot_diagonalisierung(A)   # Aᵏu₀, Basiswechsel-Gitter
```

Notation wie auf den Folien: V (Eigenvektoren als Spalten), Λ, M und J für die
Jordan-Form, Eigenwerte absteigend λ₁ ≥ λ₂. Eigenvektoren bleiben ganzzahlig
(x₁ = [1, 2]ᵀ); die normierte Form der Lösungen (1/√5·[1, 2]ᵀ) steht im Rechenweg
und in `V_normiert`. Irrationale Eigenwerte (Fibonacci) rechnet das Kit dezimal,
Aᵏ selbst bleibt exakt. Die Manim-Szene `diag` (`anim.job_from_diagonalisierung(A)`)
zeigt V⁻¹ → Λ → V am Gitter der Eigenbasis.

Polynom und Eigenwerte kommen aus `rechnen/eigen.py` (SW10), ebenso in der SVD.

**Offen (TODO):** Jordan-Blöcke grösser als 2 × 2 werden nicht berechnet. Lösung 4 nennt den
Drehwinkel −1.290 ≡ −68.162°; arctan(−4/3) ist aber −53.13° (im Rechenweg vermerkt).

## Singulärwertzerlegung (SW12)

```python
r = lk.singulaerwertzerlegung([[3, 2, 2], [2, 3, -2]])   # Folien 20 bis 24, kurz lk.svd(A)
r.U, r.S, r.V                        # A = UΣVᵀ; U m×m, Σ m×n, V n×n orthogonal
r.U_tex, r.V_tex                     # symbolisch: 1/√2, 1/√18, 2/3 wie auf Folie 23
r.eigenwerte, r.sigma, r.r           # λ = 25, 9; σ = √λ = 5, 3; Rang 2
r.summanden                          # σᵢuᵢvᵢᵀ = Avᵢvᵢᵀ, exakt rational (Folie 10)
r.approximation(1)                   # A₁ = σ₁u₁v₁ᵀ
r.teilraeume                         # Basen von C(A), N(Aᵀ), C(Aᵀ), N(A) (Aufgabe 2)
lk.bildkompression(49, 83, 10)       # (m + 1 + n)r = 1330 statt 4067, Faktor 0.327 (Folie 8)
lk.rang_k_approximation(bild, 10)    # Aₖ mit numpy, für Bilder
lk.testbild()                        # erzeugtes 49×83-Graustufenbild »A«, Rang 49
lk.plot_svd_abbildung(A)             # Folie 11: Kreis → Vᵀ → Σ → U → Ellipse
lk.plot_svd_kugel(A)                 # 3×3: Einheitskugel → Ellipsoid mit Halbachsen σᵢuᵢ
lk.plot_bildkompression()            # Folie 6: k = 5, 10, 15, 20, 25 und Original
lk.plot_singulaerwerte()             # Spektrum σᵢ und erfasster Anteil Σσᵢ²
```

Der Rechenweg folgt den Folien: AᵀA und AAᵀ, charakteristische Gleichung der
kleineren der beiden, σᵢ = √λᵢ, vᵢ aus der Koeffizientenmatrix AᵀA − λᵢI,
uᵢ = Avᵢ/σᵢ, Rest von V und U senkrecht ergänzt (Basen von N(A) und N(Aᵀ)).
Vorzeichen wie in den Lösungen: der erste Eintrag ≠ 0 von vᵢ ist positiv.
Wurzeln bleiben symbolisch; sind schon die Eigenwerte irrational (Aufgabe 4:
λ = 15 ± √221), rechnet das Kit ab dort mit Gleitkomma und sagt es. Die
Animation `anim.job_from_svd(A)` (Szene »svd«) dreht, streckt und dreht den
Einheitskreis.

**Hinweise zum Material:** Auf Folie 8 steht »statt 4101«, gemeint ist
m·n = 4067. In Lösung 3 hat die dritte Spalte von V einen Druckfehler
(−1/√3 (1, 1, 1)); richtig ist v₃ = 1/√3 (1, −1, 1). Lösung 4 hat bei u₁, u₂,
v₁, v₂ das umgekehrte Vorzeichen (ebenso richtig).

## Singulärwertzerlegung II: PCA und Pseudoinverse (SW13)

```python
X = [[0, 0], [1, 1], [1, 2], [2, 1], [2, 3], [3, 2], [3, 4], [4, 3], [4, 4], [5, 5]]   # 10 Bakterien
lk.zentrierte_datenmatrix(X)         # X = MX̃, M = I − (1/m)11ᵀ; (1/m)11ᵀX̃ enthält die Spaltenmittelwerte
lk.kovarianzmatrix(X)                # C = XᵀX/(m−1) = (5/2 13/6; 13/6 5/2), Varianzen, Kovarianz, Deutung
lk.eigenwertzerlegung_symmetrisch(C) # C = VΛVᵀ, λ = 14/3 und 1/3, v = (1, ±1)/√2
p = lk.hauptkomponentenanalyse(X)    # kurz lk.pca(X): beide Wege (Eigenwerte von C und SVD von X)
p.lam, p.V, p.sigma, p.scores        # λᵢ = σᵢ²/(m−1), Hauptachsen, σ = √42 und √3, Scores UΣ = XV
p.reduziert(1), p.anteil             # erste Hauptkomponente: 93.3 % der Varianz
lk.reduzierte_svd([[1, 1], [-1, -1]])  # kompakte SVD A = UᵣΣᵣVᵣᵀ (Folie 8), (m + n + 1)·r Werte
lk.pseudoinverse([[1], [2]])         # A⁺ = (1/5 2/5), alle vier Penrose-Bedingungen geprüft
lk.pseudoinverse_grenzwert([[1, 1], [2, 2]])   # lim (AᵀA + δ²I)⁻¹Aᵀ = (1/10)(1 2; 1 2)
lk.regression_pseudoinverse(X, y)    # b̂ = (XᵀX)⁺Xᵀy, auch bei singulärem XᵀX (Folie 21)
lk.plot_pca_zentrierung(X)           # Rohdaten, Schwerpunkt, zentrierte Daten
lk.plot_pca_hauptachsen(Xz)          # Kovarianz-Ellipse, Hauptachsen √λᵢ·vᵢ
lk.plot_pca_projektion(Xz, k=1)      # Lote auf die erste Hauptachse
lk.plot_pca_scores(Xz)               # Koordinaten im Hauptachsensystem
lk.plot_pca_iris()                   # drei Gruppen im PC1/PC2-Bild mit Scree-Plot (synthetisch)
lk.plot_pseudoinverse(A)             # Einheitskreis unter A und unter A⁺
```

PCA braucht zentrierte Daten mit den Samples in den Zeilen; `kovarianzmatrix` zentriert selbst,
sofern nicht `zentriert=True` gesetzt ist. Die Pseudoinverse rechnet exakt über
A⁺ = Σᵢ vᵢvᵢᵀAᵀ/λᵢ (vᵢvᵢᵀ = wwᵀ/q ist rational, auch wenn vᵢ = w/√q es nicht ist). Der
Iris-Datensatz der Folien liegt nicht bei; `plot_pca_iris` zeigt drei erzeugte Gruppen.
Ab sehr grossen Koeffizienten (Eigenwert-Polynom mit Zahlen über 10⁷) sucht das Kit keine
rationalen Eigenwerte mehr und rechnet in Gleitkomma.

## Genauigkeit

Gerechnet wird exakt mit Brüchen. `1/3` bleibt `1/3` und wird nie zu
`0.33333`. Das ist in der linearen Algebra kein Luxus: der Unterschied
zwischen `0` und `1e-17` entscheidet darüber, ob eine Matrix singulär ist.

Wo Wurzeln auftreten — Vektorlängen, Winkel — schaltet lialkit von selbst
auf Gleitkomma um und sagt es im Rechenweg. Geht die Wurzel auf, bleibt
sie exakt: `|(3,4)| = 5`, nicht `5.0000`.

## Die Übungsaufgaben

```python
from lialkit.exercises import liste, aufgabe, loese

liste('SW8')          # welche es gibt (SW1 bis SW13)
aufgabe('SW3.1a')     # die Angabe
loese('SW3.1a')       # durchgerechnet
```

Enthalten sind die Aufgaben der Wochen 1 bis 12, darunter SW5.1a–e und SW5.2a/b
(lineare Abbildungen). Das Blatt von SW6 ist dasselbe; es steht als
SW6.1a–e und SW6.2a/b mit denselben Daten und Lösungen noch einmal da.

Für SW7, SW8 und SW9 gibt es Übungsblätter mit Musterlösung: SW7.1a bis SW7.9,
SW8.1a bis SW8.6 und SW9.1a bis SW9.3. Der Hinweis jeder Aufgabe nennt das
Ergebnis der Musterlösung, `loese` rechnet es nach. Aufgaben, deren Teile eine
einzige Rechnung sind (SW8.4, SW8.5, SW9.3), stehen als eine Aufgabe da.

Dazu bleiben die Fragen aus den Folien: SW7.F23 (Drehung um ein Zentrum),
SW8.F14, F18, F19 (Projektion, Regression, Projektionsmatrix) und SW9.F5
(Gewichtheber, Folien 5 bis 21). Sie stehen nicht auf dem Blatt; dafür gibt es
keine Musterlösung, die Zahlen der Folien und der Nachmittags-Notizen dienen als
Kontrolle.

SW10 hat ein Blatt mit Musterlösung: SW10.1 bis SW10.6.

SW11 hat ein Blatt mit Musterlösung: SW11.1a/b, SW11.2 bis SW11.8. Dazu die
Beispiele der Folien als SW11.F9, F10, F15, F18a/b, F22, F23, F25 und F26.

SW12 hat ein Blatt mit Musterlösung: SW12.1 bis SW12.5, dazu die Folienbeispiele
SW12.F15 und SW12.F20.

SW13 hat ein Blatt ohne Musterlösung: SW13.1 bis SW13.6, dazu die Folienbeispiele SW13.F8 und
SW13.F20 und die Frage SW13.F5. Die Ergebnisse hat das Kit gerechnet (nicht gegen eine Lösung
geprüft); Wolfram|Alpha bestätigt Mittelwerte, Kovarianz, Eigenwerte und Pseudoinversen.
Hinweis: Das Blatt heisst »lial-sw-14-uebungen« (Titelblatt Semesterwoche 14), liegt aber im
Ordner »Week 13« und trägt hier darum den Schlüssel SW13.

**Eine Aufgabe ist bewusst offen gelassen:** SW3 Aufgabe 3 verlangt, dass
du den LR-Algorithmus selbst programmierst. Dafür gibt es ein Gerüst mit
Prüfstand:

```python
from lialkit.uebung import vorlage, pruefe_lr
print(vorlage())

def meine_lr(A):
    ...
    return L, R

pruefe_lr(meine_lr)
```

Der Prüfstand rechnet die Aufgaben vom Blatt und ein paar Fälle, die man
leicht übersieht — Einheitsmatrix, schon dreieckige Matrix, Null an der
Pivotstelle, singuläre Matrix.

## Das Fenster

Ordner von GitHub laden, entpacken, dann im Terminal:

```bash
cd lialkit-main                  # wie der Ordner bei dir heisst
pip install -r requirements.txt  # einmalig
python3 app/lialkit_qt.py
```

Der Ordnername ist egal. Das Fenster ist hell oder dunkel (Design siehe unten). Es startet
mit einer Übersicht (Hero-Band und Kacheln SW1–SW13); die Leiste links ist nach Wochen gruppiert:

- **SW 1–3 · Gauss & LR** — Gauss-Elimination von Hand oder Schritt für Schritt
  (mit Gauss / Gauss-Jordan, Animation, Wolfram|Alpha), drei Ebenen im Raum, LR-Zerlegung
- **SW 4 · Inverse & Determinante** — Inverse, Determinante (Fläche/Volumen, Animation bei 3×3), Rang
- **Vektoren** — Skalar-, Vektor-, Spatprodukt, Winkel, Projektion; im Raum:
  Linearkombination mit eigenen Vektoren, Gerade schneidet Ebene, dyadisches Produkt
- **Abbildungen** — Abbilden, Zusammensetzen, Ablesen, Transponierte, um ein Zentrum;
  im Raum: 3×3-Abbildungen, orthogonal (Spalten/Zeilen), Drehung um Achse, F auf dem Würfel
- **Regression & Projektion** — Regressionsgerade, Projektionsmatrix, multiple Regression;
  Projektion im Raum, Vektoren mit Projektion 0, Normalmatrix, Regressionsebene, P/Q/M
- **Eigenwerte** (SW10), **Diagonalisierung** (SW11), **SVD** (SW12), **PCA & Pseudoinverse** (SW13), **Aufgaben** aller Blätter

Partikel (Funken bei Ergebnissen, Staub beim Seitenwechsel) lassen sich unter
»Einstellungen« abschalten und ruhen bei »Bewegung reduzieren«.

Alle Seiten zeigen ihr Ergebnis als Karte mit drei Ansichten:
**Rechenweg**, **Zeichnung** und **Animation**.

**Zeichnung.** Das Bild steht im Fenster; räumliche Bilder drehst du mit
gedrückter Maustaste. Bei den Vektoren öffnet »Im Browser öffnen« dieselbe
Zeichnung mit Plotly, mit Zoom und Beschriftung beim Überfahren. Bei den
Verfahren sieht man, was die Matrix mit dem Raum macht: bei 2×2 das verzerrte
Einheitsquadrat mit der Fläche |det A|, bei 3×3 die drei Spalten samt Spat.

**Animation.** Manim rendert bei den Verfahren die Umformungen von
LR-Zerlegung, Inverse und Rang, bei den Vektoren eine räumliche Szene pro
Rechnung. Beim Vektorprodukt fährt u × v senkrecht aus der Fläche, beim
Spatprodukt füllt sich der Körper, bei der Projektion fällt das Lot. Die
Kamera dreht sich, weil man erst in der Bewegung sieht, dass etwas wirklich
senkrecht steht. Die Determinante hat keine Animation, Sarrus und Laplace
kommen ohne Zwischenmatrizen aus. Anschaulich wird sie unter »Zeichnung«.

Gerendert wird als MP4 in 720p30, 1080p60 oder 1440p60 und über
QtMultimedia abgespielt. Fehlt das, springt der Abspieler auf ein GIF mit nur
256 Farben.

**Prüfung mit Wolfram|Alpha.** Gibt es auf allen drei Seiten. Bei den
Verfahren vergleicht sie Determinante, Rang und je nach Verfahren Inverse und
Stufenform, bei den Vektoren die gewählte Verknüpfung. Bei der LR-Zerlegung
weichen beide ab: Wolfram wählt die Pivots nach Betrag, die Vorlesung nur bei
einer Null an der Pivotstelle. Beide L und R sind richtig, nur verschieden.
Die App rechnet darum `L · R = P · A` selbst exakt nach und schreibt das in
den Bericht.

Der Regler Gauss / Gauss-Jordan steht im Kopf der Gauss-Seite.

## Geprüft gegen

SW3, SW4: Die Ergebnisse sind Zahl für Zahl mit `lial-sw-04-loesungen.pdf` verglichen
worden: Determinanten und Inversen der Aufgaben 1 und 2, einschliesslich
der beiden singulären Matrizen. Die LR-Zerlegungen aus SW3 sind über
`L · R = P · A` und `A · x = b` nachgerechnet.

SW6: Folie 7 (Q = A·P mit f₁ = (3, −1)ᵀ, f₂ = (−1, 2)ᵀ) und die Musterlösung
lial-sw-06-loesungen.pdf (Aufgabe 1a, 1c, 1d). Neu hinzugekommen ist nur die
Transponierte.

SW7: Folie 5 und 6 (|(4,3)| = 5, a⁰ = (0.8, 0.6)), Folie 22 (T·R und R·T mit
den Matrizen der Folie) und Folie 25/26 (3D-Matrizen). SW8: Folie 9 mit den
Punkten (0,6), (1,0), (2,0): x̂ = (5, −3), p = (5, 2, −1), e = (1, −2, 1),
SQR = 6 und die Projektionsmatrix von Folie 19, P = ⅙·(5 2 −1; 2 2 2; −1 2 5).
Die Blätter SW7 bis SW9 Zahl für Zahl gegen lial-sw-07/08/09-loesungen.pdf
(`tests/tests_blaetter_sw7_9.py`), z. B. SW8.3a P = ⅕(5 0 0; 0 4 2; 0 2 1),
SW8.5 x̂ = (1.1, 0.6), SW9.3 b̂ = ¼(−3, 2, 6), SQR = 0.25, SQT = 2.75. Die
Folienfragen SW7.F23 und SW8.F14/F18/F19 sind gegen die Nachmittags-Notizen
geprüft (C = 5, D = −3, P = ⅙(5 2 −1; 2 2 2; −1 2 5)).

SW9: Gewichtheber-Beispiel Folien 5 bis 21: P (Folie 14, z. B. P₁₁ = 0.76946632),
ŷ und e (Folien 14 und 15), SQT = 3075.2, SQR ≈ 288.7047 und R² ≈ 0.9061 (Folie 21);
dazu die Probe, dass eine Einflussgrösse die Gerade aus SW8 ergibt.

SW10: Folien 4, 9–12 (A = (2 1; 1 2) und (1 3; 3 1), Raute Q = AP), 17 (det = −8,
spur = 2), 19–23 (V, Λ, Rang-1-Matrizen und Kontrolle) sowie alle sechs Lösungen aus
lial-sw-10-loesungen.pdf; 3×3-Fälle (2 ± √2, doppelter Eigenwert, Dreiecksmatrix)
mit Spur, Determinante und VΛVᵀ = A nachgerechnet (`tests/tests_eigen.py`).

SW11: Lösungen 1 bis 8 (ac − b² = −3; Pivots und Determinanten 1, 2;
(x₁ − 2x₂)² + 2x₂²; λ = 4, −1 mit x = [1, 2]ᵀ, [1, −3]ᵀ; λ² − 6/5λ + 1;
M = [0 1; −1 0]; Aᵏ = [5ᵏ, 5ᵏ − 4ᵏ; 0, 4ᵏ]; AB = [2 4; 4 11]), Folie 5 (λ = 8, 2),
Folie 22 (A¹⁰⁰, exakt wie Notizen S. 15), Folie 24 (F₁₀₀ ≈ 3.54 · 10²⁰), Folie 25
(c₁ = c₂ = 1/3) und Folie 27 (x₂₀ = [0.38709, 0.12903, 0.29032, 0.19355], err).
SW12: Folien 15 bis 24 (λ = 32, 18 und U = (1 0; 0 −1); Σ = (5 0 0; 0 3 0),
V mit 1/√18 und 2/3) und lial-sw-12-loesungen.pdf, Aufgaben 1 bis 5 (U, Σ, V,
Rang-1-Summen von Lösung 3, σ = 5.4650 und 0.36597 von Lösung 4), dazu Folie 8
(1330 Werte, Faktor 0.327).
SW13: Folie 8 (kompakte SVD von (1 1; −1 −1), σ = 2), Folie 20 (A⁺ = ¼(1 −1; 1 −1)) und die
Blattaufgaben: C = (5/2 13/6; 13/6 5/2), λ = 14/3, 1/3 und σ = √42, √3 (zugleich über die
Kovarianzmatrix von Wolfram|Alpha), A⁺ = (1/5 2/5) und A⁺ = (1/10)(1 2; 1 2). Eine Musterlösung
gibt es nicht (`tests/tests_pca.py`, `tests/tests_pca_plots.py`).

## Design

Alle Farben, Radien, Abstände und Schriften stehen in `design.py` (eine Stelle);
App, Zeichnungen (Matplotlib/Plotly) und Animationen (manimgx) lesen daraus. Look
nach Replicate: warmes Creme (`#f9f7f3`) mit Tinte (`#202020`), flache Farbblöcke
mit 1px-Hairlines, keine Schatten, Pillen für alles Interaktive, Karten mit 10 px
Radius. Orange `#ea2804` ist der einzige Akzent (CTA, Links, Hervorhebung), nie
Fliesstext oder grosse Fläche; Grün/Blau nur funktional. Dunkelmodus: Seite
`#000000`, Karten `#202020`, Text `#fcfcfc`.

Schriften liegen in `assets/fonts/` (SIL OFL, Lizenzen daneben): Bricolage Grotesque
700 für Überschriften, Geist 400/600 für Oberfläche und Text, JetBrains Mono für
Code. Statische TTFs, weil Matplotlib und Typst (manimgx) von variablen Fonts nur
die Standardinstanz lesen. Angemeldet werden sie mit `design.register_mpl_fonts()`
(Zeichnungen), `design.register_qt_fonts()` (App, nach `QApplication`) und in
manimgx über `Text(..., font="Geist", font_paths=[design.FONT_DIR])`. Fehlende
Glyphen (Geist hat kein Griechisch) kommen aus der nächsten Schrift der Liste.

Zeichnungen: Original einer Abbildung in Charcoal (Ash-Fläche), Bild in Orange;
sonst Orange für das Hervorgehobene, Tinte für das Übrige, Ash gestrichelt für
Hilfslinien. Animationen standardmässig auf Creme (gleiche Fläche wie App und
Zeichnungen, Tinte 15:1), im Dunkelmodus auf Schwarz mit Hero-Glow.

`grafik/particles.py` ist ein kleines Partikelsystem (reines numpy): Funken an
einer Pfeilspitze, Staub, der sich zu einer Form sammelt; mit Adapter für
Matplotlib (`zeichne_mpl`, Demo `python3 -m lialkit.grafik.particles /tmp/p.gif`)
und einer manimgx-Beispielszene (`manim_szene()`).

Quelle: getdesign.md, Replicate. Das ist eine unabhängige Analyse und Nachbildung
der Gestaltungsprinzipien, kein Produkt von und nicht verbunden mit Replicate.

## Tests

Ein Skript je Modul, Aufruf aus dem Repo-Ordner:

```bash
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python3 tests/tests_core.py
for t in tests/tests_*.py; do python3 "$t" > /dev/null || echo "FEHLER: $t"; done   # alle
```

Grundlagen: core, gauss, factor, inverse, determinant, vectors; Wochen: abbildung
(SW5), sw6, sw7, sw8, sw9, blaetter_sw7_9, eigen (SW10), diagonalisierung (SW11),
svd (SW12); dazu exercises, plots, plots_3d, anim, particles, design und app.
