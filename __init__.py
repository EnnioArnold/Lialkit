#!/usr/bin/env python3
"""
lialkit — lineare Algebra mit nachvollziehbarem Rechenweg.

Gebaut zum Modul I.BA_LIAL_MM.20 der HSLU. Alles rechnet exakt mit Brüchen
und kann jeden Schritt zeigen, so wie er in der Prüfung auf dem Papier
stünde.

Kurzübersicht
-------------

    from lialkit import *

    A = Matrix([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
    b = Vector([8, -11, -3])

    gauss(A, b)                 # Ergebnis
    gauss(A, b, weg=True)       # mit Rechenweg
    lu(A)                       # LR-Zerlegung
    inverse(A)                  # über Gauss-Jordan
    det(A)                      # Determinante
    abbilden(drehung(30), P)    # lineare Abbildung (SW 5/6), Bildpunkte Q = A·P
    skalarprodukt(u, v)         # Länge, Winkel, Projektionslänge (SW 7)
    drehung_um_zentrum(90, (2, 3))   # homogene Koordinaten (SW 7)
    regression([(0, 6), (1, 0), (2, 0)])   # Regressionsgerade (SW 8)
    plot_projektion_raum(A, b)  # b, p und e ⟂ C(A) im Raum (SW 8)
    mehrfachregression(X, y)    # mehrere Einflussgrössen, P, Q, R² (SW 9)
    eigenwerte([[2, 1], [1, 2]])          # λ1 = 3, λ2 = 1 mit Eigenvektoren (SW 10)
    spektralzerlegung([[1, 3], [3, 1]])   # A = VΛVᵀ = Σ λi xi xiᵀ (SW 10)
    hauptkomponentenanalyse(X)  # PCA: zentrieren, C, Hauptachsen, Scores (SW 13)
    pseudoinverse(A)            # Moore-Penrose A⁺ = VΣ⁺Uᵀ mit Probe (SW 13)
    positiv_definit(A)          # Pivots, Determinanten, Eigenwerte, xᵀAx (SW 11)
    diagonalisieren(A)          # A = VΛV⁻¹, sonst Jordan-Form (SW 11)
    potenz(A, 100)              # Aᵏ = VΛᵏV⁻¹, uₖ = Aᵏu₀ (SW 11)
    singulaerwertzerlegung(A)   # A = UΣVᵀ, Rang-1-Summe, Bildkompression (SW 12)

    u, v = Vector([1, 2, 3]), Vector([4, 5, 6])
    cross(u, v)
    spat(u, v, Vector([7, 8, 10]))
    plot_vectors(u, v)
    plot_gauss_ebenen(A, b)     # SW 2: drei Ebenen, Schnittpunkt/-gerade/leer
    plot_determinante(A)        # SW 4: |det A| als Spatvolumen

Jedes Ergebnis zeigt sich im Notebook von selbst. `.as_decimal()` schaltet
auf vier Stellen um, `.latex()` liefert den Rechenweg zum Einfügen in eine
Abgabe.
"""

from __future__ import annotations

from .rechnen.core import (MINUS, Matrix, Num, Operation, Vector, fmt, fmt_factor,
                   is_exact, parse_number, tex_number, triple_product)
from .rechnen.determinant import (DetResult, cofactor, det, det_laplace, det_sarrus,
                          det_triangular, minor)
from .rechnen.factor import (LUResult, LUSolveResult, back_substitution,
                     elimination_matrix, forward_substitution,
                     permutation_matrix, lu, solve_lu, swap_matrix)
from .rechnen.inverse import (InverseResult, inverse, inverse_2x2, is_invertible,
                      solve_with_inverse)
from .rechnen.render import Result, Step, show_matrix, tex_matrix, tex_vector, text_matrix
from .rechnen.vectors import (AngleResult, CrossResult, DotResult, Line, Plane,
                      SpatResult, add, angle, cauchy_schwarz, cross, dot,
                      position, projection, scale, spat, triangle_inequality)
from .rechnen.solving import GaussResult, gauss, gauss_jordan, rank, solve
from .rechnen.abbildung import (BASIS_FOLIE_6, BUCHSTABE_F_AUFGABE,
                                BUCHSTABE_F_FOLIEN, EINHEITSQUADRAT, PHI_REIHE,
                                AbbildungResult, FindeResult, LinearResult,
                                RotationsreiheResult, TransponierteResult,
                                ZusammensetzungResult,
                                abbilden, basiswechsel, drehstreckung, drehung,
                                finde_abbildung, homogen, homogen_punkte,
                                ist_linear, pruefe_linear, punkte,
                                rotationsmatrix, rotationsreihe, scherung,
                                skalierung, spiegelung_achse,
                                spiegelung_achse_weg, spiegelung_x, spiegelung_y,
                                transponierte_abbildung, verschiebung,
                                zusammensetzen)
from .rechnen.skalarprodukt import (LaengeResult, NormierenResult, OrthogonalResult,
                                    SkalarproduktResult, laenge, normieren,
                                    pruefe_orthogonal, senkrechter_vektor,
                                    skalarprodukt)
from .rechnen.homogen_3d import (ZENTRUM_FOLIE_23, abbildung_um_zentrum, drehung_3d,
                                 drehung_um_zentrum, verschiebung_3d)
from .rechnen.regression import (KleinsteQuadrateResult, ProjektionsmatrixResult,
                                 RegressionResult, kleinste_quadrate,
                                 projektionsmatrix, regression)
from .grafik.plots import (plot_line, plot_plane, plot_spat, plot_transformation,
                    plot_vectors, has_plotly)
from .grafik.plots_abbildung import (plot_abbildung, plot_basiswechsel,
                                     plot_rotationsreihe)
from .rechnen.multiple_regression import (GEWICHTHEBER_X, GEWICHTHEBER_Y,
                                          MehrfachRegressionResult, mehrfachregression,
                                          residualmatrix, zentriermatrix)
from .grafik.plots_projektion import (plot_mehrfachregression, plot_regression,
                                      plot_skalarprodukt)
from .rechnen.eigen import (CharPolyResult, EigenResult, EigenschaftenResult, SpektralResult,
                            charakteristisches_polynom, eigenwert_eigenschaften, eigenwerte,
                            spektralzerlegung)
from .grafik.plots_eigen import (plot_eigen, plot_eigen_3d, plot_projektion_reflexion,
                                 plot_spektralzerlegung)
from .rechnen.diagonalisierung import (FIBONACCI_A, PAGERANK_A, AehnlichResult,
                                       DiagonalisierungResult, MarkovResult,
                                       PositivDefinitResult, PotenzResult, aehnlich,
                                       diagonalisieren, markov, matrixprodukt_drei_arten,
                                       positiv_definit, potenz, quadratische_form)
from .grafik.plots_diagonalisierung import (plot_diagonalisierung, plot_potenzfolge,
                                            plot_quadratische_form, plot_quadratische_form_3d)
from .rechnen.svd import (KompressionResult, SVDResult, bildkompression,
                          rang_k_approximation, singulaerwertzerlegung, svd, testbild)
from .rechnen.pca import (GrenzwertResult, KovarianzResult, PCAResult, PseudoinverseResult,
                          ReduzierteSVDResult, ZentrierungResult, eigenwertzerlegung_symmetrisch,
                          hauptkomponentenanalyse, kovarianzmatrix, pca, pseudoinverse,
                          pseudoinverse_grenzwert, reduzierte_svd, regression_pseudoinverse,
                          zentrierende_matrix, zentrierte_datenmatrix)
from .grafik.plots_pca import (plot_pca_hauptachsen, plot_pca_iris, plot_pca_projektion,
                               plot_pca_scores, plot_pca_zentrierung, plot_pseudoinverse)
from .grafik.plots_svd import (plot_bildkompression, plot_singulaerwerte, plot_svd_abbildung,
                               plot_svd_kugel)
from .grafik.plots_3d import (plot_abbildung_3d, plot_determinante, plot_gauss_ebenen,
                              plot_gerade_ebene, plot_inverse, plot_kreuzprodukt,
                              plot_linearkombination, plot_lr)

# Übungsblätter SW7 bis SW9
from .rechnen.skalarprodukt import DyadischResult, dyadisches_produkt
from .rechnen.homogen_3d import (BUCHSTABE_F_SW7, WuerfelResult, abbilden_3d,
                                 drehung_achse, f_wuerfel)
from .rechnen.regression import NormalmatrixResult, normalmatrix, senkrecht_zu_spaltenraum
from .rechnen.multiple_regression import pruefe_pqm
from .grafik.plots_raum import (WUERFEL, plot_f_wuerfel, plot_homogen_3d,
                                plot_projektion_raum, plot_regressionsebene)

# Die Module liegen in Unterordnern; die alten Namen (lialkit.core, lialkit.anim,
# lialkit.exercises, …) bleiben als Alias erhalten, damit Notebooks weiter laufen.
import importlib as _il, sys as _sys
for _alias, _real in (("core", "rechnen.core"), ("render", "rechnen.render"),
                      ("determinant", "rechnen.determinant"), ("factor", "rechnen.factor"),
                      ("inverse", "rechnen.inverse"), ("solving", "rechnen.solving"),
                      ("vectors", "rechnen.vectors"), ("plots", "grafik.plots"),
                      ("anim", "grafik.anim"),
                      ("abbildung", "rechnen.abbildung"),
                      ("skalarprodukt", "rechnen.skalarprodukt"),
                      ("homogen_3d", "rechnen.homogen_3d"),
                      ("regression", "rechnen.regression"),
                      ("multiple_regression", "rechnen.multiple_regression"),
                      ("diagonalisierung", "rechnen.diagonalisierung"),
                      ("plots_diagonalisierung", "grafik.plots_diagonalisierung"),
                      ("plots_projektion", "grafik.plots_projektion"),
                      ("eigen", "rechnen.eigen"), ("plots_eigen", "grafik.plots_eigen"),
                      ("plots_svd", "grafik.plots_svd"),
                      ("plots_raum", "grafik.plots_raum"),
                      ("plots_abbildung", "grafik.plots_abbildung"),
                      ("plots_3d", "grafik.plots_3d"), ("exercises", "aufgaben.exercises"),
                      ("uebung", "aufgaben.uebung")):
    _m = _il.import_module(f"{__name__}.{_real}")
    _sys.modules[f"{__name__}.{_alias}"] = _m
    globals().setdefault(_alias, _m)   # `inverse` bleibt die Funktion, nicht das Modul
del _il, _sys, _alias, _real, _m

__version__ = "0.1.0"

__all__ = [
    # Grundlagen
    "Matrix", "Vector", "Operation", "Num", "MINUS",
    "parse_number", "fmt", "fmt_factor", "tex_number", "is_exact",
    # Gauss
    "gauss", "gauss_jordan", "solve", "rank", "GaussResult",
    # Zerlegung
    "lu", "solve_lu", "elimination_matrix", "permutation_matrix",
    "swap_matrix", "forward_substitution", "back_substitution",
    "LUResult", "LUSolveResult",
    # Inverse
    "inverse", "inverse_2x2", "is_invertible", "solve_with_inverse",
    "InverseResult",
    # Determinante
    "det", "det_sarrus", "det_laplace", "det_triangular", "minor", "cofactor",
    "DetResult",
    # Vektoren
    "dot", "cross", "spat", "angle", "projection", "triple_product",
    "add", "position", "scale",
    "triangle_inequality", "cauchy_schwarz", "Line", "Plane",
    "DotResult", "CrossResult", "SpatResult", "AngleResult",
    # Lineare Abbildungen (SW 5/6)
    "skalierung", "drehung", "rotationsmatrix", "drehstreckung", "scherung",
    "spiegelung_x", "spiegelung_y", "spiegelung_achse", "spiegelung_achse_weg",
    "homogen", "verschiebung", "homogen_punkte", "punkte",
    "abbilden", "basiswechsel", "zusammensetzen",
    "pruefe_linear", "ist_linear", "finde_abbildung", "rotationsreihe",
    "AbbildungResult", "ZusammensetzungResult", "LinearResult", "FindeResult",
    "RotationsreiheResult", "transponierte_abbildung", "TransponierteResult",
    "BUCHSTABE_F_FOLIEN", "BUCHSTABE_F_AUFGABE", "EINHEITSQUADRAT",
    "BASIS_FOLIE_6", "PHI_REIHE",
    # Skalarprodukt, orthogonale Abbildungen, homogene Koordinaten (SW 7)
    "laenge", "normieren", "senkrechter_vektor", "skalarprodukt",
    "pruefe_orthogonal", "drehung_3d", "verschiebung_3d", "drehung_um_zentrum",
    "abbildung_um_zentrum",
    "LaengeResult", "NormierenResult", "SkalarproduktResult", "OrthogonalResult",
    "ZENTRUM_FOLIE_23",
    # Lineare Regression und Projektion (SW 8)
    "regression", "kleinste_quadrate", "projektionsmatrix",
    "RegressionResult", "KleinsteQuadrateResult", "ProjektionsmatrixResult",
    # Multiple lineare Regression (SW 9)
    "mehrfachregression", "residualmatrix", "zentriermatrix", "MehrfachRegressionResult",
    "GEWICHTHEBER_X", "GEWICHTHEBER_Y",
    # Eigenwerte, Eigenvektoren, Spektralzerlegung (SW 10)
    "eigenwerte", "charakteristisches_polynom", "eigenwert_eigenschaften", "spektralzerlegung",
    "EigenResult", "CharPolyResult", "EigenschaftenResult", "SpektralResult",
    "plot_eigen", "plot_eigen_3d", "plot_spektralzerlegung", "plot_projektion_reflexion",
    # Diagonalisierung, Spektralsatz (SW 11)
    "positiv_definit", "quadratische_form", "diagonalisieren", "aehnlich", "potenz", "markov",
    "matrixprodukt_drei_arten", "PositivDefinitResult", "DiagonalisierungResult",
    "AehnlichResult", "PotenzResult", "MarkovResult", "FIBONACCI_A", "PAGERANK_A",
    "plot_quadratische_form", "plot_quadratische_form_3d", "plot_potenzfolge",
    "plot_diagonalisierung",
    # Singulärwertzerlegung (SW 12)
    "singulaerwertzerlegung", "svd", "bildkompression", "rang_k_approximation", "testbild",
    "SVDResult", "KompressionResult",
    "plot_svd_abbildung", "plot_svd_kugel", "plot_bildkompression", "plot_singulaerwerte",
    # Singulärwertzerlegung II, PCA, Pseudoinverse (SW 13)
    "zentrierende_matrix", "zentrierte_datenmatrix", "kovarianzmatrix", "hauptkomponentenanalyse",
    "pca", "reduzierte_svd", "pseudoinverse", "pseudoinverse_grenzwert", "regression_pseudoinverse",
    "eigenwertzerlegung_symmetrisch", "ZentrierungResult", "KovarianzResult", "PCAResult",
    "ReduzierteSVDResult", "PseudoinverseResult", "GrenzwertResult",
    "plot_pca_zentrierung", "plot_pca_hauptachsen", "plot_pca_projektion", "plot_pca_scores",
    "plot_pca_iris", "plot_pseudoinverse",
    # Zeichnen
    "plot_mehrfachregression", "plot_skalarprodukt", "plot_regression", "plot_abbildung", "plot_basiswechsel", "plot_rotationsreihe",
    "plot_vectors", "plot_spat", "plot_line", "plot_plane",
    "plot_transformation", "has_plotly",
    # Zeichnen SW 1–6 (flach und räumlich)
    "plot_gauss_ebenen", "plot_gerade_ebene", "plot_linearkombination", "plot_kreuzprodukt",
    "plot_determinante", "plot_lr", "plot_inverse", "plot_abbildung_3d",
    # Übungsblätter SW7 bis SW9
    "dyadisches_produkt", "DyadischResult", "drehung_achse", "abbilden_3d", "f_wuerfel",
    "WuerfelResult", "BUCHSTABE_F_SW7", "normalmatrix", "NormalmatrixResult",
    "senkrecht_zu_spaltenraum", "pruefe_pqm", "WUERFEL",
    "plot_homogen_3d", "plot_f_wuerfel", "plot_projektion_raum", "plot_regressionsebene",
    # Darstellung
    "Result", "Step", "show_matrix", "tex_matrix", "tex_vector", "text_matrix",
]


def info() -> str:
    """Was dieses Paket kann und was es braucht."""
    lines = [
        f"lialkit {__version__} — lineare Algebra mit Rechenweg",
        "",
        "Verfahren:",
        "  gauss, gauss_jordan, solve, rank",
        "  lu (LR-Zerlegung, auch P·A = L·R), solve_lu",
        "  inverse (Gauss-Jordan), inverse_2x2, is_invertible",
        "  det (auto), det_sarrus, det_laplace, det_triangular",
        "  dot, cross, spat, angle, projection",
        "  triangle_inequality, cauchy_schwarz",
        "  abbilden, basiswechsel, zusammensetzen (SW 5: lineare Abbildungen)",
        "  skalierung, drehung, drehstreckung, scherung, spiegelung_x/_y/_achse",
        "  homogen, verschiebung, pruefe_linear, finde_abbildung, rotationsreihe",
        "  transponierte_abbildung (SW 6: was A^T mit denselben Punkten macht)",
        "  skalarprodukt, laenge, normieren, senkrechter_vektor (SW 7)",
        "  pruefe_orthogonal, drehung_um_zentrum, drehung_3d, verschiebung_3d (SW 7)",
        "  drehung_achse, f_wuerfel, abbilden_3d (Blatt SW 7)",
        "  regression, kleinste_quadrate, projektionsmatrix (SW 8: Regression, Projektion)",
        "  dyadisches_produkt, senkrecht_zu_spaltenraum (Aᵀb = 0), normalmatrix (Blatt SW 8)",
        "  mehrfachregression, zentriermatrix, residualmatrix, pruefe_pqm (SW 9: multiple Regression, R²)",
        "  eigenwerte, charakteristisches_polynom, eigenwert_eigenschaften (SW 10)",
        "  spektralzerlegung (SW 10: A = VΛVᵀ = Σ λi xi xiᵀ)",
        "  positiv_definit, quadratische_form, diagonalisieren, aehnlich, potenz, markov,",
        "  matrixprodukt_drei_arten (SW 11: Diagonalisierung, Jordan-Form, Aᵏ, Markov)",
        "  singulaerwertzerlegung (svd), bildkompression, rang_k_approximation (SW 12: SVD)",
        "  zentrierte_datenmatrix, kovarianzmatrix, hauptkomponentenanalyse (pca), reduzierte_svd,",
        "  pseudoinverse, pseudoinverse_grenzwert, regression_pseudoinverse (SW 13: PCA, A⁺)",
        "",
        "Zeichnen:",
        "  plot_vectors, plot_spat, plot_line, plot_plane, plot_transformation",
        "  plot_gauss_ebenen, plot_gerade_ebene, plot_linearkombination, plot_kreuzprodukt",
        "  plot_determinante, plot_lr, plot_inverse, plot_abbildung_3d (SW 1–6, 2D/3D)",
        "  plot_abbildung, plot_basiswechsel, plot_rotationsreihe (SW 5/6)",
        "  plot_skalarprodukt, plot_homogen_3d, plot_f_wuerfel (SW 7)",
        "  plot_regression, plot_projektion_raum (SW 8)",
        "  plot_mehrfachregression, plot_regressionsebene (SW 9)",
        "  plot_eigen, plot_eigen_3d, plot_spektralzerlegung, plot_projektion_reflexion (SW 10)",
        "  plot_quadratische_form(_3d), plot_potenzfolge, plot_diagonalisierung (SW 11)",
        "  plot_svd_abbildung, plot_svd_kugel, plot_bildkompression, plot_singulaerwerte (SW 12)",
        "  plot_pca_zentrierung, plot_pca_hauptachsen, plot_pca_projektion, plot_pca_scores,",
        "  plot_pca_iris, plot_pseudoinverse (SW 13)",
        f"  Plotly für Räumliches: {'vorhanden' if has_plotly() else 'fehlt'}",
        "",
        "Jedes Ergebnis kennt .as_decimal(), .as_exact(), .latex() und .show().",
    ]
    return "\n".join(lines)
