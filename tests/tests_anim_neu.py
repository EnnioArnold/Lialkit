#!/usr/bin/env python3
"""
Tests für die neuen Szenen (Linearkombination, Raum, Positiv definit, Regression,
Spiegel, Potenz): Aufträge, Registrierung, Verdrahtung in rechnungen.py und ein
echter Renderlauf je Szene (mp4 existiert, über 10 kB).
Start: QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python3 tests/tests_anim_neu.py
"""
import os
import sys
import tempfile
from pathlib import Path

_here = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))   # Elternordner des Pakets lialkit
sys.path.insert(0, os.path.join(os.path.dirname(_here), "app"))   # lialkit_qt (importiert von rechner.py)

from lialkit.grafik import anim  # noqa: E402
from lialkit.grafik.anim_linkomb import job_from_linearkombination  # noqa: E402
from lialkit.grafik.anim_posdef import job_posdef  # noqa: E402
from lialkit.grafik.anim_potenz import job_potenz  # noqa: E402
from lialkit.grafik.anim_raum import (job_abbildung_3d, job_drehachse,  # noqa: E402
                                      job_gerade_ebene)
from lialkit.grafik.anim_regression import job_regression  # noqa: E402
from lialkit.grafik.anim_spiegel import job_spiegel  # noqa: E402


def alle_jobs():
    return {
        "linkomb": job_from_linearkombination([(4, 1), (1, 2), (-1, 3)], [3, -2, 1], ["a", "b", "c"]),
        "linkomb_3d": job_from_linearkombination([(1, 0, 0), (0, 1, 0), (1, 1, 1)], [3, 2, 1]),
        "abbild_3d": job_abbildung_3d([[1, 1, 0], [0, 1, 0], [0, 0, 2]]),
        "drehachse": job_drehachse((1, 1, 1), 120),
        "gerade_ebene": job_gerade_ebene((1, 1, 7), (2, 3, 4), (1, 2, 4), (1, 0, 1), (0, 1, -2)),
        "posdef": job_posdef([[1, -2], [-2, 6]]),
        "regr_gerade": job_regression([(0, 6), (1, 0), (2, 0)]),
        "spiegel": job_spiegel((1, 1), [(1, 3)], True),
        "potenz": job_potenz([[1, 2], [1, 0]], (1, 0), 4),
    }


def test_scenes_registered():
    for key, job in alle_jobs().items():
        assert job.scene == key
        assert key in anim.SCENE_NAMES and key in anim._BUILDERS and anim._ERWARTET[key] > 0
        assert callable(getattr(anim, anim._BUILDERS[key]))


def test_jobs_roundtrip():
    for job in alle_jobs().values():
        again = anim.AnimationJob.from_json(job.to_json())
        assert again.scene == job.scene and again.vectors == job.vectors and again.matrix == job.matrix


def test_validation():
    for fn, args in ((job_posdef, ([[1, 2], [3, 4]],)),                  # nicht symmetrisch
                     (job_posdef, ([[1, 0, 0], [0, 1, 0], [0, 0, 1]],)),  # 3×3
                     (job_from_linearkombination, ([(1, 2)], [1, 2])),     # λ-Zahl passt nicht
                     (job_from_linearkombination, ([(1, 2, 3, 4)], [1])),  # 4-dim
                     (job_regression, ([(1, 1), (1, 2)],)),                # gleiches t
                     (job_abbildung_3d, ([[1, 0], [0, 1]],)),
                     (job_drehachse, ((0, 0, 0), 90)),
                     (job_spiegel, ((0, 0), [(1, 1)])),
                     (job_potenz, ([[1, 0], [0, 1]], (1, 0), 0))):
        try:
            fn(*args)
        except ValueError:
            continue
        raise AssertionError(f"{fn.__name__}{args} hätte ValueError werfen müssen")


def test_gerade_ebene_schnittpunkt():
    job = job_gerade_ebene((1, 1, 7), (2, 3, 4), (1, 2, 4), (1, 0, 1), (0, 1, -2))
    assert len(job.vectors) == 6                       # Schnittpunkt S dabei
    S = job.vectors[5]
    # S liegt auf g: S = p + λu
    lam = (S[0] - 1) / 2
    assert abs(S[1] - (1 + 3 * lam)) < 1e-9 and abs(S[2] - (7 + 4 * lam)) < 1e-9
    parallel = job_gerade_ebene((0, 0, 5), (1, 0, 0), (0, 0, 0), (1, 0, 0), (0, 1, 0))
    assert len(parallel.vectors) == 5                  # kein Schnittpunkt


def test_rechnungen_haben_animation():
    try:
        import PySide6  # noqa: F401
    except ImportError:
        print("übersprungen: PySide6 fehlt")
        return
    from seiten import rechnungen as R
    mit = {"Linearkombination", "Vektorprodukt im Raum", "Gerade schneidet Ebene", "Dyadisches Produkt",
           "Abbildung im Raum", "Orthogonal prüfen", "Drehung um Achse", "Projektion und Reflexion",
           "Spektralzerlegung", "Positiv definit", "Potenzen", "Projektion im Raum"}
    gefunden = set()
    for liste in (R.VEKTOREN_RAUM, R.ABBILDUNGEN_RAUM, R.PROJEKTION_RAUM, R.EIGEN, R.DIAGONALISIERUNG):
        for r in liste:
            if r.name in mit:
                assert r.anim is not None, r.name
                werte = {f.key: f.default for f in r.felder}
                job = r.anim(werte, "low")
                assert isinstance(job, anim.AnimationJob), (r.name, job)
                gefunden.add(r.name)
    assert gefunden == mit, mit - gefunden


def test_render_alle_neuen_szenen():
    ok, why = anim.manim_available()
    if not ok:
        print("übersprungen:", why)
        return
    with tempfile.TemporaryDirectory() as tmp:
        titel = anim._demo_job("full")                     # Matrixszene mit Rahmen-Titel
        titel.title, titel.fmt = "LR-Zerlegung", "mp4"
        jobs = {**alle_jobs(), "full_titel": titel}
        for key, job in jobs.items():
            video = anim.render(job, out_dir=Path(tmp) / key)
            assert Path(video).exists() and Path(video).stat().st_size > 10_000, key


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                import traceback
                fails += 1
                print("FAIL", name, repr(e))
                traceback.print_exc()
    print("alle Tests bestanden" if not fails else f"{fails} Test(s) fehlgeschlagen")
    sys.exit(1 if fails else 0)
