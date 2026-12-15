#!/usr/bin/env python3
"""Aufträge der neuen Szenen (anim_luecken) und jede Rechner-Rechnung mit Film:
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python3 tests/tests_anim_luecken.py [--render]"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "app")); sys.path.insert(0, os.path.join(here, "..", ".."))
from lialkit.app.seiten import rechnungen as R
from lialkit.grafik import anim
from lialkit.grafik.anim_luecken import job_kompression, job_markov, job_norm, job_produkt3
from lialkit.rechnen.core import Matrix

# Jede Rechnung auf den Rechner-Seiten hat jetzt einen Film; mit den Vorgaben entsteht ein Auftrag.
alle = [r for v in vars(R).values() if isinstance(v, list) for r in v if isinstance(r, R.Rechnung)]
ohne = [r.name for r in alle if r.anim is None]
assert not ohne, ohne
render = "--render" in sys.argv
for r in alle:
    job = r.anim({f.key: f.default for f in r.felder}, "low")
    assert not isinstance(job, str), (r.name, job)
    assert job.scene in anim.SCENE_NAMES, r.name
    assert anim.AnimationJob.from_json(job.to_json()).scene == job.scene
    if render:
        job.fmt = "mp4"
        assert anim.render(job).exists(), r.name

# Einzelne Aufträge
assert job_norm([3, 4]).vectors == [[3.0, 4.0]] and job_norm([3, 4], True).targets == [1]
for bad in (lambda: job_norm([0, 0], True), lambda: job_norm([1, 2, 3]),
            lambda: job_kompression(4, 5, [9]), lambda: job_produkt3(Matrix([[1, 2]]), Matrix([[1, 2]]))):
    try:
        bad()
    except ValueError:
        pass
    else:
        raise AssertionError("ValueError erwartet")
assert job_kompression(49, 83, [5, 10, 0, 100]).targets == [49, 83, 5, 10]
P = job_produkt3(Matrix([[1, 2], [3, 4]]), Matrix([[5, 6], [7, 8]]))
assert P.frames[2] == [["19", "22"], ["43", "50"]]
M = job_markov([[0, 1], [1, 0]], [[1, 0], [0, 1]] * 10, [0.5, 0.5])
assert len(M.vectors) == 14 and M.vectors[-1] == [0.5, 0.5]
print(f"alle Tests bestanden ({len(alle)} Rechnungen mit Film)")
