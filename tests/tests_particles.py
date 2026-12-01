#!/usr/bin/env python3
"""
Tests für grafik/particles.py: Funken verglühen, Staub sammelt sich, Matplotlib-Adapter.
Start: python3 tests/tests_particles.py
"""
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))   # Elternordner des Pakets lialkit

import numpy as np  # noqa: E402

from lialkit import design as D  # noqa: E402
from lialkit.grafik.particles import Partikel, entlang, zeichne_mpl  # noqa: E402


def test_funken_verglühen():
    p = Partikel(seed=0)
    p.funken((1, 1), richtung=(1, 0), n=20)
    assert len(p) == 20 and np.allclose(p.pos, 1)
    p.schritt(0.1)
    assert np.all(p.pos[:, 0] < 1.0 + 0.5)          # sprühen nach hinten (gegen +x) …
    assert np.mean(p.vel[:, 0]) < 0
    a0 = p.rgba()[:, 3].mean()
    p.schritt(0.1)
    assert p.rgba()[:, 3].mean() < a0              # … und werden blasser
    for _ in range(20):
        p.schritt(0.1)
    assert len(p) == 0                              # nach max. 0.9 s alle weg


def test_farben_aus_tokens():
    p = Partikel(seed=1)
    p.funken((0, 0), n=50)
    erlaubt = {D.PRIMARY, D.HERO_GLOW, D.HERO_PINK}
    hexe = {"#%02x%02x%02x" % tuple(round(255 * c) for c in rgb) for rgb in p.rgb}
    assert hexe <= erlaubt


def test_staub_sammelt_sich():
    ziele = entlang([(0, 0), (1, 0), (1, 1)], 30)
    assert ziele.shape == (30, 2) and np.allclose(ziele[0], 0) and np.allclose(ziele[-1], 1)
    p = Partikel(seed=2)
    p.staub(ziele, bereich=4)
    assert not p.gesammelt()
    for _ in range(150):
        p.schritt(1 / 30)
    assert len(p) == 30 and p.gesammelt()          # Staub lebt weiter und liegt auf der Form


def test_3d():
    p = Partikel(dim=3, seed=3)
    p.funken((0, 0, 0), richtung=(0, 0, 1), n=5)
    p.schritt(0.05, schwerkraft=(0, 0, -9.8))
    assert p.pos.shape == (5, 3)


def test_mpl_adapter():
    import matplotlib.pyplot as plt
    p = Partikel(seed=4)
    fig, ax = plt.subplots()
    art = zeichne_mpl(ax, p)                        # leer geht
    p.funken((0, 0), n=8)
    art2 = zeichne_mpl(ax, p, art)
    assert art2 is art and len(art[1].get_offsets()) == 8
    plt.close(fig)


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
