"""metaballs_arc: one drop per sounding pitch class, on the circle of fifths."""
import numpy as np
import pytest
from scipy import ndimage

from core.shadertoy import load

W, H = 320, 180
KNOBS = tuple(f"u_n{i}" for i in range(12)) + (
    "u_tension", "u_mode", "u_fifths", "u_key", "u_squeeze", "u_kick", "u_snare", "u_seed", "u_orbit", "u_video")
REST = {k: 0.0 for k in KNOBS} | {"u_mode": 1.0}


@pytest.fixture(scope="module")
def render():
    try:
        from core.shadertoy import Shadertoy
        toy = Shadertoy(load("shaders/shadertoy/metaballs_arc.glsl")["image"], W, H, extra=KNOBS)
    except Exception as e:                      # only a missing GPU is a skip; bad GLSL must fail
        if "context" in str(e).lower() or "moderngl" in str(e).lower():
            pytest.skip("no GPU/moderngl context available")
        raise
    # every knob every time: the shader keeps a uniform's last value
    return lambda *pcs, **kw: toy.render(2.0, **(REST | {f"u_n{p}": 1.0 for p in pcs} | kw))


def _masses(img):
    """How many separate blobs of liquid the frame shows: the coloured parts (the studio
    behind is grey, and it moves with the camera, which aims at the mass)."""
    rgb = img.astype(int)
    mask = (rgb.max(axis=2) - rgb.min(axis=2)) > 40
    labels, n = ndimage.label(ndimage.binary_opening(mask, iterations=1))
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    return int((sizes > 150).sum())


def test_related_notes_melt_and_distant_ones_stay_apart(render):
    assert _masses(render()) == 0                              # silence: no liquid
    assert _masses(render(0, 7)) == 1                  # a fifth: one drop
    assert _masses(render(0, 6, u_fifths=3.0)) == 2    # a tritone, seen from the side: two
    side = {"u_fifths": 3.0}                                  # E beside C and G, not in front of them
    assert _masses(render(0, 4, 7, **side)) == 1       # a major triad hangs together
    assert _masses(render(0, 4, 7, u_tension=1.0, **side)) == 2   # a tense chord thins it apart


def test_a_silent_note_has_no_drop(render):
    empty = render()
    assert np.abs(render(u_n0=0.0).astype(int) - empty).max() == 0
    assert np.abs(render(0).astype(int) - empty).mean() > 2


def test_mode_kick_and_snare_change_the_liquid(render):
    major = render(0, 4, 7)
    diff = lambda a: np.abs(a.astype(int) - major).mean()
    assert diff(render(0, 4, 7, u_mode=0.0)) > 1.5            # dark oil in minor
    assert diff(render(0, 4, 7, u_kick=0.6)) > 1              # swell and ripple
    assert diff(render(0, 4, 7, u_snare=0.4, u_seed=0.3)) > 0.3   # droplets thrown off
