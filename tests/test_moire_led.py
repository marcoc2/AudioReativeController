"""moire_led_arc: two LED lattices whose ratio is the interval between two voices."""
import numpy as np
import pytest

from core.shadertoy import load

W, H = 320, 180
KNOBS = ("u_p0", "u_p1", "u_l0", "u_l1", "u_since", "u_tension", "u_kick", "u_root", "u_fly", "u_video")


def _toy():
    try:
        from core.shadertoy import Shadertoy
        return Shadertoy(load("shaders/shadertoy/moire_led_arc.glsl")["image"], W, H, extra=KNOBS)
    except Exception as e:                      # only a missing GPU is a skip; bad GLSL must fail
        if "context" in str(e).lower() or "moderngl" in str(e).lower():
            pytest.skip("no GPU/moderngl context available")
        raise


def _diff(a, b):
    return np.abs(a.astype(int) - b).mean()


def test_voices_light_their_lattices_and_the_interval_shapes_the_moire():
    toy = _toy()
    calm = toy.render(2.0)
    fifth = toy.render(2.0, u_p0=60.0, u_p1=67.0, u_l0=1.0, u_l1=1.0)
    second = toy.render(2.0, u_p0=60.0, u_p1=61.0, u_l0=1.0, u_l1=1.0)
    assert calm.std() > 2                       # the dim lattices are there even in silence
    assert fifth.mean() > calm.mean() + 3       # sounding voices light their lattices
    assert _diff(fifth, second) > 2             # another interval, another moire


def test_a_consonance_holds_still_and_a_dissonance_beats():
    toy = _toy()
    lit = dict(u_l0=1.0, u_l1=1.0, u_p0=60.0)
    unison_0 = toy.render(2.0, u_p1=60.0, u_since=0.0, **lit)
    unison_1 = toy.render(2.0, u_p1=60.0, u_since=1.0, **lit)
    second_0 = toy.render(2.0, u_p1=61.0, u_since=0.0, **lit)
    second_1 = toy.render(2.0, u_p1=61.0, u_since=1.0, **lit)
    assert _diff(unison_0, unison_1) < 0.01     # a unison does not beat: time since the note changes nothing
    assert _diff(second_0, second_1) > 1        # a minor second's fringes slide
    tense_1 = toy.render(2.0, u_p1=60.0, u_since=1.0, u_tension=1.0, **lit)
    assert _diff(unison_0, tense_1) > 1         # a tense chord detunes even a unison into beating


def test_the_kick_sends_light_and_the_flight_moves():
    toy = _toy()
    lit = dict(u_l0=1.0, u_l1=1.0, u_p0=60.0, u_p1=64.0)
    base = toy.render(2.0, **lit)
    kicked = toy.render(2.0, u_kick=0.6, **lit)
    later = toy.render(2.5, **lit)
    assert kicked.mean() > base.mean() + 0.5    # the light ring
    assert _diff(base, later) > 1               # the camera keeps flying
