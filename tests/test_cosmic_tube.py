"""The cosmic tube (shaders/shadertoy/cosmic_tube_arc): a flight without a seam, and each stretch keeps its chord."""
import numpy as np
import pytest

pytest.importorskip("moderngl")

from core.shadertoy import BUFFERS, load, uniforms_of  # noqa: E402
from core.video.layers import pack_chord  # noqa: E402
from tests.test_shadertoy import _toy  # noqa: E402

PATH = "shaders/shadertoy/cosmic_tube_arc"
W, H = 180, 320
ONE, OTHER = pack_chord([49, 52, 56]), pack_chord([55, 59, 62])


def _fly(bars, size=(W, H), **kw):
    """The picture after each of ``bars`` was drawn; a knob may be a function of the bar."""
    knobs = {u["name"]: u["default"] for u in uniforms_of(PATH)}
    assert set(kw) <= set(knobs)
    sh = load(PATH)
    toy = _toy(sh["image"], size=size, extra=tuple(knobs), common=sh["common"], channels=sh["channels"], buffers={b: sh.get(b) for b in BUFFERS})
    for i, bar in enumerate(bars):
        img = toy.render(i / 30, 1 / 30, **{**knobs, "u_key": 1.0, "u_chord": ONE, **{k: v(bar) if callable(v) else v for k, v in kw.items()}, "u_bar": bar})
    return img.astype(int)


diff = lambda a, b: np.abs(a - b).mean()                                  # noqa: E731


def test_every_knob_says_what_it_does():
    assert all(u["about"] for u in uniforms_of(PATH))


def test_the_flight_has_no_seam():
    for bar in (20.0, 20.5, 21.0, 22.0, 512.0):                           # where a crown, a row of mandalas and the count of rows end
        assert diff(_fly([bar - 1e-4]), _fly([bar + 1e-4])) < 2, bar
    assert diff(_fly([20.3]), _fly([20.4])) > 8


def test_the_tube_winds():
    straight = _fly([20.6], u_bend=0.0)
    assert diff(straight, _fly([20.6])) > 8


def test_a_stretch_keeps_the_chord_it_came_in_sight_with():
    bars = np.arange(20.05, 21.6, 0.1)
    same, was = _fly(bars), _fly(bars, u_chord=lambda b: OTHER if b < 21 else ONE)
    assert diff(same, was) > 3                                            # what was first seen in the other chord is still so
    bars = np.arange(20.05, 25.0, 0.1)
    same, was = _fly(bars), _fly(bars, u_chord=lambda b: OTHER if b < 21 else ONE)
    assert diff(same, was) < 1                                            # and is gone once it was flown past


def test_what_the_band_plays_can_be_seen():
    still = _fly([20.6], u_play=0.0, u_level=0.0)
    for kw in (dict(u_kick_t=0.1), dict(u_snare_t=0.0), dict(u_hat_t=0.0), dict(u_play=1.0), dict(u_low=1.0), dict(u_level=1.0), dict(u_crash_t=0.0)):
        assert np.abs(_fly([20.6], **{"u_play": 0.0, "u_level": 0.0, **kw}) - still).max() > 35, kw


def test_a_crash_hurls_one_ahead_without_a_jump():
    a = _fly([20.6], u_rush_n=1.0, u_rush_t=9.0)
    assert diff(a, _fly([20.6], u_rush_n=2.0, u_rush_t=0.0)) < 1
    assert diff(a, _fly([20.6], u_rush_n=2.0, u_rush_t=0.2)) > 8


def test_a_draft_looks_like_the_full_size():
    a, b = _fly([20.6]), _fly([20.6], size=(540, 960))
    assert a.mean() == pytest.approx(b.mean(), rel=0.12)
