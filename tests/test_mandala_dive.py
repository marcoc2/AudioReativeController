"""The mandala dive (shaders/shadertoy/mandala_dive_arc): it falls for ever without a seam, and each world keeps its chord."""
import numpy as np
import pytest

pytest.importorskip("moderngl")

from core.shadertoy import BUFFERS, load, uniforms_of  # noqa: E402
from core.video.layers import pack_chord  # noqa: E402
from tests.test_shadertoy import _toy  # noqa: E402

PATH = "shaders/shadertoy/mandala_dive_arc"
W, H = 180, 320
ONE, OTHER = pack_chord([49, 52, 56]), pack_chord([55, 59, 62])


def _fall(bars, size=(W, H), **kw):
    """The picture after each of ``bars`` was drawn; a knob may be a function of the bar."""
    knobs = {u["name"]: u["default"] for u in uniforms_of(PATH)}
    assert set(kw) <= set(knobs)
    sh = load(PATH)
    toy = _toy(sh["image"], size=size, extra=tuple(knobs), common=sh["common"], channels=sh["channels"], buffers={b: sh.get(b) for b in BUFFERS})
    for i, bar in enumerate(bars):
        img = toy.render(i / 30, 1 / 30, **{**knobs, "u_key": 1.0, "u_chord": ONE, **{k: v(bar) if callable(v) else v for k, v in kw.items()}, "u_bar": bar})
    return img.astype(int)


diff = lambda a, b: np.abs(a - b).mean()                                  # noqa: E731
Y, X = np.mgrid[:H, :W]


def _end(bar):
    """Where on the picture the fall ends: (across, down)."""
    return W / 2 + 0.26 * np.sin(bar * 0.83) * W / 2, H / 2 - 0.30 * np.sin(bar * 0.59 + 1.0) * W / 2


def test_every_knob_says_what_it_does():
    assert all(u["about"] for u in uniforms_of(PATH))


def test_a_door_is_passed_without_a_seam():
    for bar in (20.0, 21.0, 22.0, 23.0, 24.0):
        assert diff(_fall([bar - 1e-4]), _fall([bar + 1e-4])) < 2, bar
    assert diff(_fall([20.3]), _fall([20.4])) > 8


def test_it_goes_in():
    # what is round the end of the fall is larger a tenth of a bar later: as much larger as it should be
    import cv2
    a, b = (_fall([bar], size=(W, H)).astype(np.uint8) for bar in (20.40, 20.45))
    (ax, ay), (bx, by) = _end(20.40), _end(20.45)
    def off(zoom):
        m = np.float32([[zoom, 0, bx - zoom * ax], [0, zoom, by - zoom * ay]])
        return np.abs(cv2.warpAffine(a, m, (W, H)).astype(int) - b)[60:260, 20:160].mean()
    grown = 0.30 ** -0.05
    assert off(grown) < 0.8 * off(1.0) and off(grown) < 0.7 * off(1 / grown)


def test_a_world_brings_the_chord_it_came_in_sight_with():
    bars = np.arange(20.05, 22.3, 0.1)
    same = _fall(bars)
    was = _fall(bars, u_chord=lambda b: OTHER if b < 21 else ONE)          # the worlds first seen before bar 21 were heard in another chord
    ex, ey = _end(bars[-1])
    r = np.hypot(X - ex, Y - ey)
    outer, inner = np.abs(same - was).mean(2)[r > 110].mean(), np.abs(same - was).mean(2)[r < 9].mean()
    assert outer > 8 and inner < 2


def test_what_the_band_plays_can_be_seen():
    still = _fall([20.6], u_play=0.0)
    for kw in (dict(u_kick_t=0.1), dict(u_snare_t=0.0), dict(u_hat_t=0.0), dict(u_play=1.0), dict(u_low=1.0), dict(u_level=1.0), dict(u_crash_t=0.0)):
        assert np.abs(_fall([20.6], **{"u_play": 0.0, **kw}) - still).max() > 35, kw
    ex, ey = _end(20.6)
    d, r = np.abs(_fall([20.6], u_play=0.0, u_level=1.0) - still).mean(2), np.hypot(X - ex, Y - ey)
    assert d[r < 10].mean() > 4 * d[r > 80].mean()                        # the voice is the light at the end


def test_a_crash_is_a_door_more_without_a_jump():
    a = _fall([20.6], u_rush_n=1.0, u_rush_t=9.0)
    assert diff(a, _fall([20.6], u_rush_n=2.0, u_rush_t=0.0)) < 1
    assert diff(a, _fall([20.6], u_rush_n=2.0, u_rush_t=0.2)) > 8


def test_a_draft_looks_like_the_full_size():
    a, b = _fall([20.6]), _fall([20.6], size=(540, 960))
    assert a.mean() == pytest.approx(b.mean(), rel=0.12)


def test_the_lotus_has_the_same_petals():
    assert "petals.glsl" in open("shaders/shadertoy/lotus_arc/buffer_b.glsl", encoding="utf8").read()
    assert "petals.glsl" in open(f"{PATH}/buffer_b.glsl", encoding="utf8").read()


def test_the_colours_keep_to_their_part_of_the_wheel():
    def green(**kw):                              # how much of the picture's light is greener than it is anything else
        out = 0.0
        for note in range(48, 60):
            img = _fall([20.6], u_chord=pack_chord([note, note + 4, note + 7]), **kw).astype(float)
            out += np.clip(img[..., 1] - np.maximum(img[..., 0], img[..., 2]), 0, None).sum() / img.sum()
        return out
    assert green() < 0.25 * green(u_span=1.0)
