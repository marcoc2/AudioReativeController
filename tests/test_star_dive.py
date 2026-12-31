"""The star dive (shaders/shadertoy/star_dive_arc): rings of stars that grow for ever, and what the song does to them."""
import numpy as np
import pytest

pytest.importorskip("moderngl")

from core.shadertoy import BUFFERS, load, uniforms_of  # noqa: E402
from core.video.layers import pack_chord  # noqa: E402
from tests.test_shadertoy import _toy  # noqa: E402

PATH = "shaders/shadertoy/star_dive_arc"
W, H = 270, 480
ONE, OTHER = pack_chord([49, 53, 56]), pack_chord([55, 59, 62])
STILL = {"u_drift": 0.0, "u_kick": 0.0, "u_key": 1.0, "u_chord": ONE}


def _play(bars, size=(W, H), **kw):
    """The picture after each of ``bars`` was drawn; a knob may be a function of the bar."""
    knobs = {u["name"]: u["default"] for u in uniforms_of(PATH)}
    assert set(kw) <= set(knobs)
    sh = load(PATH)
    toy = _toy(sh["image"], size=size, extra=tuple(knobs), common=sh["common"], channels=sh["channels"], buffers={b: sh.get(b) for b in BUFFERS})
    for i, bar in enumerate(bars):
        img = toy.render(i / 30, 1 / 30, **{**knobs, **STILL, **{k: v(bar) if callable(v) else v for k, v in kw.items()}, "u_bar": bar})
    return img.astype(int)


diff = lambda a, b: np.abs(a - b).mean()                                  # noqa: E731
at = lambda bar: [bar - 1 / 64, bar]                                      # noqa: E731
since = lambda when: lambda b: (b - when) * 1.89 if b >= when else 9.0     # noqa: E731
colour = lambda img: (img.max(2) - img.min(2)).mean()                     # noqa: E731


def _parts(img):
    """The picture's middle, and its top and bottom."""
    return img[H // 2 - 40:H // 2 + 40, W // 2 - 40:W // 2 + 40], np.concatenate([img[:40], img[-40:]])


def test_every_knob_says_what_it_does():
    assert all(u["about"] for u in uniforms_of(PATH))


def test_the_fall_comes_round():
    """Twelve rings on, the same fillings in the same colours; one ring on, others."""
    img = _play(at(40.0), u_play=0.0)
    ring = _play(at(40.25), u_play=0.0)
    assert diff(img, ring) > 25
    assert diff(img, _play(at(43.0), u_play=0.0)) < 6                     # the running light is elsewhere


def test_it_opens_from_a_point_to_outlines_to_grey_to_colour():
    shots = {b: _play(at(b), u_from=20.0) for b in (20.0, 20.12, 20.5, 20.9, 21.9)}
    assert shots[20.0].mean() < 0.5 and shots[20.12].mean() < 3 and shots[20.12][H // 2, W // 2].min() > 150
    outer = _parts(shots[20.5])[1]
    assert outer.max() > 200 and outer.mean() < 60 and colour(shots[20.5]) < 4
    assert shots[20.9].mean() > 1.5 * shots[20.5].mean() and colour(shots[20.9]) < 4
    assert colour(shots[21.9]) > 60


def test_a_crash_takes_the_colour_and_it_comes_back_from_the_middle():
    assert colour(_play(at(30.0), u_crash_t=0.0)) < 4
    middle, ends = _parts(_play(at(30.0), u_crash_t=0.95))
    assert colour(middle) > 50 and colour(ends) < 10


def test_a_snare_turns_the_stars_from_the_middle_outwards():
    n = lambda when: lambda b: 1.0 if b < when else 2.0                   # noqa: E731
    def shot(b, when=30.0):                                              # noqa: E306
        bars = np.arange(29.5, b + 1e-6, 1 / 32)
        return _play(bars, u_snare_n=n(when), u_snare_t=since(when))
    early = [diff(x, y) for x, y in zip(_parts(shot(30.25)), _parts(shot(30.25, 99.0)))]
    late = [diff(x, y) for x, y in zip(_parts(shot(31.0)), _parts(shot(31.0, 99.0)))]
    assert early[0] > 15 and early[1] < 6
    assert late[1] > 15


def test_a_new_chord_colours_the_rings_born_since():
    song = lambda b: ONE if b < 30.0 else OTHER                           # noqa: E731
    bars = np.arange(26.0, 31.8, 1 / 32)                                  # a ring born at 30 is 45 pixels wide by now
    (m0, e0), (m1, e1) = _parts(_play(bars)), _parts(_play(bars, u_chord=song))
    assert diff(m0, m1) > 8 and diff(e0, e1) < 1.5


def test_the_guitar_turns_the_whirls_and_the_camera_wanders():
    bars = np.arange(29.0, 30.0, 1 / 32)
    assert diff(_play(bars, u_play=0.0), _play(bars, u_play=1.0)) > 3
    assert diff(_play(at(30.0)), _play(at(30.0), u_drift=1.0)) > 20
