"""The bloom garden (shaders/shadertoy/bloom_garden_arc): a drawing that stands still, under a film that sets out from its middle."""
import numpy as np
import pytest

pytest.importorskip("moderngl")

from core.shadertoy import BUFFERS, load, uniforms_of  # noqa: E402
from core.video.layers import pack_chord  # noqa: E402
from tests.test_shadertoy import _toy  # noqa: E402

PATH = "shaders/shadertoy/bloom_garden_arc"
W, H = 270, 480
ONE, OTHER = pack_chord([49, 53, 56]), pack_chord([55, 59, 62])
QUIET = {"u_level": 0.4, "u_play": 0.0, "u_low": 0.4}


def _grow(bars, size=(W, H), **kw):
    """The picture after each of ``bars`` was drawn; a knob may be a function of the bar."""
    knobs = {u["name"]: u["default"] for u in uniforms_of(PATH)}
    assert set(kw) <= set(knobs)
    sh = load(PATH)
    toy = _toy(sh["image"], size=size, extra=tuple(knobs), common=sh["common"], channels=sh["channels"], buffers={b: sh.get(b) for b in BUFFERS})
    for i, bar in enumerate(bars):
        img = toy.render(i / 30, 1 / 30, **{**knobs, **QUIET, "u_key": 1.0, "u_chord": ONE, **{k: v(bar) if callable(v) else v for k, v in kw.items()}, "u_bar": bar})
    return img.astype(int)


diff = lambda a, b: np.abs(a - b).mean()                                  # noqa: E731
at = lambda bar: [bar - 1 / 64, bar]                                      # noqa: E731
BARS = np.arange(64.0, 65.2, 1 / 32)
hit = lambda when: lambda b: (b - when) * 1.89 if b >= when else 9.0       # noqa: E731


def _parts(img):
    """The picture's middle, and its top and bottom."""
    return img[H // 2 - 40:H // 2 + 40, W // 2 - 40:W // 2 + 40], np.concatenate([img[:40], img[-40:]])


def test_every_knob_says_what_it_does():
    assert all(u["about"] for u in uniforms_of(PATH))


def test_the_flowers_are_mirrored_and_repeat():
    img = _grow(at(65.0), u_fringe=0.0, u_memory=0.0)
    assert diff(img, img[:, ::-1]) < 3
    step = 120                                                            # two flowers side by side: 0.4444 of the width
    assert diff(img[:, step:], img[:, :-step]) < 4 and diff(img[:, step // 2:], img[:, :-(step // 2)]) > 14


def test_the_film_goes_from_black_to_ivory_to_blue_to_black_and_comes_round():
    dark, ivory, blue, cream, out = (_grow(at(b)).mean((0, 1)) for b in (64.0, 65.4, 66.1, 67.1, 68.6))
    assert dark.mean() < 45 and out.mean() < 45 and ivory.mean() > 150
    assert blue[2] > 1.25 * blue[0] and cream[0] > 1.1 * cream[2]
    assert diff(_grow(at(65.0), u_form=0.0), _grow(at(73.0), u_form=0.0)) < 1


def test_the_middle_plays_it_first():
    middle, ends = _parts(_grow(at(64.6)))
    assert middle.mean() > 1.5 * ends.mean()
    a, b = _parts(_grow(at(64.6), u_memory=0.0))
    assert a.mean() < 1.4 * b.mean()


def test_a_chord_sets_out_from_the_middle():
    was = _grow(BARS, u_span=1.0)
    just = _grow(BARS, u_span=1.0, u_chord=lambda b: ONE if b < 64.95 else OTHER)
    middle, ends = zip(_parts(was), _parts(just))
    assert diff(*middle) > 2 and diff(*ends) < 1


def test_the_dots_are_drawn_out_later_on():
    assert diff(_grow(at(66.0)), _grow(at(66.0), u_form=0.0)) < 1 and diff(_grow(at(74.0)), _grow(at(74.0), u_form=0.0)) > 8


def test_what_the_band_plays_can_be_seen():
    still = _grow(at(66.7))
    for kw in (dict(u_kick_t=0.02), dict(u_snare_t=0.02), dict(u_hat_t=0.0), dict(u_play=1.0), dict(u_low=1.0), dict(u_level=1.0), dict(u_crash_t=0.2)):
        assert np.abs(_grow(at(66.7), **kw) - still).max() > 25, kw


def test_a_draft_looks_like_the_full_size():
    a, b = _grow(at(65.0), size=(270, 480)), _grow(at(65.0), size=(1080, 1920))
    assert a.mean() == pytest.approx(b.mean(), rel=0.2)
