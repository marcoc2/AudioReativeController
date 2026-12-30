"""The lotus (shaders/shadertoy/lotus_arc): rings that are born, remember what was played, and hold from every side."""
import numpy as np
import pytest

pytest.importorskip("moderngl")

from core.shadertoy import BUFFERS, load, uniforms_of  # noqa: E402
from core.video.layers import pack_chord  # noqa: E402
from tests.test_shadertoy import _toy  # noqa: E402

PATH = "shaders/shadertoy/lotus_arc"
CALM = dict(u_bar=20.6, u_chord=pack_chord([49, 52, 56]), u_key=1.0, u_play=0.6, u_level=0.2)


def _grow(bars, size=(120, 200), camera=None, **kw):
    """The picture after the flower was drawn at each of ``bars``; a knob may be a function of the bar."""
    knobs = {u["name"]: u["default"] for u in uniforms_of(PATH)}
    assert set(kw) <= set(knobs)
    sh = load(PATH)
    view = {} if camera is None else dict(zip(("u_eye_x", "u_eye_y", "u_eye_z", "u_to_x", "u_to_y", "u_to_z", "u_focal"), [*camera, 0, 0, 0, 2.0]), u_flown=1.0)
    toy = _toy(sh["image"], size=size, extra=(*knobs, *view), common=sh["common"], channels=sh["channels"], buffers={b: sh.get(b) for b in BUFFERS})
    for i, bar in enumerate(bars):
        now = {k: v(bar) if callable(v) else v for k, v in {**knobs, **CALM, **kw}.items()}
        img = toy.render(i / 30, 1 / 30, **{**now, "u_bar": bar}, **view)
    return img.astype(int)


diff = lambda a, b: np.abs(a - b).mean()                                  # noqa: E731


def test_every_knob_says_what_it_does():
    assert all(u["about"] for u in uniforms_of(PATH))


def test_it_opens_without_a_jump():
    # as a ring is born, on the beat, nothing jumps
    assert diff(_grow([20.0, 20.4999], u_play=0.6), _grow([20.0, 20.4999, 20.5001], u_play=0.6)) < 3
    assert diff(_grow([20.1]), _grow([20.35])) > 8
    # a crash lets rings out from where the flower is
    before = _grow([20.6], u_rush_n=1.0, u_rush_t=9.0)
    assert diff(before, _grow([20.6], u_rush_n=2.0, u_rush_t=0.0)) < 1
    assert diff(before, _grow([20.6], u_rush_n=2.0, u_rush_t=0.25)) > 8


def test_it_starts_from_a_spark():
    rim = lambda img: np.concatenate([img[:20], img[-20:]]).mean()        # noqa: E731
    assert rim(_grow([20.1], u_begin=1.0)) < 25 < rim(_grow([20.1], u_begin=0.0))
    bars = np.arange(20.1, 25.1, 0.125)
    assert rim(_grow(bars, u_begin=1.0)) > 25                             # and has filled the picture five bars later


def test_a_ring_keeps_the_drum_and_the_chord_it_was_born_with():
    bars = np.arange(20.02, 23.0, 0.05)
    still = _grow(bars, u_begin=1.0)
    first = lambda t: (lambda b: t if b < 20.2 else 9.0)                  # noqa: E731
    kick, snare = (_grow(bars, u_begin=1.0, **{k: first(0.02)}) for k in ("u_kick_t", "u_snare_t"))
    assert diff(snare, still) > 1.0 and diff(snare, kick) > 1.0
    # a hit a hair before the beat belongs to the ring that comes with the beat, not to the one before it
    early = _grow([20.02, 20.24, 20.26, *bars[bars > 20.3]], u_begin=1.0, u_snare_t=lambda b: 0.0 if 20.23 < b < 20.25 else 0.02 if 20.25 < b < 20.3 else 9.0)
    late = _grow([20.02, 20.24, 20.26, *bars[bars > 20.3]], u_begin=1.0, u_snare_t=lambda b: 0.02 if 20.25 < b < 20.3 else 9.0)
    assert diff(early, late) == 0
    other = _grow(bars, u_begin=1.0, u_chord=lambda b: pack_chord([50, 54, 57]) if b < 21 else CALM["u_chord"])
    assert diff(other, still) > 3


@pytest.mark.parametrize("hit", [dict(u_snare_t=0.3), dict(u_hat_t=0.0), dict(u_level=0.9), dict(u_open=1.0)])
def test_the_band_moves_it(hit):
    assert (np.abs(_grow([20.6], camera=(1.0, 0.5, 1.8), **hit) - _grow([20.6], camera=(1.0, 0.5, 1.8))).max(axis=2) > 20).mean() > 0.003


@pytest.mark.parametrize("eye", [(-1.7, -0.5, 1.95), (1.0, 1.45, 1.9), (0.0, 0.0, 0.3)])
def test_it_has_no_hole_from_any_side(eye):
    # every ray meets a petal: as many rings and steps as one likes draw the same picture
    code = load(PATH)["b"]
    assert "i < 17" in code and "j < 7" in code
    sh, got = load(PATH), []
    knobs = {u["name"]: u["default"] for u in uniforms_of(PATH)}
    view = dict(zip(("u_eye_x", "u_eye_y", "u_eye_z", "u_to_x", "u_to_y", "u_to_z", "u_focal"), [*eye, 0, 0, 0, 2.1]), u_flown=1.0)
    for swap in (code, code.replace("i < 17", "i < 40").replace("j < 7", "j < 24").replace("floor(now - log(", "4.0 + floor(now - log(")):
        toy = _toy(sh["image"], size=(120, 200), extra=(*knobs, *view), common=sh["common"], channels=sh["channels"], buffers={"a": sh["a"], "b": swap})
        got.append(toy.render(0.0, 1 / 30, **{**knobs, **CALM, "u_open": 0.3}, **view).astype(int))
    assert diff(*got) < 0.6
