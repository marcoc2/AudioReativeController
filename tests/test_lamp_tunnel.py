"""The lamp tunnel (shaders/shadertoy/lamp_tunnel_arc): rings of lamps in a tube of mirrors."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from core.shadertoy import load, uniforms_of  # noqa: E402
from test_shadertoy import _toy  # noqa: E402

PATH = "shaders/shadertoy/lamp_tunnel_arc.glsl"
KNOBS = {u["name"]: u["default"] for u in uniforms_of(PATH)}
SIZE = (360, 640)


@pytest.fixture(scope="module")
def play():
    sh = load(PATH)
    toys = {}

    def one(size=SIZE, **knobs):
        if size not in toys:
            toys[size] = _toy(sh["image"], size=size, extra=tuple(KNOBS), channels=sh["channels"])
        return toys[size].render(0.0, 1 / 60, **{**KNOBS, "u_fine": 3, **knobs})[..., :3].astype(float).copy()
    return one


def diff(a, b):
    return float(np.abs(a - b).mean())


def test_black_with_pure_colours(play):
    im = play()
    assert np.median(im.max(-1)) < 45
    bright = im[im.max(-1) > 180]
    assert len(bright) > 500 and np.median(bright.max(-1) - bright.min(-1)) > 130


def test_the_same_on_all_sides(play):
    im = play()
    assert diff(im, im[::-1]) < 1.5 and diff(im, im[:, ::-1]) < 1.5


def test_two_rings_in_a_bar_without_a_seam(play):
    assert diff(play(u_bar=20.0), play(u_bar=21.0)) < 0.5                       # every other ring is turned: two make a round
    assert diff(play(u_bar=20.0), play(u_bar=20.5)) > 5.0
    assert diff(play(u_bar=200.0 - 1e-3), play(u_bar=200.0)) < 3.0


def test_kick_and_snare_light_different_rings(play):
    a, kick, snare = play(), play(u_kick_t=0.02), play(u_snare_t=0.02)
    k, s = (kick - a).sum(-1).clip(0), (snare - a).sum(-1).clip(0)
    assert k.mean() > 5 and s.mean() > 5
    assert (k * s).sum() / np.sqrt((k * k).sum() * (s * s).sum()) < 0.45


def test_a_hat_lights_the_reflections_only(play):
    a, hat = play(), play(u_hat_t=0.01)
    lamps = a.max(-1) > 215
    assert diff(a, hat) > 1.0 and np.abs(a - hat)[lamps].mean() < np.abs(a - hat)[~lamps].max() * 0.3


def test_hits_fade(play):
    for knob in ("u_kick_t", "u_snare_t", "u_hat_t", "u_crash_t"):
        assert diff(play(), play(**{knob: 4.0})) < 0.3, knob


def test_a_crash_comes_out_of_the_depth(play):
    a = play(u_mirror=0.0)                                                      # the lamps alone: a reflection is further off
    y, x = np.mgrid[:SIZE[1], :SIZE[0]]
    r = np.hypot(x - SIZE[0] / 2, y - SIZE[1] / 2)
    where = []
    for t in (0.25, 0.9):
        d = (play(u_crash_t=t, u_mirror=0.0) - a).sum(-1).clip(0)
        where.append((d * r).sum() / d.sum())
    assert where[1] > 1.5 * where[0], where


def test_bass_voice_guitar_and_chord(play):
    a = play(u_low=0.0, u_level=0.0)
    assert (play(u_low=1.0, u_level=0.0) > 90).mean() > 1.1 * (a > 90).mean()
    assert play(u_low=0.0, u_level=1.0).mean() > 1.1 * a.mean()
    assert diff(play(), play(u_play=1.0)) > 0.3
    assert diff(play(), play(u_chord=60.0, u_key=0.0)) == 0.0 and diff(play(), play(u_chord=67.0, u_key=0.0)) > 2.0


def test_steady_from_frame_to_frame(play):
    """What is far off is finer than a point: it must not glitter."""
    step = 1 / 113.4
    f = [play(u_bar=20.3 + k * step, u_fine=4)[290:350, 150:210] for k in range(3)]
    assert np.abs(f[1] - (f[0] + f[2]) / 2).mean() < 25


@pytest.mark.parametrize("size", [(640, 360), (360, 360)])
def test_other_shapes(play, size):
    im = play(size=size)
    assert im[:, :40].max() > 120 and im[:, -40:].max() > 120
