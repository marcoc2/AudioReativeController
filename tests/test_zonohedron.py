"""The zonohedron (shaders/shadertoy/zonohedron_arc): a crystal in a shell of glass slabs, and what the song does to it."""
import numpy as np
import pytest

pytest.importorskip("moderngl")

from core.shadertoy import load, uniforms_of  # noqa: E402
from tests.test_shadertoy import _toy  # noqa: E402

PATH = "shaders/shadertoy/zonohedron_arc.glsl"
W, H = 320, 400


@pytest.fixture(scope="module")
def play():
    knobs = {u["name"]: u["default"] for u in uniforms_of(PATH)}
    sh = load(PATH)
    toy = _toy(sh["image"], size=(W, H), common=sh.get("common", ""), channels=sh["channels"], extra=tuple(knobs))

    def one(**kw):
        assert set(kw) <= set(knobs)
        return toy.render(0.0, 1 / 30, **{**knobs, **kw})[..., :3].astype(float).copy()
    return one


diff = lambda a, b: np.abs(a - b).mean()                                  # noqa: E731
glass = lambda f: f.max(-1) > 40                                          # noqa: E731


def test_black_room_and_bright_glass(play):
    f = play()
    assert f[H // 2 - 4:H // 2 + 4, :].max() > 200
    wide = play(u_zoom=0.5)
    assert wide[:20].max() < 30 and wide[-20:].max() < 30 and wide[:20].min() > 2      # nearly black, no lamp in sight


def test_one_turn_in_four_bars_without_a_seam(play):
    a = play(u_bar=20.0)
    assert diff(a, play(u_bar=24.0)) < 0.5
    assert all(diff(a, play(u_bar=b)) > 15 for b in (21.0, 22.0, 23.0))


def test_it_turns_smoothly(play):
    steps = [diff(play(u_bar=b), play(u_bar=b + 0.01)) for b in np.arange(20.0, 24.0, 0.25)]
    assert min(steps) > 0.5 and max(steps) < 6 * np.median(steps)


@pytest.mark.parametrize("knob", [dict(u_kick_t=0.06), dict(u_crash_t=0.3), dict(u_open=0.3)])
def test_the_shell_opens(play, knob):
    def spread(f):
        y, x = np.nonzero(glass(f)); return np.hypot(y - H / 2, x - W / 2).mean()
    assert spread(play(u_zoom=0.5, **knob)) > 1.02 * spread(play(u_zoom=0.5))


def test_kick_and_crash_settle_back(play):
    a = play()
    for knob, early, late in (("u_kick_t", 0.06, 1.2), ("u_crash_t", 0.3, 6.0)):       # glass magnifies: a hair's breadth still shows a little
        assert diff(a, play(**{knob: late})) < 0.12 * diff(a, play(**{knob: early}))


@pytest.mark.parametrize("knob", [dict(u_snare_t=0.0), dict(u_hat_t=0.0), dict(u_level=1.0)])
def test_the_light_answers(play, knob):
    assert play(**knob).mean() > play(u_level=0.5 if "u_level" not in knob else 0.0).mean() + 0.8


def test_colours_come_from_the_glass(play):
    sat = lambda f: (f.max(-1) - f.min(-1)).mean()                        # noqa: E731
    assert sat(play(u_rainbow=2.0)) > 1.15 * sat(play(u_rainbow=0.0))
    assert sat(play(u_tint=1.0)) > 2 * sat(play())


def test_no_broken_points(play):
    for b in (20.3, 21.7, 23.1):
        f = play(u_bar=b)
        assert np.isfinite(f).all()
