"""The pin tunnel (shaders/shadertoy/pin_tunnel_arc): out of one mouth, past us and into the other, and what the song does to it."""
import numpy as np
import pytest

pytest.importorskip("moderngl")
cv2 = pytest.importorskip("cv2")

from core.shadertoy import BUFFERS, load, uniforms_of  # noqa: E402
from core.video.layers import pack_chord  # noqa: E402
from tests.test_shadertoy import _toy  # noqa: E402

PATH = "shaders/shadertoy/pin_tunnel_arc"
W, H = 480, 270
ONE, OTHER = pack_chord([49, 53, 56]), pack_chord([55, 59, 62])
STILL = {"u_key": 1.0, "u_chord": ONE}


def _play(bars, size=(W, H), every=False, **kw):
    """The picture after ``bars`` were drawn, or all of them; a knob may be a function of the bar."""
    knobs = {u["name"]: u["default"] for u in uniforms_of(PATH)}
    assert set(kw) <= set(knobs)
    sh = load(PATH)
    toy = _toy(sh["image"], size=size, extra=tuple(knobs), common=sh["common"], channels=sh["channels"], buffers={b: sh.get(b) for b in BUFFERS})
    out = []
    for i, bar in enumerate(bars):
        img = toy.render(i / 30, 1 / 30, **{**knobs, **STILL, **{k: v(bar) if callable(v) else v for k, v in kw.items()}, "u_bar": bar})
        out.append(img[..., :3].astype(int).copy())
    return out if every else out[-1]


diff = lambda a, b: np.abs(a - b).mean()                                  # noqa: E731
at = lambda bar: [bar - 1 / 64, bar]                                      # noqa: E731
colour = lambda img: (img.max(2) - img.min(2)).mean()                     # noqa: E731


def _drift(a, b, x, y, n=64):
    """How far a patch of the picture went from a to b, in points."""
    g = [cv2.cvtColor(i.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)[y:y + n, x:x + n] for i in (a, b)]
    return cv2.phaseCorrelate(g[0], g[1], cv2.createHanningWindow((n, n), cv2.CV_32F))[0]


def test_every_knob_says_what_it_does():
    assert all(u["about"] for u in uniforms_of(PATH))


def test_the_wall_comes_round():
    here = _play(at(20.3))
    assert diff(here, _play(at(24.3))) < 1.0 < 20 < diff(here, _play(at(22.3)))
    assert diff(_play(at(20.3), u_turn=2.0), _play(at(22.3), u_turn=2.0)) < 1.0


def test_it_comes_out_of_one_mouth_and_goes_into_the_other():
    a, b = _play([20.3, 20.303], size=(960, 540), every=True)
    assert _drift(a, b, 60, 238)[0] < -0.4                                # on the left away from the mouth, towards us
    assert _drift(a, b, 448, 238)[0] > 0.4                                # past us, from left to right
    assert _drift(a, b, 836, 238)[0] < -0.4                               # on the right back into the picture
    a, b = _play([20.3, 20.303], size=(540, 960), every=True, u_roll=0.25)
    assert _drift(a, b, 238, 448)[1] > 0.4                                # upright: from top to bottom


def test_a_chord_comes_in_through_the_first_mouth():
    bars = np.arange(20.0, 21.2, 1 / 32)
    same, new = _play(bars), _play(bars, u_chord=lambda b: OTHER if b > 20.4 else ONE)
    d = np.abs(same - new).mean((0, 2))
    assert d[:W // 4].mean() > 8 and d[-W // 6:].mean() < 1


def test_the_drums():
    calm = _play(at(20.3))
    kick = _play(at(20.3), u_kick_t=0.0)
    assert kick.mean() > 1.15 * calm.mean() and diff(calm, _play(at(20.3), u_kick_t=0.0, u_kick=0.0)) < 0.01
    d = [np.abs(_play(at(20.3), u_snare_t=t) - calm).mean((0, 2)) for t in (0.10, 0.45)]     # a ring runs through
    assert d[0][:W // 2].sum() > 3 * d[0][W // 2:].sum() and d[1][W // 2:].sum() > 3 * d[1][:W // 2].sum()
    assert diff(calm, _play(at(20.3), u_hat_t=0.0)) > 0.3


def test_a_crash_takes_the_colour_and_it_comes_back_through_the_tunnel():
    assert colour(_play(at(20.3), u_crash_t=0.0)) < 6
    half = _play(at(20.3), u_crash_t=0.7)
    assert colour(half[:, :W // 3]) > 60 and colour(half[:, -W // 3:]) < 6
