"""The crystal heaven (shaders/shadertoy/crystal_heaven_arc): the flight, the gates, the sun, and what the music moves."""
import numpy as np
import pytest

pytest.importorskip("moderngl")

from core.shadertoy import BUFFERS, load, uniforms_of  # noqa: E402
from core.video.layers import pack_chord  # noqa: E402
from tests.test_shadertoy import _toy  # noqa: E402

PATH = "shaders/shadertoy/crystal_heaven_arc"
SIZE = (180, 320)
OPEN = dict(u_bar=20.6, u_last=5.0)                   # past the last gate: dunes, clouds and the sun


def _see(size=SIZE, camera=None, time=3.0, **kw):
    knobs = {u["name"]: u["default"] for u in uniforms_of(PATH)}
    assert set(kw) <= set(knobs)
    sh = load(PATH)
    view = {} if camera is None else dict(zip(("u_eye_x", "u_eye_y", "u_eye_z", "u_to_x", "u_to_y", "u_to_z", "u_focal"), camera), u_flown=1.0)
    toy = _toy(sh["image"], size=size, extra=(*knobs, *view), common=sh["common"], channels=sh["channels"], buffers={b: sh.get(b) for b in BUFFERS})
    return toy.render(time, 1 / 30, **{**knobs, "u_chord": pack_chord([49, 52, 56]), "u_key": 1.0, **kw}, **view).astype(int)


diff = lambda a, b: np.abs(a - b).mean()                                  # noqa: E731
ground, above = (lambda img: img[210:]), (lambda img: img[:180])          # noqa: E731


def test_every_knob_says_what_it_does():
    assert all(u["about"] for u in uniforms_of(PATH))


def test_it_flies_without_a_jump():
    for bar in (20.0, 21.0, 22.0):                    # on a bar, and where the next gate begins to rise
        assert diff(_see(u_bar=bar - 1e-4), _see(u_bar=bar + 1e-4)) < 3
    assert diff(_see(u_bar=20.6), _see(u_bar=20.7)) > 5


def test_the_nave_ends_where_it_is_told():
    gate = dict(u_bar=18.6)                           # a gate stands at bar 20, right ahead
    assert diff(above(_see(**gate)), above(_see(u_last=4.0, **gate))) > 12
    assert diff(_see(**OPEN), _see(u_bar=20.6, u_last=4.0)) < 1


def test_the_voice_is_the_sun():
    quiet, loud = _see(u_level=0.0, **OPEN), _see(u_level=1.0, **OPEN)
    assert above(loud).mean() > above(quiet).mean() + 3
    away = (0, 2, 0, 0, 1, -9, 1.2)                   # with one's back to it there are no rays
    assert diff(_see(u_snare_t=0.0, camera=away, **OPEN), _see(camera=away, **OPEN)) < 0.5


def test_a_snare_deals_the_rays_and_leaves_the_ground():
    a, b = _see(**OPEN), _see(u_snare_t=0.02, **OPEN)
    assert diff(above(a), above(b)) > 4 * diff(a[280:], b[280:]) and diff(above(a), above(b)) > 3


def test_a_crystal_before_the_sun_hides_its_rays():
    cam = lambda z: (-6.0, 1.6, z, -6.0 - 0.9, 1.6 + 4.95, z + 9.0, 1.2)          # noqa: E731  behind a trunk, looking at the sun
    hit = lambda **kw: diff(above(_see(u_bar=19.6, u_snare_t=0.02, **kw)), above(_see(u_bar=19.6, **kw)))      # noqa: E731
    assert hit(camera=cam(2.0)) < 0.7 * hit(camera=cam(2.0), u_last=4.0)


def test_a_kick_runs_over_the_dunes_to_the_horizon():
    still = _see(**OPEN)
    def where(t):
        d = np.abs(_see(u_kick_t=t, **OPEN) - still)[200:].mean((1, 2))
        return (d * np.arange(len(d))).sum() / max(d.sum(), 1e-6), d.sum()
    (near, strong), (far, _), gone = where(0.08), where(0.4), where(6.0)
    assert strong > 60 and near > far + 15 and gone[1] < 0.05 * strong


def test_the_chord_colours_the_crystal_and_the_flakes():
    root = lambda n: _see(u_bar=19.0, u_chord=pack_chord([n, n + 3, n + 7]))      # noqa: E731
    assert diff(root(49), root(55)) > 2
    assert diff(_see(u_bar=19.0, u_chord=pack_chord([49, 52, 56])), _see(u_bar=19.0, u_chord=pack_chord([49, 54, 56]))) > 0.1


def test_hats_guitar_bass_and_crash_can_be_seen():
    for kw in (dict(u_hat_t=0.0), dict(u_play=1.0), dict(u_swell=1.0), dict(u_crash_t=0.0), dict(u_sparkle=0.0)):
        assert np.abs(_see(u_bar=19.0, **kw) - _see(u_bar=19.0)).max() > 40, kw


def test_a_draft_looks_like_the_full_size():
    a, b = _see(u_bar=19.0), _see(size=(540, 960), u_bar=19.0)
    for part in (slice(0, 1), slice(1, 2), slice(2, 3)):
        rows = lambda img: img[part.start * len(img) // 3:part.stop * len(img) // 3].mean()                    # noqa: E731
        assert rows(a) == pytest.approx(rows(b), rel=0.12)
