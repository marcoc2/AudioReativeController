"""The still bloom (shaders/shadertoy/still_bloom_arc): a flower that seems to grow and never moves, and what the song does to it."""
import numpy as np
import pytest

pytest.importorskip("moderngl")

from core.shadertoy import load, uniforms_of  # noqa: E402
from tests.test_shadertoy import _toy  # noqa: E402

PATH = "shaders/shadertoy/still_bloom_arc.glsl"
W = H = 480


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
TURN = [20 + k / 24 for k in range(12)]                                   # one turn of the colours


def _waves(play, **kw):
    """Each point over a turn of the colours: what stays, and how strong and where in the turn its red is."""
    f = np.stack([play(u_bar=b, **kw) for b in TURN])
    return f.mean(0), 2 * np.tensordot(np.exp(-2j * np.pi * np.arange(12) / 12), f[..., 0], 1) / 12


def _outwards(play, **kw):
    """Which way the colours run across the ribbons at the picture's right and top: > 0 away from the middle."""
    wave, out = _waves(play, **kw)[1], 0.0
    for line in (wave[H // 2 - 60:H // 2 + 60, W // 2 + 60:-4], wave[60:H // 2 - 60, W // 2 - 60:W // 2 + 60][::-1].T):
        out += np.angle((line[:, 1:] * np.conj(line[:, :-1])).sum())
    return -out


def test_every_knob_says_what_it_does():
    assert all(u["about"] for u in uniforms_of(PATH))


def test_the_shape_never_moves(play):
    """Where there is colour stays the same the whole turn; every ribbon passes through all of it."""
    strong = np.stack([np.ptp(play(u_bar=b), axis=2) for b in TURN])
    on = strong.mean(0) > 150
    assert 0.08 < on.mean() < 0.4 and strong[:, on].min() > 100
    assert strong[:, strong.mean(0) < 2].max() < 12
    assert _waves(play)[0].std() < 12                                     # over a turn the colours cancel out to grey


def test_ten_ribbons_each_way_on_the_grey_of_the_video(play):
    f = play()
    assert np.abs(np.median(f.reshape(-1, 3), 0) - 126).max() < 2         # there: 126
    a = np.arange(3600) * 2 * np.pi / 3600
    r = H / 2 * 0.361 * 1.8 ** 1.5                                        # between two rings of crossings
    hue = np.ptp(f[(H / 2 - r * np.sin(a)).astype(int).clip(0, H - 1), (W / 2 + r * np.cos(a)).astype(int).clip(0, W - 1)], axis=1)
    inside = (np.abs(r * np.cos(a)) < W / 2 - 2) & (np.abs(r * np.sin(a)) < H / 2 - 2)
    on = hue > 90
    assert inside.all() and (on & ~np.roll(on, 1)).sum() == 20


def test_the_colours_run_outwards_and_a_crash_turns_them(play):
    grows = _outwards(play)
    assert grows > 0.1 and _outwards(play, u_way=-1.0) < -0.1
    assert _outwards(play, u_flips=1.0) < -0.1 and _outwards(play, u_flips=2.0) > 0.1
    assert diff(play(u_flips=1.0, u_flip_t=0.0), play(u_flips=2.0)) < 0.01  # it starts from how it was


def test_it_has_no_seam(play):
    bars = np.arange(39.9, 40.1, 1 / 113)
    f = [play(u_bar=b) for b in bars]
    steps = [diff(a, b) for a, b in zip(f, f[1:])]
    assert max(steps) < 1.3 * np.median(steps)


def test_a_chord_pushes_the_colours_without_a_jump(play):
    assert diff(play(u_chords=4.0), play(u_chords=5.0, u_chord_t=0.0)) < 0.01
    assert diff(play(u_chords=4.0), play(u_chords=5.0)) > 5


def test_the_drums_the_voice_and_the_bass(play):
    calm = play()
    assert play(u_kick_t=0.25).mean() > calm.mean() + 2
    assert diff(calm, play(u_kick_t=0.25, u_kick=0.0)) < 0.01
    assert play(u_snare_t=0.0).mean() > calm.mean() + 2
    assert np.ptp(play(u_level=0.0), axis=2).mean() < 0.9 * np.ptp(calm, axis=2).mean()
    assert np.ptp(play(u_low=1.0), axis=2).mean() > 1.05 * np.ptp(calm, axis=2).mean()


@pytest.mark.parametrize("hit", [{}, {"u_kick_t": 0.25}, {"u_snare_t": 0.03}])
def test_a_crossing_is_just_the_ribbon_on_top(play, hit):
    """No spot of light and no dark corner where two ribbons cross: nothing there is beyond what a lone ribbon shows."""
    y, x = np.mgrid[:H, :W]
    dx, dy = (x + 0.5 - W / 2) / (W / 2), (H / 2 - y - 0.5) / (H / 2)
    r, th = np.hypot(dx, dy), np.arctan2(dy, dx)
    v = [10 * (th + s * 0.552 * np.log(r / 0.361)) / (2 * np.pi) for s in (1, -1)]
    u = np.sort([np.abs(k - np.round(k)) for k in v], axis=0)
    ring = (r > 0.5) & (r < 0.98)
    cross, lone = ring & (u[1] < 0.14), ring & (u[0] < 0.14) & (u[1] > 0.2)
    light = play(**hit).mean(2)
    assert light[cross].max() < light[lone].max() + 6 and light[cross].min() > light[lone].min() - 6
