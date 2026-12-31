"""Foam (core/foam, core/video/foam): what the unseen shapes leave in it, and what the song does with them."""
import numpy as np
import pytest

pytest.importorskip("moderngl")

from core import gpu  # noqa: E402
from core.foam import STEP, WALLS  # noqa: E402
from core.foam_volume import FoamVolume  # noqa: E402
from core.rhythm import MidiNote  # noqa: E402
from core.video.foam import GLYPHS, FoamLayer  # noqa: E402

if gpu.context().version_code < 430:
    pytest.skip("needs OpenGL 4.3", allow_module_level=True)

W, H = 270, 480
GRAINS = 400_000
y, x = np.mgrid[:H, :W]
R = np.hypot(x - W / 2 + 0.5, y - H / 2 + 0.5) / W


def _band(img, a, b):
    return img[(R >= a) & (R < b)].mean()


def _hit(t, pitch):
    return MidiNote(time=t, pitch=pitch, velocity=100, channel=9, duration=0.1, track="drums", track_index=0)


class _Grid:
    bar_duration = 2.0


def _layer(notes=(), **spec):
    hits = {k: {"track": "drums", "notes": [n]} for k, n in (("kick", 36), ("snare", 38), ("burst", 49))}
    return FoamLayer({"source": "foam", "grains": GRAINS, "whirl": 0, "preroll": 2.0, **hits, **spec},
                     [_hit(-99.0, 36), _hit(-99.0, 38), _hit(-99.0, 49), *notes], W, H, 30.0, grid=_Grid())


def _foam(steps=180, **kw):
    f = FoamVolume(W, H)
    for _ in range(steps):
        f.step(size=0.8, **kw)
    return f


def test_the_same_calls_give_the_same_foam():
    a, b = _foam().render(), _foam().render()
    assert np.abs(a.astype(int) - b).mean() < 0.05


def test_nothing_stands_on_a_wall():
    plain, cut = _foam().render(), _foam(walls=[(0.3, 0.3, 0.3, 0.02, 0, 0, 0, 0)]).render()
    assert _band(plain, 0.29, 0.31) > 40
    assert _band(cut, 0.29, 0.31) < 0.35 * _band(plain, 0.29, 0.31)
    assert _band(cut, 0.10, 0.25) > 0.7 * _band(plain, 0.10, 0.25)


def test_the_foam_has_thickness():
    """Not a sheet: it reaches different heights, and what stands high throws a shadow."""
    f = _foam()
    f.render()
    n = f.dens[0].size
    dens = np.frombuffer(f.dens[0].read(), "f2").reshape(n[2], n[1], n[0]).astype(float)
    high = (dens > 0.4).sum(axis=0)[n[1] // 2 - 40:n[1] // 2 + 40, n[0] // 2 - 40:n[0] // 2 + 40]
    assert np.percentile(high, 10) >= 6 and np.percentile(high, 95) - np.percentile(high, 5) > 6
    sun = np.frombuffer(f.shade.read(), "f2").reshape(*f.shade.size[::-1], 2)[..., 0]
    assert sun.min() < 0.2 and sun.max() > 0.95


def test_a_kick_sends_a_groove_outwards():
    layer = _layer([_hit(10.0, 36)])
    first, later = layer.frame_at(10.2), layer.frame_at(10.35)
    here, there = 1.05 * 0.2, 1.05 * 0.35
    groove = lambda img, r: _band(img, r - 0.012, r + 0.012)              # noqa: E731
    assert groove(first, here) < 0.55 * groove(later, here)
    assert groove(later, there) < 0.55 * groove(first, there)


def test_each_chord_has_its_glyph():
    layer = _layer(key=1)
    assert layer.glyph_of(1.0) == 0 and layer.glyph_of(0.0) == 0          # the tonic; and no chord
    assert len({layer.glyph_of(float(n)) for n in range(1, 13)}) == 12
    assert len(GLYPHS) == 12 and all(2 * len(g) + 1 <= WALLS for g in GLYPHS)     # two glyphs and the heart fit while one becomes the other
    shots = [_layer(glyph=g, key=0).frame_at(5.0).astype(int) for g in (60.0, 67.0, 67.0)]
    assert np.abs(shots[1] - shots[2]).mean() < 0.05 and np.abs(shots[0] - shots[1]).mean() > 8


def test_a_crash_leaves_dust_and_the_foam_grows_back_from_the_middle():
    layer = _layer([_hit(10.0, 49)], dark=0.3, grow=2.0)
    before, dust, young, grown = (layer.frame_at(t).astype(float) for t in (9.9, 10.55, 11.9, 15.5))
    assert dust.mean() < 0.5 * before.mean() and dust.mean() > 0.5
    assert _band(young, 0.0, 0.12) > 40 and _band(young, 0.42, 0.48) < 15
    assert _band(grown, 0.42, 0.48) > 30


def test_steps_do_not_depend_on_the_frame_rate():
    a, b = _layer([_hit(4.0, 36)]), _layer([_hit(4.0, 36)])
    for i in range(1, 11):
        one = a.frame_at(4.0 + i / 60)
    b.frame_at(4.0 + 1 / 60)
    two = b.frame_at(4.0 + 10 / 60)
    assert a.sys.tick == b.sys.tick and np.abs(one.astype(int) - two).mean() < 0.5
    assert STEP == 1 / 120


@pytest.mark.parametrize("late", [0.0, 1e-9, 0.3 * STEP, 0.9999 * STEP])
def test_no_crash_is_missed_wherever_it_falls_between_steps(late):
    layer, bursts = _layer([_hit(10.0 + late, 49)]), []
    step = layer.sys.step
    layer.sys.step = lambda *a, **k: (bursts.append(k["burst"]), step(*a, **k))
    for i in range(12):
        layer.frame_at(9.8 + i / 30)
    assert sum(b > 0 for b in bursts) == 1
