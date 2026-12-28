"""murmuration: a flock of birds that follows the melody and is parted by the snare."""
import numpy as np
import pytest

from core.rhythm.grid import RhythmGrid
from core.rhythm.midi_reader import MidiNote

try:
    from core import gpu
    gpu.context()
except Exception as e:                                                  # pragma: no cover
    pytest.skip(f"no GPU: {e}", allow_module_level=True)

from core.flock import STEP, TRAIL, Flock
from core.video.murmuration import MurmurationLayer

W, H, FPS = 180, 320, 30
GRID = RhythmGrid(bpm=120.0)
HERE = np.tile([0.5, 1.0, 0.0], (TRAIL, 1))


def _hit(t, pitch=36):
    return MidiNote(time=t, pitch=pitch, velocity=100, channel=0, duration=0.1, track="drums", track_index=0)


def _drum(pitch):
    return {"track": "drums", "notes": [pitch]}


def _layer(notes=(), **spec):
    return MurmurationLayer({"birds": 12000, "preroll": 1.0, **spec}, list(notes), W, H, FPS, grid=GRID)


def _run(layer, t0, t1):
    return [layer.frame_at(t0 + k / FPS) for k in range(int(round((t1 - t0) * FPS)) + 1)]


def test_the_flock_holds_together_and_keeps_flying():
    f = Flock(W, H, birds=12000)
    for k in range(240):
        f.step(HERE, k * STEP, speed=0.6)
    b = f.birds()
    assert np.isfinite(b).all()
    assert np.linalg.norm(b[:, :3].mean(0) - HERE[0]) < 0.25
    r = np.linalg.norm(b[:, :3] - b[:, :3].mean(0), axis=1)
    assert 0.06 < np.median(r) < 0.35 and np.percentile(r, 99) < 0.7      # neither a point nor a mist
    assert 0.3 < np.median(np.linalg.norm(b[:, 4:7], axis=1)) < 0.9


def test_neighbours_fly_the_same_way():
    f = Flock(W, H, birds=12000)
    for k in range(180):
        f.step(HERE, k * STEP, speed=0.6)
    b = f.birds()
    v = b[:, 4:7] / np.linalg.norm(b[:, 4:7], axis=1, keepdims=True)
    near, far = [], []
    for i in range(0, 12000, 400):
        d = np.linalg.norm(b[:, :3] - b[i, :3], axis=1)
        order = np.argsort(d)
        near.append((v[order[1:12]] @ v[i]).mean())
        far.append((v[order[-600:]] @ v[i]).mean())
    assert np.mean(near) > 0.6 and np.mean(near) > np.mean(far) + 0.15


def test_it_flies_as_high_as_the_melody():
    low, high = _layer(note=50, low=48, high=72), _layer(note=70, low=48, high=72)
    for one in (low, high):
        one.frame_at(0.0)
    assert high._middle()[1] > low._middle()[1] + 0.35
    assert low.height(40) == low.height(48) and high.height(90) == high.height(72)      # it stays in the sky


def test_a_snare_parts_it_and_it_closes_again():
    def width(layer, t):                                                 # how far apart the two halves are, along the hawk's cut
        s = (layer.sys.birds()[:, :3] - layer.cut) @ layer.cut_way
        return np.median(s[s > 0]) - np.median(s[s < 0])
    with_, without = (_layer([_hit(1.0 if on else 60.0, 38)], split=_drum(38)) for on in (True, False))
    _run(with_, 0.8, 1.2)
    _run(without, 0.8, 1.2)
    without.cut, without.cut_way = with_.cut, with_.cut_way
    apart = width(with_, 1.2)
    assert apart > 1.6 * width(without, 1.2)
    _run(with_, 1.2, 2.6)
    s = with_.sys.birds()[:, :3]
    assert np.median(np.linalg.norm(s - s.mean(0), axis=1)) < 0.35        # one flock again
    assert with_._hawk(1.1) is not None and with_._hawk(1.5) is None


def test_a_kick_is_a_dark_wave_through_the_flock():
    def dark(on):
        layer = _layer([_hit(1.0 if on else 60.0)], wave=_drum(36))
        _run(layer, 0.8, 1.0 + 4 / FPS)
        return layer.sys.cover().sum(), layer.sys.birds()[:, 7]
    (a, bank), (b, rest) = dark(True), dark(False)
    assert a > 1.5 * b and (bank > 0.6).mean() > (rest > 0.6).mean() + 0.1


def test_a_hat_lights_the_wings_and_a_crash_bursts_the_flock():
    lit = [_layer([_hit(1.0 if on else 60.0, 42)], glint=_drum(42), place=4) for on in (True, False)]
    a, b = (_run(one, 0.9, 1.0 + 1 / FPS)[-1].astype(int) for one in lit)
    assert (a - b).max() > 15 and (b - a).max() < 100
    burst = [_layer([_hit(1.0 if on else 60.0, 49)], scatter=_drum(49)) for on in (True, False)]
    for one in burst:
        _run(one, 0.9, 1.3)
    r = [np.linalg.norm(o.sys.birds()[:, :3] - o._middle(), axis=1).mean() for o in burst]
    assert r[0] > 1.4 * r[1]


def test_the_sky_is_the_note_s_colour():
    c = _layer(key=1)
    assert np.allclose(c.color(1), c.color(13)) and not np.allclose(c.color(1), c.color(2))
    a, b = _layer(key=0), _layer(key=6)                                  # the tonic is the same colour in any key
    assert np.allclose(a.color(0), b.color(6))
    out = _layer(key=0, hue=0.0, glow=1.0).frame_at(0.0)                 # red
    row = out[int(H * 0.84)].astype(int).mean(0)
    assert row[0] > row[1] + 40 and row[0] > row[2] + 40


def test_the_same_song_makes_the_same_picture_after_a_jump():
    spec = dict(split=_drum(38), wave=_drum(36))
    a, b = (_layer([_hit(0.2), _hit(0.4, 38)], **spec) for _ in range(2))
    one = _run(a, 0.0, 0.6)[-1]
    assert np.array_equal(one, _run(b, 0.0, 0.6)[-1])
    a.frame_at(5.0)
    assert np.array_equal(one, _run(a, 0.0, 0.6)[-1])


def test_a_scene_can_ask_for_it_and_is_told_what_is_wrong():
    from core.video.layers import build_compositor
    comp = build_compositor(None, {"layers": [{"source": "murmuration", "birds": 2000, "preroll": 0}]}, [], W, H, fps=FPS, grid=GRID)
    assert comp.frame_at(0.0).shape == (H, W, 3)
    with pytest.raises(ValueError, match="high must be above low"):
        _layer(low=70, high=60)


def test_a_parted_flock_s_wave_starts_among_the_birds():
    layer = _layer([_hit(1.0, 38), _hit(1.3)], split=_drum(38), wave=_drum(36))
    _run(layer, 0.8, 1.3 + 1 / FPS)
    at = layer.starts[0]
    b = layer.sys.birds()[:, :3]
    near = lambda p: (np.linalg.norm(b - p, axis=1) < 0.10).mean()       # noqa: E731
    assert near(at) > 0.08 and near(at) >= near(layer._middle())
