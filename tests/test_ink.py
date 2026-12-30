"""ink: a simulated fluid that each part of the song lets its ink into."""
import numpy as np
import pytest

from core.rhythm.grid import RhythmGrid
from core.rhythm.midi_reader import MidiNote

try:
    from core import gpu
    gpu.context()
except Exception as e:                                                  # pragma: no cover
    pytest.skip(f"no GPU: {e}", allow_module_level=True)

from core.ink import STEP, InkSystem
from core.video.ink import InkLayer, absorbs

W, H, FPS = 180, 320, 30
GRID = RhythmGrid(bpm=120.0)
JET = (0.5, 1.7, 0.5, 1.7, 0.0, -1.0, 0.03, 0.55, 0.2, 1.0, 1.0, 0.0)          # from the top, downwards


def _hit(t, pitch=36):
    return MidiNote(time=t, pitch=pitch, velocity=100, channel=0, duration=0.1, track="drums", track_index=0)


def _layer(notes=(), **spec):
    base = {"inks": [{"note": 0, "level": 0, "at": 0.5}], "preroll": 0}
    return InkLayer({**base, **spec}, list(notes), W, H, FPS, grid=GRID)


def _middle(ink):
    """Where the ink is, (x, y) in units, y up."""
    d = ink[..., :3].sum(2)
    ys, xs = np.mgrid[0:H, 0:W]
    return (d * xs).sum() / d.sum() / W, (H - (d * ys).sum() / d.sum()) / W


def test_a_jet_carries_its_ink_across_the_tank():
    s = InkSystem(W, H, flow=90)
    s.step([JET])
    y0 = _middle(s.thickness())[1]
    for _ in range(50):
        s.step([JET])
    x, y = _middle(s.thickness())
    assert y0 > 1.6 and y < y0 - 0.15 and abs(x - 0.5) < 0.06
    assert np.isfinite(s.thickness()).all() and s.thickness().min() >= -1e-3
    s.clear()
    assert s.thickness().max() == 0.0


def test_the_edges_are_open_and_let_in_clean_water():
    s = InkSystem(W, H, flow=90)
    for _ in range(40):                                                  # ink against the edge, flowing away from it
        s.step([(0.0, 0.9, 0.0, 0.9, 1.0, 0.0, 0.03, 0.55, 1.0, 1.0, 1.0, 0.0)])
    d = s.thickness()[..., 0]
    edge = d[:, 2] > 0.2
    assert 0 < edge.sum() < 0.12 * H                                     # it comes from the nozzle, not from the whole side


def test_clean_water_washes_the_ink_away():
    s = InkSystem(W, H, flow=90)
    s.step([(0.2, 0.9, 0.8, 0.9, 0.0, 0.0, 0.08, 0.0, 2.0, 2.0, 2.0, 0.0)])
    before = s.thickness()[H // 2, W // 2, 0]
    s.step([(0.5, 0.7, 0.5, 1.1, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0)])
    assert before > 1.5 and s.thickness()[H // 2, W // 2, 0] < 0.05


def test_it_is_ink_and_not_light():
    a = absorbs([1.0, 0.0, 0.0])
    assert a[0] < 0.05 < a[1] and abs(a.mean() - 1.0) < 1e-6             # red ink lets red through
    s = InkSystem(W, H, flow=90)
    clean = s.render()
    s.step([(0.5, 0.9, 0.5, 0.9, 0.0, 0.0, 0.1, 0.0, *(2.0 * a), 0.0)])
    out = s.render()
    assert clean.shape == (H, W, 3) and clean[H // 2, W // 2].min() > 215      # pale water
    r, g, b = out[H // 2, W // 2].astype(int)
    assert r > g + 80 and r > b + 80 and g < 120


def test_the_melody_moves_the_nozzle_and_colours_the_ink():
    part = {"level": 1.0, "from": "top", "low": 48, "high": 72}
    low, high = (_layer(inks=[{"note": n, **part}]) for n in (50, 70))
    for one in (low, high):
        one.frame_at(0.3)
    assert _middle(low.sys.thickness())[0] < 0.35 and _middle(high.sys.thickness())[0] > 0.65
    layer = _layer()
    assert np.allclose(layer.color(60), layer.color(72)) and not np.allclose(layer.color(60), layer.color(61))
    fifths = [layer.color(60 + 7 * k) for k in range(12)]
    steps = [np.abs(a - b).sum() for a, b in zip(fifths, fifths[1:])]
    assert max(steps) < np.abs(layer.color(60) - layer.color(66)).sum()        # near in fifths, near in colour


def test_each_drum_does_its_own_thing():
    dark = lambda f: (f.astype(int).max(2) < 110)                        # noqa: E731
    kick = _layer([_hit(0.5)], drop={"track": "drums", "notes": [36]})
    assert dark(kick.frame_at(0.45)).sum() == 0
    out = dark(kick.frame_at(0.5 + 1 / FPS))
    assert out[H // 2 - 6: H // 2 + 6, W // 2 - 6: W // 2 + 6].mean() > 0.9 and not out[:, :20].any()
    assert dark(kick.frame_at(0.75)).sum() > 2.0 * out.sum()             # it opens
    twice = _layer([_hit(0.5), _hit(0.9)], drop={"track": "drums", "notes": [36]})
    twice.frame_at(0.45)
    before, after = dark(twice.frame_at(0.89)), dark(twice.frame_at(0.9 + 1 / FPS))
    assert (before & ~after)[H // 2 - 25: H // 2 + 25].sum() > 60            # a drop on black ink shows too, by its ring
    hats = _layer([_hit(0.5, 42), _hit(1.5, 42)], sprinkle={"track": "drums", "notes": [42]})
    hats.frame_at(0.45)
    hats.frame_at(0.5 + 2 / FPS)
    first = _middle(hats.sys.thickness())[0]
    hats.sys.clear()
    hats.frame_at(1.4)
    hats.sys.clear()
    hats.frame_at(1.5 + 2 / FPS)
    assert first < 0.45 < 0.55 < _middle(hats.sys.thickness())[0]        # along the top, as the bar goes


def test_the_same_song_makes_the_same_picture_and_a_jump_starts_clean():
    spec = dict(inks=[{"note": 60, "level": 1.0, "from": "left"}], drop={"track": "drums", "notes": [36]}, preroll=0.5)
    a, b = _layer([_hit(0.5)], **spec), _layer([_hit(0.5)], **spec)
    one = [a.frame_at(t / FPS) for t in range(20)][-1]
    assert np.array_equal(one, [b.frame_at(t / FPS) for t in range(20)][-1])
    a.frame_at(5.0)
    [a.frame_at(t / FPS) for t in range(20)]                              # back to the start
    assert np.array_equal(one, a.frame_at(19 / FPS))


def test_a_scene_can_ask_for_it_and_is_told_what_is_wrong():
    from core.video.layers import build_compositor
    comp = build_compositor(None, {"layers": [{"source": "ink", "inks": [{"note": 60, "level": 1, "from": "bottom"}], "preroll": 0}]},
                            [], W, H, fps=FPS, grid=GRID)
    assert comp.frame_at(0.0).shape == (H, W, 3)
    with pytest.raises(ValueError, match="from 'middle'"):
        _layer(inks=[{"note": 60, "from": "middle"}])
    with pytest.raises(ValueError, match="needs note: or chord:"):
        _layer(inks=[{"level": 1}])


def test_a_palette_and_a_water_of_its_own():
    gold, red = [255, 180, 40], [220, 20, 50]
    l = _layer(water=[10, 12, 30], palette=[gold, red], drop_color=gold, key=0)
    assert np.allclose(l.color(0) * 255, gold) and np.allclose(l.color(6) * 255, red)          # the far side of the circle of fifths
    assert np.allclose(l.color(12), l.color(0))
    assert l.frame_at(0.0).mean(axis=(0, 1)).max() < 60                                         # dark water, no ink
    l = _layer(water=[10, 12, 30], palette=[gold], inks=[{"note": 60, "level": 1, "at": 0.5}])
    for i in range(20):
        f = l.frame_at(i / FPS)
    r, g, b = f.reshape(-1, 3)[f.reshape(-1, 3).sum(1).argmax()].astype(int)
    assert r > 150 and r > g > b                                                                # gold ink shines on it
    plain = l.sys.render(l.water).astype(int)
    gold_there = plain[..., 0] > 100
    assert gold_there.sum() > 50
    assert (l.sys.render(l.water, glow=1.0).astype(int) - plain)[gold_there].mean() > 10                                        # and more so when it glows
    with pytest.raises(ValueError):
        _layer(palette=[1, 2, 3])


def test_a_draft_and_the_full_size_have_the_same_ink():
    """Another size, frame rate and first frame: the fluid is chaotic, so its water has to be the very same."""
    def last(k, fps, first):
        l = InkLayer({"inks": [{"note": 60, "level": 1, "at": 0.4, "from": "top"}, {"note": 67, "level": 1, "at": 0.6, "from": "bottom"}], "since": 1.0},
                     [], W * k, H * k, fps, grid=GRID)
        for i in range(int(round((4.0 - first) * fps)) + 1):
            f = l.frame_at(first + i / fps)
        return f.reshape(H, k, W, k, 3).mean(axis=(1, 3))
    a, b = last(1, 30, 1.5), last(2, 60, 1.55)
    assert a.std() > 20 and np.abs(a - b).mean() < 0.12 * a.std()
