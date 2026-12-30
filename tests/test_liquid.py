"""liquid: whatever moves in the picture, turned into liquid chrome."""
import numpy as np
import pytest

from core.rhythm.grid import RhythmGrid
from core.rhythm.midi_reader import MidiNote

try:
    from core import gpu
    gpu.context()
except Exception as e:                                                  # pragma: no cover
    pytest.skip(f"no GPU: {e}", allow_module_level=True)

from core.video.layers import build_compositor
from core.video.liquid import LiquidLayer

W, H = 180, 320
GRID = RhythmGrid(bpm=120.0)
RNG = np.random.default_rng(3)
SKIN = (90 + 160 * RNG.random((400, 400, 1)) * np.ones((1, 1, 3))).astype(np.uint8)
SKIN = SKIN.reshape(400, 400, 3)[::1].repeat(4, 0)[:400].repeat(4, 1)[:, :400]        # patches: something for the motion to hold on to


def _hit(t, pitch=36):
    return MidiNote(time=t, pitch=pitch, velocity=100, channel=0, duration=0.1, track="drums", track_index=0)


def _box(x, y=130, w=60, h=70, colour=(1.0, 1.0, 1.0)):
    """A patterned box on black, its left at ``x``."""
    f = np.zeros((H, W, 3), np.uint8)
    x, y = int(round(x)), int(round(y))
    a, b = max(x, 0), min(x + w, W)
    f[y:y + h, a:b] = (SKIN[:h, a - x:b - x] * np.asarray(colour)).astype(np.uint8)
    return f


def _layer(notes=(), fps=60, **spec):
    return LiquidLayer(spec, list(notes), W, H, fps, grid=GRID)


def _play(layer, picture, seconds, fps=60, t0=0.0):
    for i in range(int(round(seconds * fps))):
        out = layer.process(picture(i / fps), t0 + i / fps)
    return out


def _metal(layer):
    return layer.sys.read("matter")[..., 3]


def test_a_still_figure_stays_put_and_black_stays_black():
    layer = _layer()
    out = _play(layer, lambda t: _box(60), 0.6)
    metal = _metal(layer)
    assert metal[150:180, 75:105].min() > 0.9
    assert metal[:100].max() < 0.02 and metal[230:].max() < 0.02
    assert out[:80].max() <= 1 and out[140:190, 65:115].mean() > 25
    assert np.abs(layer.sys.read("flow")).max() < 0.05


def test_a_gesture_drags_the_metal_its_own_way():
    right, left = _layer(), _layer()
    _play(right, lambda t: _box(10 + 180 * t), 0.4)
    _play(left, lambda t: _box(110 - 180 * t), 0.4)
    assert right.sys.read("flow")[..., 0].sum() > 0 > left.sys.read("flow")[..., 0].sum()
    down = _layer()
    _play(down, lambda t: _box(60, 60 + 180 * t), 0.4)
    assert down.sys.read("flow")[..., 1].sum() < 0                      # y runs up
    assert np.abs(right.sys.read("slip")).max() > 0.05                  # and its grooves with it


def test_the_torn_metal_thins_out():
    long, short = _layer(trail=1.0), _layer(trail=0.15)
    for layer in (long, short):
        _play(layer, lambda t: _box(10 + 300 * t) if t < 0.3 else np.zeros((H, W, 3), np.uint8), 0.7)
    assert _metal(long).sum() > 3.0 * _metal(short).sum() > 0


def test_a_cut_is_not_a_gesture():
    layer = _layer(push=3.0)
    a, b = _box(5, 20), _box(110, 220)
    _play(layer, lambda t: a if t < 0.3 else b, 0.3 + 2 / 60)
    assert layer._cut_t == pytest.approx(0.3)
    assert np.abs(layer.sys.read("flow")).max() < 0.2
    metal = _metal(layer)
    assert metal[30:80, 15:55].mean() > 0.5 and 0.05 < metal[230:280, 120:160].mean() < 0.6     # one melts, the other is poured


def test_a_clip_slower_than_the_video_moves_as_smoothly():
    slow, fast = _layer(), _layer()
    _play(slow, lambda t: _box(10 + 180 * int(t * 30 + 1e-6) / 30), 0.4)
    _play(fast, lambda t: _box(10 + 180 * t), 0.4)
    a, b = slow.sys.read("flow")[..., 0].sum(), fast.sys.read("flow")[..., 0].sum()
    assert a == pytest.approx(b, rel=0.3)


def test_a_draft_at_half_the_frames_moves_alike():
    sixty, thirty = _layer(fps=60, burst={"track": "drums"}, notes=[_hit(0.2)]), _layer(fps=30, burst={"track": "drums"}, notes=[_hit(0.2)])
    _play(sixty, lambda t: _box(60), 0.5, 60)
    _play(thirty, lambda t: _box(60), 0.5, 30)
    a, b = _metal(sixty), _metal(thirty)
    assert np.abs(a - b).mean() < 0.12 * a.mean()


def test_the_kick_throws_it_outwards_and_the_snare_tears_it():
    rest, kick, snare = (_layer(notes=[_hit(0.3, 36), _hit(0.3, 38)], **spec) for spec in
                         ({}, {"burst": {"track": "drums", "notes": [36]}}, {"splash": {"track": "drums", "notes": [38]}}))
    for layer in (rest, kick, snare):
        _play(layer, lambda t: _box(60), 0.45)
    wide = [(_metal(layer) > 0.2).sum() for layer in (rest, kick, snare)]
    assert wide[1] > 1.15 * wide[0] and wide[2] > 1.05 * wide[0]
    f = kick.sys.read("flow")
    n = f.shape[1]
    assert f[:, n * 3 // 4:, 0].sum() > 0 > f[:, :n // 4, 0].sum()       # away from the figure's middle


def test_honey_goes_less_far_than_water():
    water, honey = _layer(thick=0.0), _layer(thick=1.0)
    for layer in (water, honey):
        _play(layer, lambda t: _box(10 + 220 * min(t, 0.25)), 0.6)
    assert np.abs(water.sys.read("flow")).mean() > 2.0 * np.abs(honey.sys.read("flow")).mean()


def test_the_chord_colours_the_metal_and_own_brings_the_picture_back():
    red = _play(_layer(hue=0.0), lambda t: _box(60, colour=(0, 1, 0)), 0.3)[140:190, 65:115].reshape(-1, 3).mean(0)
    blue = _play(_layer(hue=0.66), lambda t: _box(60, colour=(0, 1, 0)), 0.3)[140:190, 65:115].reshape(-1, 3).mean(0)
    green = _play(_layer(own=1.0), lambda t: _box(60, colour=(0, 1, 0)), 0.3)[140:190, 65:115].reshape(-1, 3).mean(0)
    assert red.argmax() == 0 and blue.argmax() == 2 and green.argmax() == 1


def test_hidden_it_starts_afresh():
    layer = _layer()
    _play(layer, lambda t: _box(5, 20), 0.3)
    layer.observe(_box(5, 20), 0.31)
    layer.process(_box(110, 220), 0.35)
    metal = _metal(layer)
    assert metal[30:80].max() < 0.02 and metal[240:270, 125:155].min() > 0.9


def test_it_is_an_fx_with_its_dry_wet():
    from core.catalog import FX, by_key, of_layer
    spec = {"source": "liquid"}
    assert of_layer(spec).kind == FX and of_layer(spec).category == "Matter"
    layers = lambda mix: build_compositor(None, {"layers": [{"source": "solid", "color": [200, 60, 40]}, {**spec, "mix": mix}]},     # noqa: E731
                                          [], W, H, fps=30, grid=GRID)
    assert np.abs(layers(0.0).frame_at(0.0).astype(int) - (200, 60, 40)).max() <= 1
    assert np.abs(layers(1.0).frame_at(0.0).astype(int) - (200, 60, 40)).mean() > 5


# ---------------------------------------------------------------------- fire

def _fire(notes=(), fps=60, **spec):
    return _layer(notes, fps, material="fire", **spec)


def _high(layer, level=0.15):
    """How far above the box (its top at y 130) the heat gets, in pixels."""
    rows = np.nonzero((_metal(layer) > level).any(axis=1))[0]
    return 130 - rows.min() if len(rows) else 0


def test_a_material_that_is_not_one_is_refused():
    with pytest.raises(ValueError, match="material"):
        _layer(material="jam")


def test_flames_rise_from_what_burns_and_end():
    layer = _fire()
    out = _play(layer, lambda t: _box(60), 0.8)
    heat = _metal(layer)
    assert 10 < _high(layer) < 125
    assert heat[235:].max() < 0.05 and out[:4].max() < 25               # nothing burns below it, nor up at the edge of the frame
    assert np.isfinite(heat).all() and heat.max() <= 1.4
    _play(layer, lambda t: np.zeros((H, W, 3), np.uint8), 1.6, t0=0.8)
    assert _metal(layer).max() < 0.05                                   # with nothing left to burn it goes out


def test_what_moves_feeds_the_fire():
    still, moving = _fire(), _fire()
    _play(still, lambda t: _box(60), 0.6)
    _play(moving, lambda t: _box(60 + 25 * np.sin(12 * t)), 0.6)
    assert _metal(moving).sum() > 1.3 * _metal(still).sum()


def test_burn_and_trail_make_it_fiercer_and_taller():
    low, high = _fire(burn=0.5), _fire(burn=1.6)
    short, tall = _fire(trail=0.4), _fire(trail=1.4)
    for layer in (low, high, short, tall):
        _play(layer, lambda t: _box(60), 0.8)
    assert _metal(high).sum() > 1.5 * _metal(low).sum()
    assert _high(tall) > 1.3 * _high(short)


def test_the_kick_flares_and_the_snare_throws_sparks():
    notes = [_hit(0.5, 36), _hit(0.5, 38)]
    rest, kick, snare = _fire(notes), _fire(notes, flare={"track": "drums", "notes": [36]}), _fire(notes, sparks={"track": "drums", "notes": [38]})
    for layer in (rest, kick, snare):
        out = _play(layer, lambda t: _box(60), 0.6)
    assert _metal(kick).sum() > 1.25 * _metal(rest).sum()
    assert len(snare._air) > 150 and not len(rest._air)
    x, y = snare._air[:, 0] * W, H - snare._air[:, 1] * W                # they left the box, which is at 60..120, 130..200
    assert x.min() < 55 and x.max() > 125 and y.min() < 120
    _play(snare, lambda t: _box(60), 1.3, t0=0.6)
    assert not len(snare._air)


def test_a_spark_is_drawn_where_it_is():
    layer = _fire()
    layer.process(np.zeros((H, W, 3), np.uint8), 0.0)
    shown = lambda sparks: layer.sys.flames(*layer.flame(), sparks=sparks).astype(int).sum(2)                         # noqa: E731
    more = shown(np.array([[0.25, 1.4, 0.0, 1.0, 1.0, 0.06]], np.float32)) - shown(None)
    ys, xs = np.nonzero(more > 60)
    assert abs(xs.mean() - 0.25 * W) < 1.5 and abs(ys.mean() - (H - 1.4 * W)) < 1.5
    assert np.ptp(ys) > 1.5 * np.ptp(xs)                                 # a streak along the way it goes
    assert np.abs(shown(None) - shown(np.zeros((0, 6), np.float32))).max() == 0


def test_a_fire_begins_already_burning_and_a_draft_burns_alike():
    layer = _fire()
    layer.process(_box(60), 3.0)
    assert _high(layer) > 10
    sixty, thirty = _fire(fps=60), _fire(fps=30)
    _play(sixty, lambda t: _box(60), 0.5, 60)
    _play(thirty, lambda t: _box(60), 0.5, 30)
    a, b = _metal(sixty), _metal(thirty)
    assert np.abs(a - b).mean() < 0.25 * a.mean()


def test_the_heart_of_the_fire_is_lighter_whatever_its_colour():
    light = lambda c: 0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]            # noqa: E731
    for hue in (0.0, 0.05, 0.09, 0.1, 0.33, 0.6, 0.75, 0.9):
        layer = _fire(hue=hue)
        layer.process(_box(60), 0.0)
        body, core, tips = layer.flame()
        assert light(core) > light(body) > light(tips)
        assert hue > 0.15 or core[0] >= core[1]                          # a warm fire has no green in it


def test_a_chord_far_from_the_key_makes_the_fire_golden_not_blue():
    far = {}
    for root in range(12):
        layer = _fire()
        layer.harmony = lambda t, n=60 + root: n
        layer._glide(0.0)
        far[root] = layer._hue
    assert far[0] == 0.0 and far[6] == pytest.approx(0.09) and far[7] == pytest.approx(far[5]) == pytest.approx(0.015)
    assert max(far.values()) <= 0.0901


def test_a_thin_thing_leaves_no_ribs():
    layer = _fire(burn=1.6)
    layer.sys.see(np.zeros((H, W, 3), np.uint8), layer._motion)
    layer.sys._t["flow"][1].clear(0.0, 5.0, 0.0, 0.0)                    # everything goes up 15 pixels a step
    rod = np.zeros((H, W, 3), np.uint8)
    rod[200:203] = 255
    layer.sys.see(rod, layer._motion)
    layer.sys._run("kindle", "matter", {"matter": "matter2", "flow": "flow", "picture": "picture", "motion": "motion"},
                   burn=1.6, flare=1.0, cool=0.0, now=0.0)
    heat = _metal(layer)[188:203]                                # (the next step carries on from there)
    assert (heat.max(axis=1) > 0.3).all()                               # the whole way of the step is alight, not the rod alone


# ---------------------------------------------------------------------- dots

def _cloud(notes=(), fps=60, **spec):
    return _layer(notes, fps, material="dots", **{"dots": 20480, **spec})


def _on_box(layer, x=60, y=130, w=60, h=70, slack=6):
    """The share of the lit dots that are on the box."""
    where, home = layer.sys.dots()
    lit = home[:, 2] > 0.5
    px, py = where[lit, 0] * W, H - where[lit, 1] * W
    return float(np.mean((px > x - slack) & (px < x + w + slack) & (py > y - slack) & (py < y + h + slack)))


def test_the_dots_take_the_figure_s_shape():
    layer = _cloud()
    out = layer.process(_box(60), 0.0)
    where, home = layer.sys.dots()
    assert len(where) == 20480 and (home[:, 2] > 0.5).mean() > 0.98
    assert _on_box(layer, slack=1) > 0.99
    _play(layer, lambda t: _box(60), 0.5, t0=1 / 60)
    assert _on_box(layer) > 0.93 and np.isfinite(layer.sys.dots()[0]).all()
    assert out[140:190, 65:115].mean() > 40 and out[:100].mean() < 1


def test_there_are_more_of_them_where_it_is_light():
    picture = _box(60)
    picture[130:200, 60:90] = 40
    picture[130:200, 90:120] = 230
    layer = _cloud()
    layer.process(picture, 0.0)
    x = layer.sys.dots()[1][:, 0] * W
    assert (x > 90).sum() > 2 * (x < 90).sum()


def test_they_go_with_the_figure():
    layer = _cloud(burst=None)
    _play(layer, lambda t: _box(20 + 150 * t), 0.5)
    assert _on_box(layer, x=20 + 150 * 0.5 - 2, slack=12) > 0.8


def _astray(layer):
    """How far the lit dots are from their homes, in the middle of the crowd, in short sides."""
    where, home = layer.sys.dots()
    lit = home[:, 2] > 0.5
    return float(np.median(np.hypot(*(where[lit, :2] - home[lit, :2]).T)))


def test_a_hit_blows_them_off_and_they_come_back():
    hit, calm = _cloud([_hit(0.3)], burst={"track": "drums"}), _cloud(burst=None)
    far = {}
    for name, layer in (("hit", hit), ("calm", calm)):
        _play(layer, lambda t: _box(60), 0.3)
        before = _astray(layer)
        _play(layer, lambda t: _box(60), 0.12, t0=0.3)
        off = _astray(layer)
        _play(layer, lambda t: _box(60), 0.9, t0=0.42)
        far[name] = before, off, _astray(layer)
    print(far)
    assert far["hit"][1] > 5 * far["calm"][1] and far["hit"][1] > 0.01      # the hit does it, and it can be seen
    assert far["hit"][2] < 0.25 * far["hit"][1]                             # and they are back


def test_at_a_cut_the_same_dots_fly_over_to_the_next_figure():
    layer = _cloud()
    _play(layer, lambda t: _box(5, 20), 0.3)
    number = layer.sys.dots()[1][:, 3].copy()
    _play(layer, lambda t: _box(110, 220), 0.2, t0=0.3)
    way = _on_box(layer, 110, 220)
    where = layer.sys.dots()[0]
    between = ((where[:, 0] * W > 70) & (H - where[:, 1] * W > 95) & (H - where[:, 1] * W < 214)).mean()
    _play(layer, lambda t: _box(110, 220), 1.0, t0=0.5)
    assert layer._cut_t == pytest.approx(0.3)
    assert way < 0.6 and between > 0.03 and _on_box(layer, 110, 220) > 0.9
    assert np.array_equal(number, layer.sys.dots()[1][:, 3])


def test_with_no_figure_the_dots_go_out():
    layer = _cloud()
    _play(layer, lambda t: _box(60) if t < 0.2 else np.zeros((H, W, 3), np.uint8), 1.4)
    assert (layer.sys.dots()[1][:, 2] > 0.1).mean() < 0.02


def test_a_draft_of_the_dots_is_as_bright_as_the_full_size():
    from core.video.liquid import LiquidLayer as L
    small, big = _cloud(), L({"material": "dots", "dots": 20480}, [], 3 * W, 3 * H, 60, grid=GRID)
    a = small.process(_box(60), 0.0)
    b = big.process(np.kron(_box(60), np.ones((3, 3, 1), np.uint8)), 0.0)
    assert a[135:195, 65:115].mean() == pytest.approx(b[405:585, 195:345].mean(), rel=0.35)


def test_none_of_them_comes_flying_from_a_corner_at_the_start():
    layer = _cloud(burst=None)
    small = lambda t: _box(120, 60, 8, 8)               # so small that many find no home at once
    for i in range(20):
        layer.process(small(0), i / 60)
        where, home = layer.sys.dots()
        seen = home[:, 2] > 0.02
        assert (np.hypot(*(where[seen, :2] - home[seen, :2]).T) < 0.15).all()
