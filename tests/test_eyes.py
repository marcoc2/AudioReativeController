"""Eye wall (GPU): skips without a moderngl context."""
import numpy as np
import pytest

from core.rhythm import MidiNote
from core.video.layers import EyesLayer, build_compositor


def _sys(w=160, h=90, rows=4):
    try:
        from core.eyes import EyesSystem
        return EyesSystem(w, h, rows=rows, seed=1, supersample=1)
    except Exception:
        pytest.skip("no GPU/moderngl context available")


def test_frame_shape_and_determinism():
    a, b = _sys().render(0.5, pupil=0.4), _sys().render(0.5, pupil=0.4)
    assert a.shape == (90, 160, 3) and a.dtype == np.uint8 and a.max() > 100
    assert np.array_equal(a, b)
    assert not np.array_equal(a, _sys().render(0.5, pupil=0.4, gaze=(0.8, 0.5)))    # the eyes moved


def _blue(img):
    """How much of the picture is a blue iris (skin, whites and lids never are)."""
    r, b = img[..., 0].astype(int), img[..., 2].astype(int)
    return float((b > r + 25).mean())


def test_blink_closes_the_lids():
    s = _sys(320, 180)
    seen = [_blue(s.render(0.5, blink=b, hue=0.6)) for b in (0.0, 0.5, 1.0)]
    assert seen[0] > 0.01 and seen[0] > seen[1] > 5 * seen[2]


def test_a_saccade_is_a_move_not_a_cut():
    """``settle`` glides every eye from the place the saccade before gave it to the new one."""
    s = _sys(320, 180)
    before = s.render(0.5, saccade=1)
    assert np.array_equal(before, s.render(0.5, saccade=2, settle=0.0))
    after = s.render(0.5, saccade=2)
    halfway = s.render(0.5, saccade=2, settle=0.5)
    assert not np.array_equal(before, after)
    assert not np.array_equal(halfway, before) and not np.array_equal(halfway, after)


def test_the_chord_colours_the_iris_and_nothing_else():
    s = _sys(320, 180)
    amber, blue = s.render(0.5, hue=0.08), s.render(0.5, hue=0.6)
    assert _blue(blue) > 0.01 and _blue(amber) < 0.1 * _blue(blue)
    skin = np.abs(amber.astype(int) - blue).max(axis=2) < 3
    assert skin.mean() > 0.8


def test_the_wall_holds_still_between_frames():
    """The shadows and the glow are dithered per pixel: the grain must not crawl with time."""
    s = _sys(320, 180)
    a, b = s.render(0.500).astype(int), s.render(0.517).astype(int)
    assert (np.abs(a - b).max(axis=2) > 2).mean() < 0.05                # an eye or two in the middle of a blink


def test_pores_are_relief_and_scatter_lets_red_light_through():
    s = _sys(960, 540, rows=1.5)
    skin = lambda im: im[..., 1].astype(float)                                        # noqa: E731
    rough = lambda im: np.abs(np.diff(skin(im), axis=1)).mean()                        # noqa: E731
    s.pores = 0.0
    smooth = s.render(0.5)
    s.pores = 1.0
    real = s.render(0.5)
    assert rough(real) > 1.15 * rough(smooth)
    assert abs(real.mean() - smooth.mean()) < 6                                        # lit, not painted darker
    s.scatter = 0.0
    clay = s.render(0.5)
    dark = clay.max(axis=2) < 90                                                       # the shadows are where it glows
    red = lambda im: (im[..., 0].astype(float) - im[..., 2])[dark].mean()              # noqa: E731
    assert red(real) > red(clay) + 4


def test_variety_gives_the_wall_many_skins():
    s = _sys(320, 180)
    light = s.render(0.5)
    s.variety = 0.0
    same = s.render(0.5)
    s.variety = 1.0
    many = s.render(0.5)
    assert many.mean() < light.mean() < same.mean()


def test_layer_saccades_on_the_hit_and_is_registered():
    _sys()
    notes = [MidiNote(time=0.5, pitch=38, velocity=100, channel=0, duration=0.1, track="snare", track_index=1)]
    spec = {"source": "eyes", "rows": 4, "supersample": 1, "hits": [{"track": "snare", "gesture": "saccade"}]}
    layer = EyesLayer(spec, notes, 160, 90, 24)
    layer.frame_at(0.0)
    before = layer._target.copy()
    layer.frame_at(0.6)
    assert not np.allclose(layer._target, before)
    comp = build_compositor(None, {"layers": [spec]}, notes, 160, 90, fps=24)
    assert comp.frame_at(0.0).shape == (90, 160, 3)
    with pytest.raises(ValueError):
        EyesLayer({**spec, "hits": [{"track": "snare", "gesture": "wink"}]}, notes, 160, 90, 24)


def test_every_moving_value_follows_the_music():
    """wander, hue, depth, light and pupil_from take any knob: a feature (a name), a hit's
    envelope, an LFO... (a feature named once crashed it: float('subbands.bass'))."""
    _sys()
    notes = [MidiNote(time=0.5, pitch=36, velocity=100, channel=0, duration=0.1, track="kick", track_index=0)]
    feats = lambda t: {"subbands": {"bass": 1.0 if t > 0.4 else 0.0}}           # noqa: E731
    spec = {"source": "eyes", "rows": 2, "supersample": 1, "wander": "subbands.bass",
            "hue": {"hits": {"track": "kick"}, "envelope": 0.3}, "depth": {"lfo": "sine", "period": 1.0},
            "light": {"feature": "subbands.bass", "gain": 0.5, "bias": 0.5}, "pupil_from": "subbands.bass"}
    layer = EyesLayer(spec, notes, 160, 90, 24, features_at=feats)
    before = layer.frame_at(0.3)
    assert layer.hue == 0.0 and layer._wander(0.3) == 0.0
    hit = layer.frame_at(0.5)
    assert layer.hue == pytest.approx(1.0) and layer._wander(0.5) == 1.0 and layer._light(0.5) == 1.0
    assert not np.array_equal(before, hit)
