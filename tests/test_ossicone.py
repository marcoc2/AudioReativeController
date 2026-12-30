"""Ossicone biomechanical spine wall (GPU): skips without a moderngl context."""
import numpy as np
import pytest

from core.rhythm import MidiNote
from core.video.layers import OssiconeLayer, build_compositor


def _sys(w=160, h=90):
    try:
        from core.ossicone import OssiconeSystem
        return OssiconeSystem(w, h, rows=3, seed=2, supersample=1)
    except Exception:
        pytest.skip("no GPU/moderngl context available")


def test_frame_shape_and_determinism():
    a = _sys().render(0.5, breath=0.4, groove=43690.0)
    b = _sys().render(0.5, breath=0.4, groove=43690.0)
    assert a.shape == (90, 160, 3) and a.dtype == np.uint8 and a.max() > 80 and a.std() > 15
    assert np.array_equal(a, b)


def test_every_control_changes_the_spine():
    s = _sys()
    base = s.render(0.5, groove=43690.0, breath=0.3)
    for kw in ({"groove": 0.0}, {"groove": 65535.0}, {"breath": 0.95}, {"arch": 0.9},
               {"strike": 1.0}, {"pulse": 1.0}, {"shiver": 1.0}, {"marrow": 0.55}):
        assert not np.array_equal(base, s.render(0.5, **kw)), kw


def test_layer_follows_groove_knobs_and_hits():
    _sys()
    from core.rhythm.grid import RhythmGrid
    grid = RhythmGrid.from_beats(np.arange(0, 8.0, 0.5), time_signature=(4, 4))
    notes = [
        MidiNote(time=0.0, pitch=36, velocity=110, channel=9, duration=0.1, track="drums (midi)", track_index=0),
        MidiNote(time=0.5, pitch=38, velocity=110, channel=9, duration=0.1, track="drums (midi)", track_index=0),
        MidiNote(time=1.0, pitch=48, velocity=100, channel=0, duration=0.8, track="bass acid", track_index=1),
    ]
    spec = {
        "source": "ossicone",
        "rows": 3,
        "supersample": 1,
        "groove": {"groove": {"track": "drums (midi)"}},
        "breath": {"adsr": {"track": "bass acid"}, "release": 0.4},
        "arch": {"before": {"track": "drums (midi)", "notes": [38]}, "window": 0.35},
        "marrow": {"lfo": "saw", "period": 2.0},
        "light": 0.9,
        "hits": [
            {"track": "drums (midi)", "notes": [38], "gesture": "strike", "envelope": 0.25},
            {"track": "drums (midi)", "notes": [36], "gesture": "pulse", "envelope": 0.25},
        ],
    }
    layer = OssiconeLayer(spec, notes, 160, 90, 24, grid=grid)
    f_pulse = layer.frame_at(0.05)             # right after kick pulse
    f_arch = layer.frame_at(0.35)              # before snare: arch tension rises
    assert layer._smooth["arch"] > 0.1
    f_strike = layer.frame_at(0.52)            # right after snare strike
    assert not np.array_equal(f_pulse, f_strike) and not np.array_equal(f_arch, f_strike)
    for f in range(5):
        layer.frame_at(1.0 + f / 24)           # bass note playing: ribcage breathes open
    assert layer._smooth["breath"] > 0.2
    comp = build_compositor(None, {"layers": [spec]}, notes, 160, 90, fps=24, grid=grid)
    assert comp.frame_at(0.2).shape == (90, 160, 3)
    with pytest.raises(ValueError):
        OssiconeLayer({**spec, "hits": [{"track": "drums (midi)", "gesture": "bite"}]}, notes, 160, 90, 24, grid=grid)
