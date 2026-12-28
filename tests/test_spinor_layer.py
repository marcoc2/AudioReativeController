"""The spinor's music (core/video/spinor.py): each cable plays an instrument, and the drums move the glass."""
import numpy as np
import pytest

from core.rhythm.grid import RhythmGrid
from core.rhythm.midi_reader import MidiNote
from core.spinor import PITCH
from core.video.spinor import RUN, SpinorLayer

W, H, FPS = 120, 214, 60
GRID = RhythmGrid(bpm=120.0)                                         # a bar is two seconds


def _hit(t, pitch=36, velocity=90):
    return MidiNote(time=t, pitch=pitch, velocity=velocity, channel=0, duration=0.05, track="drums", track_index=0)


def _drum(pitch):
    return {"track": "drums", "notes": [pitch]}


def _layer(notes=(), grid=GRID, **spec):
    return SpinorLayer({"samples": 1, **spec}, list(notes), W, H, FPS, grid=grid)


def test_a_round_is_two_turns_of_the_core_and_the_picture_closes():
    s = _layer(round=4, film_bands=0.0)
    assert s.turned(8.0) - s.turned(0.0) == pytest.approx(2.0) and s.turned(5.0) - s.turned(3.0) == pytest.approx(0.5)


def test_what_a_cable_plays_goes_out_a_ring_every_sixteenth():
    s = _layer([_hit(2.0)], cables=[{"hits": _drum(36), "envelope": 0.05}], parts=["white"])
    lit = lambda t: int(np.argmax(s.play(t)[0].sum(-1)))                      # noqa: E731
    assert s.step(2.0) == pytest.approx(2.0 / 16)
    assert s.play(1.99).max() == 0.0 and s.play(2.0)[0, 1].min() > 0.5       # on the hit, in the first ring out of the core
    assert [lit(2.0 + k * 2.0 / 16) for k in range(8)] == list(range(1, 9))
    assert s.play(2.5)[1:].max() == 0.0                                       # and in no other cable


def test_a_ring_keeps_the_colour_its_note_had():
    s = _layer(cables=[1.0], parts=["note"])
    s.note = lambda t: 60.0 if t < 2.0 else 61.0
    out = s.play(2.0 + 4 * 2.0 / 16)[0]
    now, then = (0.03 + 0.97 * s.color(n) for n in (61, 60))
    near = lambda a, b: np.allclose(a / a.max(), b / b.max(), atol=1e-6)      # noqa: E731
    assert near(out[2], now) and near(out[8], then) and not near(out[2], out[8])


def test_a_kick_swells_the_rings_from_the_core_out():
    s = _layer([_hit(2.0)], wave=_drum(36))
    assert s.waves(1.99) == []
    at = [s.waves(2.0 + a)[0] for a in (0.0, 0.2, 0.4)]
    assert at[0][0] < 1.5 * PITCH and at[0][0] < at[1][0] < at[2][0] and at[0][1] > 0.9
    assert s.waves(2.0 + 1.6 * RUN) == []


@pytest.mark.parametrize("gesture, pitch", [("wave", 36), ("flash", 38), ("glint", 42), ("burst", 49)])
def test_each_drum_shows_in_the_frame_it_is_hit(gesture, pitch):
    with_, without = _layer([_hit(2.5, pitch)], **{gesture: _drum(pitch)}), _layer()
    far = lambda t: np.abs(with_.frame_at(t).astype(int) - without.frame_at(t)).max()    # noqa: E731
    assert far(2.5 - 1 / FPS) == 0 and far(2.5) > 40


def test_the_hats_sparks_cross_the_picture_with_the_bar_and_ride_their_ring():
    s = _layer([_hit(2.0 + k * 0.25, 42) for k in range(8)], glint=_drum(42), floor=0.3)
    from core.spinor import cables
    where = []
    for t in s.glint[0]:
        p = cables(s.turned(t))[0][s._edge(float(t))]
        x, y = s.sys.project(p)
        where.append(x)
        assert abs(x) < 0.96 and 0.5 + 0.5 * y * W / H > 0.3
    assert np.corrcoef(where, range(8))[0, 1] > 0.9


def test_wrong_settings_are_refused():
    for bad in (dict(round=0), dict(pace=0), dict(cables=[0.0] * 7), dict(parts=["loud"])):
        with pytest.raises(ValueError):
            _layer(**bad)
