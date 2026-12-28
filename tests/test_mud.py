"""mud: a plain that dries, cracked by the kick, boiling under the bass, with a river the solo draws."""
import numpy as np
import pytest

from core.rhythm.grid import RhythmGrid
from core.rhythm.midi_reader import MidiNote

try:
    from core import gpu
    gpu.context()
except Exception as e:                                                  # pragma: no cover
    pytest.skip(f"no GPU: {e}", allow_module_level=True)

from core.mud import RIVER, MudPlain
from core.video.mud import KICK, MudLayer

W, H, FPS = 180, 320, 30
GRID = RhythmGrid(bpm=120.0)
EYE = (0.0, 1.0, 5.0)


def _hit(t, pitch=36, velocity=90):
    return MidiNote(time=t, pitch=pitch, velocity=velocity, channel=0, duration=0.1, track="drums", track_index=0)


def _drum(pitch):
    return {"track": "drums", "notes": [pitch]}


def _layer(notes=(), grid=GRID, **spec):
    return MudLayer({"samples": 1, **spec}, list(notes), W, H, FPS, grid=grid)


def _around(plain, name, x, z, n=12):
    r, c = plain.place(x, z, EYE)
    return plain.ground()[name][r - n:r + n + 1, c - n:c + n + 1]


def test_mud_shines_and_a_desert_is_cracked():
    p, seen = MudPlain(W, H, samples=1), []
    for dry in (0.0, 0.5, 1.0):
        out = p.render(EYE, 0.0, dry)
        assert out.shape == (H, W, 3) and out.dtype == np.uint8 and out.std() > 10
        g = p.ground()
        seen.append(((g["crack"] > 0.3).mean(), g["wet"].mean()))
    cracked, wet = zip(*seen)
    assert cracked[0] < 0.01 < cracked[1] < cracked[2]
    assert wet[0] > 0.5 > wet[1] > wet[2] and wet[2] < 0.02


def test_a_kick_breaks_soft_ground_and_the_cracks_run_out_from_it():
    p, share = MudPlain(W, H, samples=1), []
    for age in (0.02, 0.5):
        p.render(EYE, 0.0, 0.15, kicks=[(0.0, 7.0, age, 1.0)])
        share.append((p.ground()["crack"] > 0.3).mean())
        assert _around(p, "height", 0.0, 7.0, 2).mean() < _around(p, "height", 0.36, 7.0, 2).mean()          # a pit with a rim
    p.render(EYE, 0.0, 0.15)
    before = (p.ground()["crack"] > 0.3).mean()
    assert before <= share[0] < share[1]


def test_a_bubble_swells_bursts_and_leaves_a_ring():
    p, high = MudPlain(W, H, samples=1), []
    for since in (0.05, 0.44, 0.50):
        p.render(EYE, 0.0, 0.0, bubbles=[(0.2, 7.0, since, 0.45)])
        high.append(_around(p, "height", 0.2, 7.0, 3).mean())
    assert high[1] > high[0] + 0.12 and high[2] < high[0]
    p.render(EYE, 0.0, 1.0)
    hard = p.ground()["height"].copy()
    p.render(EYE, 0.0, 1.0, bubbles=[(0.2, 7.0, 0.44, 0.45)])
    assert np.abs(p.ground()["height"] - hard).max() < 0.02                                                  # nothing swells in a dry crust
    dark = p.render(EYE, 0.0, 1.0).astype(int)
    lit = p.render(EYE, 0.0, 1.0, bubbles=[(0.2, 7.0, 0.46, 0.45)]).astype(int)
    assert (lit - dark).max() > 60                                                                           # but the cracks there light up


def test_a_snare_lifts_the_plates_and_a_ghost_note_less():
    p = MudPlain(W, H, samples=1)
    p.render(EYE, 0.0, 1.0)
    still, moved = p.ground()["height"].copy(), []
    for hard in (0.38, 1.0):
        p.render(EYE, 0.0, 1.0, jolts=[(0.0, 7.0, 0.1, hard)])
        moved.append((p.ground()["height"] - still).max())
    assert moved[1] > 0.05 and moved[1] > 2.0 * moved[0]
    soft = _layer([_hit(1.0, 38, 90), _hit(1.5, 38, 34)], snare=_drum(38)).snares(1.6)
    assert soft[0][3] == 1.0 and soft[1][3] == pytest.approx(34 / 90)


def test_the_solo_draws_a_river_where_its_note_is():
    song = _layer(note=60, level=1.0, low=48, high=72)
    where, dyes = song.river(4.0)
    assert where.shape == (RIVER, 2) and dyes.shape == (RIVER, 3)
    assert np.allclose(where[:, 0], 0.0, atol=1e-6) and where[:, 1].min() > 0.1
    assert _layer(note=72, level=1.0, low=48, high=72).river(4.0)[0][0, 0] > 0.8
    assert _layer(note=60, low=48, high=72).river(4.0)[0][:, 1].max() == 0.0                                 # silence draws nothing
    p = MudPlain(W, H, samples=1)
    p.render(EYE, 0.0, 1.0, river=where, dyes=dyes, pen=2.7)
    assert _around(p, "river", 0.0, 6.5, 1).min() > 0.9 and _around(p, "river", 0.6, 6.5, 1).max() == 0.0
    assert p.ground()["river"][p.place(0.0, 9.0, EYE)[0]].max() == 0.0                                       # not beyond the pen


def test_a_leap_bends_the_river_and_a_vibrato_keeps_its_colour():
    song = _layer(low=48, high=72, level=1.0)
    song.note = lambda t: 50.0 if t < 3.0 else 70.0
    x = song.river(4.0)[0][:, 0]
    assert x.max() - x.min() > 1.3 and np.abs(np.diff(x)).max() < 0.1
    assert len(np.unique(np.round(song.river(4.0)[1], 3), axis=0)) <= 8                                      # two colours and the blend between
    only = _layer(low=48, high=72, level=1.0, scale=[4, 11])
    assert [only._nearest(v) for v in (70.2, 65.0, 52.4)] == [71, 64, 52]
    wavy = _layer(low=48, high=72, level=1.0)
    wavy.note = lambda t: 60.7 if np.sin(t * 34.0) > -0.6 else 60.3                                          # 60 now and then
    assert np.ptp(wavy.river(4.0)[1], axis=0).max() < 1e-6


def test_a_longer_bar_is_a_longer_stretch_of_ground_and_the_kick_lands_on_its_line():
    beats = np.arange(0, 40) * 0.5
    grid = RhythmGrid.from_beats(beats, downbeats=beats[[0, 5, 10, 16, 22, 27, 32]])
    song = _layer([_hit(float(beats[10]))], grid=grid, kick=_drum(36))
    lines = np.diff([z for z in song.bars(float(beats[5])) if z >= KICK])                                    # from the first bar on
    assert lines[1] == pytest.approx(lines[0]) and lines[2] / lines[1] == pytest.approx(6 / 5)               # 5, 5 and 6 beats
    assert song.kicks(5.1)[0][1] == pytest.approx(song.way(5.0) + KICK)
    assert min(abs(z - song.kicks(5.1)[0][1]) for z in song.bars(5.1)) < 1e-6


def test_it_dries_between_two_bars():
    song = _layer(dries=[2, 4])                                                                              # bars of 2 s
    assert [song.dry(t) for t in (0.0, 2.0, 4.0, 6.0, 9.0)] == pytest.approx([0.0, 0.0, 0.5, 1.0, 1.0])
    assert _layer(dry=0.3).dry(5.0) == pytest.approx(0.3)


def test_a_frame_is_the_same_whatever_was_drawn_before():
    notes = [_hit(t) for t in (0.5, 1.5, 2.5)] + [_hit(1.0, 38), _hit(2.0, 38)]
    spec = dict(kick=_drum(36), snare=_drum(38), dries=[1, 3], note=60, level=0.8)
    a, b = _layer(notes, **spec), _layer(notes, **spec)
    for t in (3.0, 0.4, 1.7):
        a.frame_at(t)
    assert np.array_equal(a.frame_at(2.6), b.frame_at(2.6))


@pytest.mark.parametrize("spec", [{"low": 60, "high": 60}, {"dries": [4, 4]}, {"dries": [1, 3], "dry": 0.5}])
def test_what_makes_no_sense_is_refused(spec):
    with pytest.raises(ValueError):
        _layer(**spec)
