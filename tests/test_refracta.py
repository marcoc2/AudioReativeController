"""refracta: a ribbon of dark iridescent glass, ray traced, that the music lights, opens and winds."""
import numpy as np
import pytest

from core.refracta import FILM_MAX, NU, NV, boxes, film_table, normals_of, ribbon, weights
from core.rhythm.grid import RhythmGrid
from core.rhythm.midi_reader import MidiNote

try:
    from core import gpu
    gpu.context()
except Exception as e:                                                  # pragma: no cover
    pytest.skip(f"no GPU: {e}", allow_module_level=True)

from core.refracta import Refracta
from core.video.refracta import RUN, SHAPES, RefractaLayer

W, H, FPS = 160, 200, 30
GRID = RhythmGrid(bpm=120.0)                                            # a bar is two seconds


def _hit(t, pitch=36, velocity=90):
    return MidiNote(time=t, pitch=pitch, velocity=velocity, channel=0, duration=0.1, track="drums", track_index=0)


def _drum(pitch):
    return {"track": "drums", "notes": [pitch]}


def _layer(notes=(), grid=GRID, **spec):
    return RefractaLayer({"samples": 1, **spec}, list(notes), W, H, FPS, grid=grid)


@pytest.fixture(scope="module")
def glass():
    return Refracta(W, H, supersample=2)


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_is_whole_and_fits_the_picture(shape):
    p = ribbon(**shape)
    assert p.shape == (NU + 1, NV, 3) and np.isfinite(p).all() and np.isfinite(normals_of(p)).all()
    assert np.hypot(p[..., 0], p[..., 2]).max() < 2.0 and np.abs(p[..., 1]).max() < 1.7
    assert np.linalg.norm(np.ptp(p[0], axis=0)) < 0.02 and np.linalg.norm(np.ptp(p[-1], axis=0)) < 0.02       # it ends in points


def test_each_box_holds_the_two_below_it():
    b, n = boxes(ribbon()), NU * NV
    i = np.arange(1, n)
    for child in (2 * i, 2 * i + 1):
        assert (b[i, 0, :3] <= b[child, 0, :3]).all() and (b[i, 1, :3] >= b[child, 1, :3]).all()
    cells = b[n:, 0, 3] * NV + b[n:, 1, 3]
    assert len(np.unique(cells)) == n                                                          # each cell is in one leaf


def test_the_film_is_plain_glass_when_it_has_no_thickness_and_coloured_when_it_has():
    assert weights(np.arange(400.0, 700.0, 10.0)).sum(0) == pytest.approx([1, 1, 1])
    t = film_table()
    assert t[-1, 0] == pytest.approx([0.0426] * 3, abs=0.002)                                  # ((1.52 - 1) / (1.52 + 1))^2
    assert -0.05 < t.min() and t.max() < 1.05
    at = int(280.0 / FILM_MAX * t.shape[1])
    assert np.ptp(t[-1, at]) > 0.03
    assert np.abs(t[-1, at] - t[60, at]).max() > 0.03                                          # and another colour from the side


def _colour(im):
    im = im.astype(float)
    return float((im.max(-1) - im.min(-1)).mean())


def test_film_and_dispersion_each_bring_colour(glass):
    quiet = dict(neon=0.0, lamp_a=(1, 1, 1), lamp_b=(1, 1, 1), turn=3.3)
    plain, split = glass.render(film=0.0, dispersion=0.0, **quiet), glass.render(film=0.0, **quiet)
    film = glass.render(dispersion=0.0, **quiet)
    assert plain.shape == (H, W, 3) and plain.dtype == np.uint8 and plain.std() > 5
    assert _colour(split) > _colour(plain) + 0.5 and _colour(film) > _colour(plain) + 3.0
    assert (glass.render(dispersion=0.0, **quiet) == film).all()                               # nothing is drawn at random
    assert glass.render(turn=3.3, dark=0.2).mean() > glass.render(turn=3.3, dark=6.0).mean()


def test_a_kick_runs_along_the_edge():
    song = _layer([_hit(1.0), _hit(1.2, velocity=45)], pulse=_drum(36))
    assert song.pulses(0.99) == []
    where = [song.pulses(1.0 + RUN * k)[0][0] for k in (0.0, 0.5, 1.0)]
    assert where[0] < -0.9 and where[0] < where[1] < where[2] and where[2] > 0.95
    assert song.pulses(1.2)[1][1] == pytest.approx(0.5 * song.pulses(1.0)[0][1])               # half as hard, half as bright
    assert song.pulses(1.2 + 2.0 * RUN) == []


@pytest.mark.parametrize("gesture, pitch", [("pulse", 36), ("flash", 38), ("glint", 42), ("burst", 49)])
def test_each_drum_shows_in_the_frame_it_is_hit(gesture, pitch):
    hit, still = _layer([_hit(1.0, pitch)], **{gesture: _drum(pitch)}), _layer()
    assert (hit.frame_at(0.96) == still.frame_at(0.96)).all()
    moved = np.abs(hit.frame_at(1.0 + 2 / FPS).astype(int) - still.frame_at(1.0 + 2 / FPS)).max(-1)
    assert (moved > 40).sum() > 15


def test_the_voice_opens_it_the_bass_fills_it_and_a_phrase_winds_it():
    quiet, loud = _layer(level=0.0, thick=0.0), _layer(level=1.0, thick=1.0)
    assert loud.shape(1.0)["height"] > quiet.shape(1.0)["height"] and loud.shape(1.0)["thick"] > 2 * quiet.shape(1.0)["thick"]
    turns = [quiet.shape(t)["turns"] for t in (0.5, 5.9, 7.0, 8.1)]                            # the phrase is 8 s, its last bar winds
    assert turns[0] == turns[1] == SHAPES[0]["turns"] and turns[3] == SHAPES[1]["turns"]
    assert turns[3] < turns[2] < turns[0]
    low, high = _layer(note=50, level=1.0, low=50, high=70).bead(1.0), _layer(note=70, level=1.0, low=50, high=70).bead(1.0)
    assert low[0] == pytest.approx(-0.8) and high[0] == pytest.approx(0.8)


def test_the_chord_gives_the_colours_and_a_tense_one_more_bands():
    def song(*pitches):
        ns = [MidiNote(time=0.0, pitch=p, velocity=90, channel=0, duration=4.0, track="organ", track_index=0) for p in pitches]
        return _layer(ns, harmony={"track": "organ"}).chord(1.0)
    c, g, tense = song(60, 64, 67), song(67, 71, 74), song(60, 61, 66, 71)
    assert np.abs(c["root"] - g["root"]).max() > 0.3 and c["nm"] != pytest.approx(g["nm"])
    assert tense["tense"] > c["tense"] + 0.3


def test_low_above_high_is_refused():
    with pytest.raises(ValueError, match="high must be above low"):
        _layer(low=70, high=60)
