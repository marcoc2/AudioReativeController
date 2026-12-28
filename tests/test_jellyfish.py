"""jellyfish: a bell of dark iridescent glass and its tentacles, that swims up a stroke at a time."""
import numpy as np
import pytest

from core.jellyfish import N, TENTACLES, anatomy, squeeze, surge, tree
from core.rhythm.grid import RhythmGrid
from core.rhythm.midi_reader import MidiNote

try:
    from core import gpu
    gpu.context()
except Exception as e:                                                  # pragma: no cover
    pytest.skip(f"no GPU: {e}", allow_module_level=True)

from core.jellyfish import Jellyfish
from core.video.jellyfish import RUN, JellyfishLayer

W, H, FPS = 135, 240, 30
GRID = RhythmGrid(bpm=120.0)                                            # a bar is two seconds


def _hit(t, pitch=36, velocity=90):
    return MidiNote(time=t, pitch=pitch, velocity=velocity, channel=0, duration=0.1, track="drums", track_index=0)


def _drum(pitch):
    return {"track": "drums", "notes": [pitch]}


def _layer(notes=(), grid=GRID, **spec):
    return JellyfishLayer({"samples": 1, **spec}, list(notes), W, H, FPS, grid=grid)


def _rim(b, force=1.0):
    p = anatomy(b, force)[0][N // 2]
    return float(np.hypot(p[:, 0], p[:, 2]).mean())


def test_the_stroke_closes_fast_opens_slowly_and_never_stops():
    b = np.linspace(0.0, 3.0, 601)
    c = squeeze(b)
    assert c.min() == pytest.approx(0.0, abs=1e-3) and c.max() == pytest.approx(1.0, abs=1e-3)
    assert np.argmax(c[:200]) / 200 < 0.3 and np.abs(np.diff(c)).max() < 0.04                   # and there is no jump between strokes
    assert np.abs(surge(b[:-200]) - surge(b[200:])).max() < 1e-9
    wide, tight = _rim(0.10), _rim(0.45)
    assert tight < 0.75 * wide and _rim(1.10) == pytest.approx(wide, abs=0.02)
    assert _rim(0.45, 0.3) > tight + 0.1                                                         # a weak stroke squeezes less


def test_the_squeeze_goes_on_down_the_tentacles():
    def wide(b, row):
        p = anatomy(b)[0][N + 1 + row, :TENTACLES * 8].reshape(TENTACLES, 8, 3).mean(1)
        return float(np.hypot(*(p - p.mean(0))[:, [0, 2]].T).mean())
    at = np.linspace(0.0, 1.0, 41)[:-1]
    narrow = [at[np.argmin([wide(b, row) for b in at])] for row in (4, 70, 140)]
    assert narrow[0] < narrow[1] < narrow[2]


def test_the_animal_is_whole_and_each_box_holds_the_two_below_it():
    p, n = anatomy(0.4, 1.0, 3.0, 1.0)
    assert p.shape == n.shape == (2 * (N + 1), N, 3) and np.isfinite(p).all() and np.isfinite(n).all()
    assert np.linalg.norm(n[:N + 1], axis=-1).min() > 0.99
    assert n[0, :, 1].min() > 0.9                                                                 # the crown looks up
    b, k = tree(p), 2 * N * N
    i = np.arange(1, k)
    for child in (2 * i, 2 * i + 1):
        assert (b[i, 0, :3] <= b[child, 0, :3]).all() and (b[i, 1, :3] >= b[child, 1, :3]).all()
    assert len(np.unique(b[k:, 0, 3] * N + b[k:, 1, 3])) == k


def test_the_film_colours_the_bell_and_nothing_is_drawn_at_random():
    sea = Jellyfish(W, H)
    still = dict(b=0.3, neon=0.0, heart=0.0, rays=0.0)
    film, plain = sea.render(**still), sea.render(film=0.0, **still)
    assert film.shape == (H, W, 3) and film.dtype == np.uint8 and film.std() > 5
    many = lambda im: float((im[30:130].astype(float).max(-1) - im[30:130].min(-1)).max(1).mean())            # noqa: E731
    assert many(film) > many(plain) + 10
    assert (sea.render(**still) == film).all()


def test_the_water_sinks_past_as_it_climbs():
    song = _layer()
    risen = [song.risen(t) for t in np.arange(0.0, 6.0, 0.1)]
    assert (np.diff(risen) > 0).all() and risen[20] - risen[0] == pytest.approx(1.1, abs=0.01)
    # what drifts in the water, and only that, is found further down after each step up
    sea = Jellyfish(W, H, 1)
    seen = [sea.render(climb=0.08 * k, size=1e-3, rays=0.0).astype(float).sum(-1) for k in range(7)]
    drift = [np.clip(im - np.median(seen, axis=0), 0, None) for im in seen]
    fit = [sum(float((a[10:-10] * b[10 + s:H - 10 + s]).sum()) for a, b in zip(drift, drift[1:])) for s in range(-10, 11)]
    assert 3 <= int(np.argmax(fit)) - 10 <= 6                           # the middle layer: 0.08 * 0.8 half widths = 4.3 pixels


def test_a_kick_runs_from_the_crown_down_the_tentacles():
    song = _layer([_hit(1.0), _hit(1.3, velocity=45)], run=_drum(36))
    assert song.runs(0.99) == []
    where = [song.runs(1.0 + RUN * k)[0][0] for k in (0.0, 0.3, 0.8)]
    assert where[0] < 0.2 < where[1] < where[2] and where[2] > 2.0
    assert song.runs(1.3)[1][1] == pytest.approx(0.5 * song.runs(1.0)[0][1])
    assert song.runs(1.3 + 1.2 * RUN) == []


@pytest.mark.parametrize("gesture, pitch", [("run", 36), ("flash", 38), ("glint", 42), ("burst", 49)])
def test_each_drum_shows_in_the_frame_it_is_hit(gesture, pitch):
    hit, still = _layer([_hit(1.0, pitch)], **{gesture: _drum(pitch)}), _layer()
    assert (hit.frame_at(0.96) == still.frame_at(0.96)).all()
    moved = np.abs(hit.frame_at(1.0 + 2 / FPS).astype(int) - still.frame_at(1.0 + 2 / FPS)).max(-1)
    assert (moved > 30).sum() > 3


def test_a_higher_note_lights_the_tentacles_nearer_the_bell():
    low, high = _layer(note=50, level=1.0, low=50, high=70).band(1.0), _layer(note=70, level=1.0, low=50, high=70).band(1.0)
    assert high[0] == pytest.approx(1.2) and low[0] == pytest.approx(2.25) and low[1] == 1.0


def test_wrong_settings_are_refused():
    with pytest.raises(ValueError, match="high must be above low"):
        _layer(low=70, high=60)
    with pytest.raises(ValueError, match="stroke"):
        _layer(stroke=0)
