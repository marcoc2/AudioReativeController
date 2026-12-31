"""The burning paper (core/video/burn.py, core/burn): what the song asks of a sheet, and, where Chrome and the
clone are, that the same song always burns it the same way."""
import numpy as np
import pytest

from core import burn
from core.rhythm import MidiNote, RhythmGrid
from core.video.burn import BurnLayer, cover, ease

GRID = RhythmGrid(bpm=120.0)                                             # a bar is 2 s
KICK, SNARE, CRASH = 36, 38, 49


def _note(t, pitch):
    return MidiNote(time=t, pitch=pitch, velocity=100, channel=9, duration=0.1, track="drums", track_index=0)


FAR = MidiNote(time=99.0, pitch=0, velocity=1, channel=9, duration=0.1, track="drums", track_index=0)   # the track is there


def _layer(notes=(), size=(64, 96), **spec):
    who = {k: {"track": "drums", "notes": [n]} for k, n in (("light", KICK), ("spark", SNARE), ("tear", CRASH))}
    spec = {"source": "burn", "lasts": 4, **who, **spec}
    return BurnLayer({k: v for k, v in spec.items() if v is not None}, [*notes, FAR], *size, 30, grid=GRID)


def _steps(layer, first=0):
    plan = layer.plan(first)
    return plan, [layer._step(plan, n) for n in range(int(plan["life"] * 60) + 1)]


def test_a_bars_first_kick_lights_and_the_others_fan():
    plan, steps = _steps(_layer([_note(t, KICK) for t in (0.0, 0.5, 1.0, 2.0, 2.5)]))
    assert np.allclose(plan["lights"], [0.0, 2.0]) and np.allclose(plan["fans"], [0.5, 1.0, 2.5])
    assert sum(s["light"] for s in steps) == 2 and steps[0]["light"] == 1
    assert _layer([_note(t, KICK) for t in (0.0, 0.5)], every="hit").plan(0)["fans"].size == 0


def test_every_hit_acts_once_and_on_time():
    times = np.arange(0.21, 7.5, 0.37)
    _, steps = _steps(_layer([_note(float(t), SNARE) for t in times]))
    at = [s["t"] for s in steps if s["sparks"] >= 45 and not s["tears"]]
    assert len(at) == len(times)
    assert np.all(np.abs(np.array(at) - times) < 2.6 / 60)


def test_the_paper_is_lit_with_nobody_playing_and_is_gone_at_the_end():
    plan, steps = _steps(_layer())
    assert plan["lights"].tolist() == [0.0]                              # they play, but not here
    assert len(_layer(light=None).plan(0)["lights"]) == 4                # nobody plays: each bar
    left = [s["left"] for s in steps]
    assert left[0] == 1.0 and left[-1] < 0.01 and np.all(np.diff(left) <= 1e-9)
    assert sum(s["release"] for s in steps) == 1


def test_a_crash_tears_and_a_late_one_lets_go():
    plan, steps = _steps(_layer([_note(3.0, CRASH), _note(7.0, CRASH)]))
    assert np.allclose(plan["tears"], [3.0]) and plan["release"] == pytest.approx(7.0)
    assert [len(s["tears"]) for s in steps if s["tears"]] == [1, 3]
    left = [s["left"] for s in steps]
    assert left[int(3.6 * 60)] < left[int(2.9 * 60)] - 0.1


def test_which_sheet_burns():
    layer = _layer(**{"from": 3})
    assert layer._sheet(0.0) == (0, 2) and layer._sheet(4.0) == (0, 2)   # it hangs there until its bar
    assert layer._sheet(12.0) == (1, 6) and layer._sheet(20.0) == (2, 10)
    assert _layer(repeat=False)._sheet(30.0) == (0, 0)
    windows = _layer(bars=[[2, 5], [11, 14]])
    assert windows._sheet(2.0) == (0, 1) and windows._sheet(20.0) == (0, 10)


def test_once_gone_what_is_behind_is_left_alone():
    below = np.random.default_rng(1).integers(0, 255, (96, 64, 3), np.uint8)
    out = _layer(repeat=False).frame_at_over(below, 8.0)                 # no stage is needed for it
    assert np.array_equal(out, below)


def test_helpers_and_mistakes(tmp_path):
    assert cover(np.zeros((30, 90, 3), np.uint8), 64, 96).shape == (96, 64, 3)
    assert ease(((0, 1.0), (1, 3.0)), 0.5)[0] == pytest.approx(2.0) and ease(((0, 1.0), (1, 3.0)), 9)[0] == 3.0
    with pytest.raises(FileNotFoundError):
        _layer(image=str(tmp_path / "none.png"))
    with pytest.raises(ValueError):
        _layer(every="beat")


def test_a_missing_clone_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_BURN", str(tmp_path))
    with pytest.raises(burn.BurnError, match="git clone"):
        burn.clone()


def _ready():
    try:
        burn.clone(), burn.chrome_exe()
        return True
    except burn.BurnError:
        return False


needs_stage = pytest.mark.skipif(not _ready(), reason="needs Chrome and the clone of burn")


@needs_stage
def test_the_clone_is_the_one_the_patches_fit():
    for name, patches in burn.PATCHES.items():
        text = burn.served(name).decode("utf-8")
        assert all(new in text for _, new in patches)
    with pytest.raises(FileNotFoundError):
        burn.served("../LICENSE")


@needs_stage
def test_a_sheet_burns_the_same_however_it_is_reached():
    size, notes = (90, 160), [_note(0.0, KICK), _note(1.0, SNARE), _note(2.0, KICK), _note(3.0, CRASH)]
    below = np.zeros((160, 90, 3), np.uint8)
    below[...] = (30, 90, 220)
    paper = np.full((60, 60, 3), 200, np.uint8)
    make = lambda: _layer(notes, size, light={"track": "drums", "notes": [KICK]}, repeat=False)  # noqa: E731
    one = make()
    one.images = [paper]
    walked = {k: one.frame_at_over(below, k / 30) for k in range(0, 121)}
    stage = one._stage
    middle = walked[0][60:100, 30:60].astype(int)
    assert abs(middle.mean(axis=2) - middle.mean()).max() < 60 and middle[..., 0].mean() > 100   # the paper, hanging
    assert np.abs(walked[120].astype(int) - walked[0]).mean() > 8         # and then it burns
    apart = lambda a, b: np.abs(a.astype(int) - b).mean()                 # noqa: E731  (the GPU rounds a flake now and then)
    assert np.array_equal(one.frame_at_over(below, 10 / 30), walked[10])  # back in time
    assert apart(one.frame_at_over(below, 60 / 30), walked[60]) < 0.3
    two = make()
    two.images = [paper]
    assert apart(two.frame_at_over(below, 90 / 30), walked[90]) < 1.0     # straight there, on another stage
    del one
    three = make()
    three.images = [paper]
    three.frame_at_over(below, 0.0)
    assert three._stage is stage                                          # the first one's, handed back
    burn.close_all()
