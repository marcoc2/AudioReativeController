"""The camera shots of a Blender layer (core/blender/camera.py)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from core.blender import camera

GRID = SimpleNamespace(downbeats=np.arange(0.0, 40.0, 2.0))     # a bar every 2 s, bar 1 at 0 s


def _pose(chans, frame):
    loc = [next(c for c in chans if c["path"] == "location" and c["index"] == i)["values"][frame] for i in range(3)]
    rot = [next(c for c in chans if c["path"] == "rotation_euler" and c["index"] == i)["values"][frame] for i in range(3)]
    return np.array(loc), np.array(rot)


def test_look_at_points_the_camera_at_its_target():
    # in front (-Y), level: straight ahead along +Y, the camera upright
    assert np.allclose(camera.look_at([0, -5, 1], [0, 0, 1]), [math.pi / 2, 0, 0], atol=1e-9)
    # from the right (+X): it looks along -X, a quarter turn about Z
    assert np.allclose(camera.look_at([5, 0, 1], [0, 0, 1]), [math.pi / 2, 0, math.pi / 2], atol=1e-9)
    # from above: it looks down
    assert np.allclose(camera.look_at([0, 0, 5], [0, 0, 0])[0], 0.0, atol=1e-9)


def test_a_shot_stands_where_it_says():
    pos, rot = camera.place({"target": [1, 2, 1], "azimuth": 0, "elevation": 0, "distance": 4})
    assert np.allclose(pos, [1, -2, 1])
    pos, _ = camera.place({"target": [0, 0, 0], "azimuth": 90, "elevation": 30, "distance": 2})
    assert np.allclose(pos, [math.sqrt(3), 0, 1], atol=1e-9)


def test_cuts_every_two_bars_and_turns_slowly_within_a_shot():
    shots = [{"target": [0, 0, 1], "azimuth": 0, "elevation": 0, "distance": 4},
             {"target": [0, 0, 1], "azimuth": 90, "elevation": 0, "distance": 4}]
    times = np.arange(0.0, 16.0, 0.5)              # bars 1-8
    chans = camera.channels({"camera": "Cam", "every": 2, "turn": 10, "list": shots}, times, GRID)
    assert {c["object"] for c in chans} == {"Cam"} and len(chans) == 6
    p0, _ = _pose(chans, 0)                        # bar 1, the first shot's start: 5 degrees short
    p1, _ = _pose(chans, 7)                        # bar 2, late: still the first shot, turned on
    p2, _ = _pose(chans, 8)                        # bar 3: the cut to the second shot
    a0, a1 = math.degrees(math.atan2(p0[0], -p0[1])), math.degrees(math.atan2(p1[0], -p1[1]))
    assert abs(a0 + 5) < 0.01 and 0 < a1 - a0 < 10
    assert abs(math.degrees(math.atan2(p2[0], -p2[1])) - 95) < 0.01   # the next turns the other way
    p4, _ = _pose(chans, 16)                       # bar 5: the first shot again
    assert np.allclose(p4, p0, atol=1e-4)


def test_from_starts_the_list_at_a_bar():
    shots = [{"target": [0, 0, 1], "azimuth": a, "distance": 4} for a in (0, 120, 240)]
    times = np.array([24.0])                       # bar 13
    chans = camera.channels({"camera": "Cam", "every": 2, "from": 13, "turn": 0, "list": shots}, times, GRID)
    p, _ = _pose(chans, 0)
    assert abs(math.degrees(math.atan2(p[0], -p[1]))) < 0.01


def test_a_shader_films_from_the_same_place():
    from core.video.layers import _music_knob
    spec = {"every": 2, "turn": 10, "list": [{"target": [0, 0, 1], "distance": [6, 4]}, {"target": [1, 0, 2], "azimuth": 90}]}
    times = np.arange(0.0, 11.0, 0.25)
    chans = camera.channels({**spec, "camera": "Cam"}, times, GRID)
    for i, part in enumerate("xyz"):
        knob = _music_knob("u_eye", {"shot": spec, "part": part}, [], grid=GRID)
        want = next(c["values"] for c in chans if c["path"] == "location" and c["index"] == i)
        assert np.allclose([knob(t) for t in times], want, atol=1e-4)
    aim = _music_knob("u_to", {"shot": spec, "part": "to_z"}, [], grid=GRID)
    assert aim(0.1) == spec["list"][0]["target"][2]
    with pytest.raises(ValueError):
        _music_knob("u_eye", {"shot": spec, "part": "roll"}, [], grid=GRID)


def test_a_shot_can_travel_nearer():
    shot = {"target": [0, 0, 1], "distance": [6, 4], "elevation": 0}
    assert [round(float(-camera.place(shot, 0.0, k)[0][1]), 6) for k in (0.0, 0.5, 1.0)] == [6.0, 5.0, 4.0]


def test_a_shot_goes_on_after_the_midi_ends():
    db = np.arange(0.0, 9.0, 2.0)                                   # five bars known, the song longer
    spec = {"every": 3, "from": 4, "list": [{"target": [0, 0, 1], "distance": [4, 10], "turn": 0}]}
    far = lambda t: float(np.linalg.norm(np.subtract(camera.shot_at(spec, db, t)[0], [0, 0, 1])))         # noqa: E731
    assert [far(t) for t in (6.0, 8.0, 10.0, 11.0)] == pytest.approx([4.0, 6.0, 8.0, 9.0])
