"""The travelling camera (core/flight.py), the wall it flies over (core/mural.py) and the reel (tools/effect_reel.py)."""
import math

import numpy as np
import pytest

from core.flight import Flight
from core.mural import window
from core.rhythm.grid import RhythmGrid
from tools.effect_reel import check, frames_of, merged, scene_of

KEYS = [{"at": 0, "eye": [0, 0, 4], "to": [0, 0, 0], "lens": 2.0}, {"at": 1, "eye": [2, 1, 3], "to": [1, 0, 0], "roll": 90}, {"at": 2, "eye": [5, 0, 2]}]


def test_the_camera_is_at_its_keys_on_their_bars_and_never_stops_between():
    grid = RhythmGrid(bpm=120.0)                                   # a bar is two seconds
    fly = Flight({"from": 5, "keys": KEYS}, grid)
    for key in KEYS:
        v = fly(8.0 + 2.0 * key["at"])
        assert np.allclose(v.eye, key["eye"], atol=1e-6)
    v = fly(10.0)
    assert v.lens == pytest.approx(2.0) and v.roll == pytest.approx(math.pi / 2)       # what a key leaves out is kept
    assert np.allclose(fly(12.0).to, [1, 0, 0], atol=1e-6)
    path = np.array([fly(8.0 + k / 60).eye for k in range(-12, 252)])
    speed = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert speed.min() > 0.2 * speed.mean() and np.abs(np.diff(speed)).max() < 0.05 * speed.mean()     # smooth, past its ends too


def test_a_camera_leans_clockwise_and_its_knobs_are_the_same_path():
    fly = Flight({"keys": KEYS})
    r, u, f = fly.at_bars(0.0).axes()
    assert np.allclose(r, [1, 0, 0]) and np.allclose(u, [0, 1, 0]) and np.allclose(f, [0, 0, -1])
    r, u, f = fly.at_bars(1.0).axes()
    assert abs(np.dot(r, u)) < 1e-9 and r[1] < -0.8                                    # its right hand points down
    knobs = fly.knobs()
    assert knobs["u_flown"](0.7) == 1.0 and knobs["u_eye_x"](0.7) == fly(0.7).eye[0] and knobs["u_roll"](0.7) == fly(0.7).roll


@pytest.mark.parametrize("keys", [None, KEYS[:1], [{"at": 0, "eye": [0, 0, 1]}, KEYS[1]], [KEYS[1], KEYS[0]], [KEYS[0], {"at": 1, "zoom": 2}]])
def test_a_wrong_path_is_told(keys):
    with pytest.raises(ValueError, match="camera"):
        Flight({"keys": keys})


def test_the_window_holds_all_the_camera_sees():
    view = Flight({"keys": KEYS}).at_bars(0.6)
    aspect = 9 / 16
    (x, y), tall = window(view, aspect)
    r, u, f = view.axes()
    for sx in (-1, 0.3, 1):
        for sy in (-1, 0.2, 1):
            d = f * view.lens + r * sx + u * sy / aspect
            p = np.array(view.eye) + d * (-view.eye[2] / d[2])
            assert abs(p[0] - x) < tall * aspect / 2 and abs(p[1] - y) < tall / 2


def test_the_eyes_become_a_wall_the_camera_flies_over():
    pytest.importorskip("moderngl")
    from core.eyes import EyesSystem
    eyes = EyesSystem(135, 240, rows=5, seed=3, supersample=1)
    flat = eyes.render(1.0)
    fly = Flight({"keys": [{"at": 0, "eye": [0, 0, 4], "to": [0, 0.5, 0], "lens": 1.6}, {"at": 1, "eye": [9, 6, 2], "to": [9, 7, 0]}]})
    a, b = eyes.render(1.0, view=fly.at_bars(0.0)), eyes.render(1.0, view=fly.at_bars(1.0))
    assert a.shape == flat.shape and a.std() > 20 and b.std() > 20
    assert np.abs(a.astype(int) - b).mean() > 15                                       # another part of the wall
    c = eyes.render(1.0, view=fly.at_bars(0.004))
    assert np.abs(a.astype(int) - c).mean() < 0.4 * np.abs(a.astype(int) - b).mean()   # it goes there without a jump
    assert np.array_equal(eyes.render(1.0), flat)                                      # and without a camera all is as it was


@pytest.mark.parametrize("file, eye, to", [
    ("vocal_cathedral_arc", [0.3, -0.3, 1.0], [0, 0.2, 9]), ("stained_glass_arc.glsl", [0.6, 0.4, -1.2], [0, 0, 0]), ("hex_city_arc", [1, -2, 5], [0, 2, 0]), ("lotus_arc", [-1, -0.5, 1.8], [0, 0, 0]),
    ("opart_room_arc.glsl", [-0.5, -0.4, -1.6], [0, 0, 0.5]), ("chord_molecule_arc.glsl", [2, 1, -4], [0, 0, 0]), ("sphere_stage_arc.glsl", [-2, 0.6, -4], [0, 0.7, 0]),
    ("stem_totems_arc.glsl", [0.2, 0.9, -0.5], [0, 1.1, 2]), ("hive_arc", [-2, -2, 4], [0, 0.2, 0]), ("harmonograph_arc.glsl", [2, 1, -3], [0, 0, 0]),
    ("squiggles_arc", [0.4, 1.2, -2.2], [0, 0, 2]), ("strings_arc", [0.4, 0.3, 1.2], [0, 0, 0]), ("die_shot_arc", [0.4, 0.3, 0], [0, 0, 2.5]),
    ("opart_corridor_arc.glsl", [0.4, 0.3, 0], [0, 0, 2.5]), ("ring_maze_arc.glsl", [0.8, 0.4, 0.9], [0, 0, 0]), ("mandelbulb_arc.glsl", [1, 1, 2], [0, 0, 0]),
    ("menger_arc.glsl", [0.5, 0.4, 2], [0, 0, 0]), ("mandelbox_arc.glsl", [1, 1, 1.2], [0, 0, 0]), ("julia4d_arc.glsl", [1.5, 0.6, 1.5], [0, 0, 0]),
    ("metaballs_arc.glsl", [2, 1, 2], [0, -0.4, 0]), ("marbles_arc.glsl", [-2, 1, 2.4], [0, 0.2, 0]), ("bolhas_arc.glsl", [0.6, 0.9, 0.3], [0.2, 1.1, 1.1]),
    ("voxel_glyph_arc", [8, -4, 16], [0, 0, 0]), ("kifs_acorde_arc.glsl", [1.2, 0.8, 1.2], [0, 0, 0]), ("tunel_arc.glsl", [0.2, 0.2, 0], [0, 0, 1.6]),
    ("moire_led_arc.glsl", [0.4, 0.3, 0], [0, 0, 2])])
def test_a_shader_flies(file, eye, to):
    pytest.importorskip("moderngl")
    from core.shadertoy import uniforms_of
    from core.video.layers import ShadertoyLayer, _ShadertoySource
    assert not {"u_flown", "u_eye_x", "u_roll"} & {u["name"] for u in uniforms_of(f"shaders/shadertoy/{file}")}
    spec = {"file": f"shaders/shadertoy/{file}", "uniforms": {"u_bar": 5.3, "u_chord": 12848, "u_play": 0.7}}
    grid = RhythmGrid(bpm=120.0)
    keys = [{"at": 0, "eye": eye, "to": to, "lens": 1.2}, {"at": 1, "eye": np.add(eye, 0.4).tolist(), "to": to}]
    if "city" not in file and "cathedral" not in file and "glass" not in file:
        spec["uniforms"] = {k: v for k, v in spec["uniforms"].items() if k in {u["name"] for u in uniforms_of(spec["file"])}}
        spec["uniforms"].update({"u_n1": 1.0, "u_n4": 1.0} if "metaballs" in file else {"u_l0": 0.9, "u_l1": 0.9} if "moire" in file else {})
    shot = lambda t, **more: _ShadertoySource(ShadertoyLayer({**spec, **more}, [], 90, 160, 30, grid=grid)).frame_at(t).astype(int)     # noqa: E731
    still, a, b = shot(0.0), shot(0.0, camera={"keys": keys}), shot(0.0, camera={"from": 0, "keys": keys})
    assert np.abs(still - a).mean() > 1 and np.abs(a - b).mean() > 1


def test_the_led_stage_flies_and_keeps_its_bands_own_camera():
    pytest.importorskip("moderngl")
    from core.shadertoy import uniforms_of
    names = {u["name"] for u in uniforms_of("shaders/shadertoy/led_stage_arc.glsl")}
    assert {"u_lens", "u_eye_x", "u_to_z"} <= names and not {"u_flown", "u_focal", "u_roll"} & names
    assert "u_fly" in {u["name"] for u in uniforms_of("shaders/shadertoy/tunel_arc.glsl")}                 # a knob of its own, not the camera's


def test_a_flat_picture_is_flown_over():
    pytest.importorskip("moderngl")
    from core.video.layers import build_compositor
    inner = {"source": "shadertoy", "file": "shaders/shadertoy/opart_room_arc.glsl"}
    keys = [{"at": 0, "eye": [0, 0, 1.78], "to": [0, 0, 0], "lens": 1.78}, {"at": 1, "eye": [0.5, -0.8, 1.0], "to": [0.2, 0, 0]}]
    build = lambda **more: build_compositor(None, {"layers": [{**inner, **more}]}, [], 90, 160, fps=30, grid=RhythmGrid(bpm=120.0))          # noqa: E731
    flown = build(source="flight", layer=inner, camera={"keys": keys}, relief=0.0, blur=0.0, size=1.0)
    flat, front, side = (build().frame_at(0.0).astype(int), *(flown.frame_at(t).astype(int) for t in (0.0, 1.9)))
    middle = np.s_[60:100, 25:65]
    assert np.abs(flat[middle] - front[middle]).mean() < 0.5 * np.abs(flat[::-1][middle] - front[middle]).mean()        # from straight before it: itself, the right way up
    assert np.abs(front - side).mean() > 10
    for wrong in ({"layer": None}, {"camera": None}, {"shape": "round"}):
        with pytest.raises(ValueError, match="flight"):
            build(**{"source": "flight", "layer": inner, "camera": {"keys": keys}, **wrong})


def test_the_native_layers_take_the_camera_too():
    pytest.importorskip("moderngl")
    from core.video.layers import build_compositor
    for layer, keys in (({"source": "spinor", "supersample": 1}, [{"at": 0, "eye": [3, 1, 3], "to": [0, 0, 0], "lens": 3.0}, {"at": 1, "eye": [-3, -1, 3]}]),
                        ({"source": "mud"}, [{"at": 0, "eye": [-0.4, 0.7, 0], "to": [0, 0, 3], "lens": 1.5}, {"at": 1, "eye": [0.5, 1.6, 0], "to": [0, -0.8, 3], "roll": 15}])):
        build = lambda **more: build_compositor(None, {"layers": [{**layer, **more}]}, [], 90, 160, fps=30, grid=RhythmGrid(bpm=120.0))      # noqa: E731, B023
        still, flown = build().frame_at(0.1).astype(int), build(camera={"keys": keys})
        a, b = flown.frame_at(0.1).astype(int), flown.frame_at(1.9).astype(int)
        assert np.abs(still - a).mean() > 1 and np.abs(a - b).mean() > 3, layer


def test_a_chords_notes_one_by_one():
    from core.video.layers import _music_knob
    from core.rhythm.midi_reader import MidiNote
    notes = [MidiNote(time=s, pitch=p, velocity=100, channel=0, duration=0.9, track="keys") for s, chord in ((0.0, (48, 52, 55)), (1.0, (50, 53, 57))) for p in chord]
    knob = lambda **how: _music_knob("x", {"struck": {"track": "keys"}, **how}, notes, None, None, None)                       # noqa: E731
    assert [knob(part="pitch", k=k)(0.5) for k in range(3)] == [48, 52, 55] and knob(part="pitch", k=0)(1.5) == 50
    holds = knob(part="has", note=4, release=0.4)
    assert holds(0.5) == 1.0 and holds(1.2) == pytest.approx(0.5) and holds(1.5) == 0.0


def test_a_shader_without_a_camera_says_so():
    pytest.importorskip("moderngl")
    from core.video.layers import ShadertoyLayer
    with pytest.raises(ValueError, match="u_flown"):
        ShadertoyLayer({"file": "shaders/shadertoy/ising_domains_arc", "camera": {"keys": KEYS}}, [], 64, 64, 30, grid=RhythmGrid(bpm=120.0))


def test_the_reel_cuts_on_the_first_frame_of_a_bar_and_loses_none():
    grid = RhythmGrid(bpm=127.0, start_offset=0.019)
    blocks = [{"bars": [55, 57]}, {"bars": [58, 59]}, {"bars": [60, 61]}]
    start, places = frames_of(blocks, grid, 60)
    assert start == pytest.approx(grid.bar_start(54)) and places[0][0] == 0
    for (a, n), (b, _), block in zip(places, places[1:], blocks[1:]):
        assert a + n == b
        assert start + (b - 1) / 60 < grid.bar_start(block["bars"][0] - 1) <= start + b / 60 + 1e-9
    with pytest.raises(SystemExit, match="followed"):
        check({"blocks": [{"bars": [1, 2]}, {"bars": [4, 5]}]})


def test_a_block_can_hold_its_effect_and_fly_over_a_flat_one():
    layer, = scene_of({"bars": [5, 6], "layer": {"source": "ink", "key": 1}, "flat": {"relief": 0.2}, "camera": {"keys": KEYS}})["video"]["layers"]
    assert layer["source"] == "flight" and layer["layer"] == {"source": "ink", "key": 1} and layer["camera"]["from"] == 5 and layer["relief"] == 0.2
    below, dome = scene_of({"bars": [5, 6], "scene": "examples/uni_sphere_stage.yaml", "below": {"cues": [[1, 0, 2]]}, "camera": {"keys": KEYS}})["video"]["layers"]
    assert below["cues"] == [[1, 0, 2]] and "camera" not in below and "camera" in dome


def test_a_block_is_its_scene_changed_and_without_the_meters():
    scene = scene_of({"bars": [64, 65], "scene": "examples/uni_hex_city.yaml", "set": {"uniforms": {"u_form": 0, "u_cut": None}}, "camera": {"keys": KEYS}})
    layer, = scene["video"]["layers"]
    assert layer["uniforms"]["u_form"] == 0 and "u_cut" not in layer["uniforms"] and "u_kick_t" in layer["uniforms"]
    assert layer["camera"]["from"] == 64
    assert merged({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}


def test_a_reels_labels_number_every_block_over_its_own_frames():
    from tools.effect_reel import label_filter, labels_of
    reel = {"song": "input/uni/uni_mix.wav", "number_from": 31,
            "blocks": [{"scene": "examples/uni_hex_city.yaml", "bars": [1, 2]}, {"layer": {"source": "shadertoy", "file": "x/tunel_arc.glsl"}, "bars": [3, 4]}]}
    labels = labels_of(reel, [(0, 114), (114, 113)])
    assert labels == [(31, "hex city", "bars 1-2", 0, 113), (32, "tunel", "bars 3-4", 114, 226)]
    written = label_filter(labels, 960)
    assert written.count("between(n,0,113)") == 3 and written.count("between(n,114,226)") == 3


def test_a_reel_can_be_conducted_by_somebody_else():
    from tools.effect_reel import conducted
    rules = [{"from": {"track": "drums", "notes": [36]}, "to": {"track": "solo"}}]
    scene = {"a": {"since": {"track": "drums", "notes": [36]}}, "b": [{"hits": {"track": "drums", "notes": [38]}}], "c": 1}
    assert conducted(scene, rules) == {"a": {"since": {"track": "solo"}}, "b": [{"hits": {"track": "drums", "notes": [38]}}], "c": 1}
