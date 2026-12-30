"""Shadertoy adapter (GPU): skips without a moderngl context."""
import numpy as np
import pytest

from core.rhythm import MidiNote
from core.shadertoy import load, wrap
from core.video.layers import ShadertoyLayer, build_compositor

W, H = 64, 36


def _toy(code, size=(W, H), **kw):
    try:
        from core.shadertoy import Shadertoy
        return Shadertoy(code, *size, **kw)
    except Exception as e:                      # only a missing GPU is a skip; bad GLSL must fail
        if "context" in str(e).lower() or "moderngl" in str(e).lower():
            pytest.skip("no GPU/moderngl context available")
        raise


def test_wrap_declares_what_the_shader_does_not():
    code = "uniform float u_a;\nvoid mainImage(out vec4 c, in vec2 f){ c = vec4(u_a, u_b, 0, 1); }"
    fs = wrap(code, extra=("u_a", "u_b"))
    assert fs.count("uniform float u_a;") == 1 and "uniform float u_b;" in fs
    assert fs.startswith("#version 330")
    with pytest.raises(ValueError):
        wrap("void main(){}")


def test_fragcoord_runs_up_as_on_shadertoy():
    toy = _toy("void mainImage(out vec4 c, in vec2 f){ vec2 uv = f / iResolution.xy; c = vec4(uv, 0.0, 1.0); }")
    out = toy.render(0.0)
    assert out[0, 0, 1] > 240 and out[-1, 0, 1] < 15          # green is uv.y: the top row is y = 1
    assert out[0, 0, 0] < 15 and out[0, -1, 0] > 240          # red is uv.x


def test_a_channel_comes_in_upright():
    img = np.zeros((H, W, 3), np.uint8)
    img[:H // 3, :, 0] = 255                                   # red on top
    img[:, :W // 4, 2] = 255                                   # blue on the left
    toy = _toy("void mainImage(out vec4 c, in vec2 f){ c = texture(iChannel0, f / iResolution.xy); }",
               channels={"image": {0: "frame"}})
    out = toy.render(0.0, frame=img)
    assert np.abs(out.astype(int) - img).max() <= 2


def test_time_and_own_uniforms_reach_the_shader():
    toy = _toy("void mainImage(out vec4 c, in vec2 f){ c = vec4(fract(iTime), u_k, float(iFrame) / 10.0, 1.0); }",
               extra=("u_k",))
    out = toy.render(2.5, u_k=0.25)
    out = toy.render(2.5, u_k=0.25)
    r, g, b = (int(v) for v in out[5, 5])
    assert abs(r - 128) <= 2 and abs(g - 64) <= 2 and abs(b - 26) <= 2


def test_the_example_file_and_its_header(tmp_path):
    shader = load("shaders/shadertoy/arc_lente_kick.glsl")
    assert shader["meta"]["license"] == "MIT" and "mainImage" in shader["image"]
    assert shader["channels"]["image"] == {0: "frame"}
    _toy(shader["image"], extra=("u_kick", "u_bass"), channels=shader["channels"])   # it compiles


def test_layer_is_a_post_op_on_frame_and_the_kick_rushes_its_clock(tmp_path):
    _toy("void mainImage(out vec4 c, in vec2 f){ c = vec4(0); }")
    shader = tmp_path / "clock.glsl"
    shader.write_text("// license: MIT\nvoid mainImage(out vec4 c, in vec2 f){"
                      " c = vec4(texture(iChannel0, f / iResolution.xy).rgb * 0.5, 1.0) + vec4(0, fract(iTime * 0.1), u_k, 0); }")
    notes = [MidiNote(time=1.0, pitch=36, velocity=100, channel=0, duration=0.1, track="kick", track_index=1)]
    spec = {"source": "shadertoy", "file": str(shader), "channel0": "frame",
            "rush": {"hits": {"track": "kick"}, "amount": 4.0, "envelope": 0.5},
            "uniforms": {"u_k": {"hits": {"track": "kick"}, "envelope": 0.5}}}
    layer = ShadertoyLayer(spec, notes, W, H, 30)
    assert layer.is_post
    comp = build_compositor(None, {"layers": [{"source": "solid", "color": [200, 100, 0]}, spec]},
                            notes, W, H, fps=30)
    for f in range(0, 30):
        out = comp.frame_at(f / 30)
    assert abs(int(out[5, 5, 0]) - 100) <= 2                  # the frame below went in (halved)
    clock0 = None
    for f in range(0, 60):
        layer._draw(np.zeros((H, W, 3), np.uint8), f / 30)
        if f == 29:
            clock0 = layer._clock
    assert layer._clock - clock0 > 1.0 + 0.5                   # a second of song, and the kick rushed it
    with pytest.raises(ValueError):
        ShadertoyLayer({"source": "shadertoy"}, notes, W, H, 30)
    with pytest.raises(ValueError):
        ShadertoyLayer({**spec, "uniforms": {"u_k": [1, 2]}}, notes, W, H, 30)


def test_a_buffer_keeps_floats_and_feeds_back_into_itself():
    # Buffer A counts frames in its own last value and keeps a negative number; Image shows both
    buf = ("void mainImage(out vec4 c, in vec2 f){"
           " vec4 last = texture(iChannel0, f / iResolution.xy);"
           " c = vec4(last.r + 1.0, -2.5, 0.0, 1.0); }")
    img = ("void mainImage(out vec4 c, in vec2 f){ vec4 b = texture(iChannel0, f / iResolution.xy);"
           " c = vec4(b.r / 10.0, -b.g / 10.0, 0.0, 1.0); }")
    toy = _toy(img, buffers={"a": buf}, channels={"a": {0: "buffer_a"}, "image": {0: "buffer_a"}})
    for _ in range(4):
        out = toy.render(0.0)
    r, g, _b = (int(v) for v in out[3, 3])
    assert abs(r - 102) <= 2                                   # 4 frames counted: 0.4
    assert abs(g - 64) <= 2                                    # -2.5 survived: 0.25
    with pytest.raises(ValueError):
        _toy(img, channels={"image": {0: "buffer_b"}})         # no such buffer


def test_the_two_pass_shadows_run_from_their_folder():
    shader = load("shaders/shadertoy/sombras_2d")
    assert shader["channels"]["image"] == {0: "buffer_a"} and "a" in shader
    from core.shadertoy import BUFFERS
    toy = _toy(shader["image"], buffers={b: shader.get(b) for b in BUFFERS}, channels=shader["channels"])
    out = toy.render(1.0)
    out = toy.render(1.0 + 1 / 30)
    assert out.mean() > 10 and out.max() > 150                 # lit, with bright spots near the lights


def _knob(how, notes, grid=None):
    from core.video.layers import _music_knob
    return _music_knob("u", how, notes, grid=grid)


def test_count_restarts_every_bar():
    from core.rhythm.grid import RhythmGrid
    grid = RhythmGrid.from_beats(np.arange(0, 8.0, 0.5), time_signature=(4, 4))   # bars at 0, 2, 4, 6 s
    kicks = [MidiNote(time=t, pitch=36, velocity=100, channel=0, duration=0.1, track="kick", track_index=3)
             for t in (0.0, 0.5, 1.0, 2.5, 2.9)]
    count = _knob({"count": {"track": "kick"}, "per": "bar"}, kicks, grid)
    assert [count(t) for t in (0.1, 0.6, 1.9, 2.1, 2.6, 3.0, 4.2)] == [1, 2, 3, 0, 1, 2, 0]
    with pytest.raises(ValueError):
        _knob({"count": {"track": "kick"}}, kicks, None)       # needs the bars


def test_pitch_glides_and_rate_keeps_turning():
    bass = [MidiNote(time=1.0, pitch=48, velocity=100, channel=0, duration=0.1, track="bass", track_index=6),
            MidiNote(time=2.0, pitch=53, velocity=100, channel=0, duration=0.1, track="bass", track_index=6)]
    pitch = _knob({"pitch": {"track": "bass"}, "low": 48, "high": 53, "glide": 0.1}, bass)
    vals = [pitch(t) for t in np.arange(1.0, 3.0, 1 / 30)]
    assert vals[0] == 0.0 and 0.0 < vals[31] < 1.0 and vals[-1] > 0.99   # low, sliding, then high
    turn = _knob({"rate": 2.0, "base": 0.5, "from": {"hits": {"track": "bass"}, "envelope": 0.5}}, bass)
    angles = [turn(t) for t in np.arange(0.0, 3.0, 1 / 30)]
    calm = angles[29] - angles[0]                              # before any note: base only
    busy = angles[59] - angles[30]                             # a note rang: faster
    assert abs(calm - 29 / 30 * 0.5) < 1e-6 and busy > calm + 0.3
    assert all(b >= a for a, b in zip(angles, angles[1:]))
    with pytest.raises(ValueError):
        _knob({"wobble": 1}, bass)


@pytest.mark.parametrize("folder, knobs", [
    ("sombras_2d_arc", ("u_kick", "u_snare", "u_turn", "u_orbit", "u_hat", "u_acid", "u_acid_y", "u_bass",
                        "u_bass_y", "u_spin")),
    ("sombras_2d_kicks", ("u_count", "u_flash"))])
def test_the_arc_copies_compile(folder, knobs):
    from core.shadertoy import BUFFERS
    shader = load(f"shaders/shadertoy/{folder}")
    toy = _toy(shader["image"], buffers={b: shader.get(b) for b in BUFFERS}, channels=shader["channels"],
               extra=knobs)
    out = toy.render(1.0, **{k: 0.5 for k in knobs})
    assert out.max() > 30


def test_octagrams_and_its_shapes():
    orig = _toy(load("shaders/shadertoy/octagrams.glsl")["image"])
    arc = _toy(load("shaders/shadertoy/octagrams_arc.glsl")["image"], extra=("u_shape",))
    a, square = orig.render(6.0), arc.render(6.0, u_shape=0.0)
    assert np.abs(a.astype(int) - square).mean() < 0.5           # shape 0 is the original's square
    circle, star = arc.render(6.0, u_shape=1.0), arc.render(6.0, u_shape=5.0)
    assert np.abs(circle.astype(int) - square).mean() > 5 and np.abs(star.astype(int) - circle).mean() > 5


def test_bar_steps_up_each_bar_with_a_morph():
    from core.rhythm.grid import RhythmGrid
    grid = RhythmGrid.from_beats(np.arange(0, 8.0, 0.5), time_signature=(4, 4))   # bars at 0, 2, 4, 6 s
    bar = _knob({"bar": {"step": 1, "morph": 0.5}}, [], grid)
    assert bar(0.0) == -1.0 and bar(0.6) == 0.0                 # bar 0: melts from -1 into 0
    assert 0.0 < bar(2.25) < 1.0 and bar(2.9) == 1.0 and bar(4.6) == 2.0
    place = _knob({"bar": {"steady": True}}, [], grid)          # or climbs evenly: the place in bars
    assert [place(t) for t in (0.0, 0.5, 2.0, 5.0, 6.0)] == pytest.approx([0.0, 0.25, 1.0, 2.5, 3.0])


def test_harmony_glides_the_short_way_round():
    from core.video.layers import VeilsLayer
    chords = [MidiNote(time=0.0, pitch=5, velocity=100, channel=0, duration=2.0, track="chords", track_index=0),
              MidiNote(time=2.0, pitch=6, velocity=100, channel=0, duration=2.0, track="chords", track_index=0)]
    import core.video.layers as L
    orig = L._layer_events
    L._layer_events = lambda spec, notes, *a, **k: chords if "score" in (spec or {}) else orig(spec, notes, *a, **k)
    try:
        hue = _knob({"harmony": {"score": "x"}, "glide": 0.3}, [])
        vals = [hue(t) for t in np.arange(0.0, 4.0, 1 / 30)]
    finally:
        L._layer_events = orig
    f, fs = VeilsLayer.hue_of_root(5), VeilsLayer.hue_of_root(6)
    assert abs(vals[30] - f) < 1e-6 and abs(vals[-1] - fs) < 0.01
    gap = lambda a, b: abs((a - b + 0.5) % 1.0 - 0.5)
    assert all(gap(a, b) < 0.1 for a, b in zip(vals, vals[1:]))   # it slides, never jumps


def test_kaleidoscope_runs():
    out = _toy(load("shaders/shadertoy/kaleidoscope.glsl")["image"]).render(3.0)
    assert 20 < out.mean() < 250


def test_since_counts_from_each_of_the_latest_hits():
    kicks = [MidiNote(time=t, pitch=36, velocity=100, channel=0, duration=0.1, track="kick", track_index=3)
             for t in (1.0, 2.0)]
    last = _knob({"since": {"track": "kick"}}, kicks)
    before = _knob({"since": {"track": "kick"}, "nth": 1}, kicks)
    assert last(0.5) == 1000.0 and abs(last(1.25) - 0.25) < 1e-9 and abs(last(2.5) - 0.5) < 1e-9
    assert before(1.5) == 1000.0 and abs(before(2.5) - 1.5) < 1e-9


def test_kaleidoscope_arc_rings_and_paint():
    toy = _toy(load("shaders/shadertoy/kaleidoscope_arc.glsl")["image"], extra=("u_ring0", "u_hue"))
    orig = _toy(load("shaders/shadertoy/kaleidoscope.glsl")["image"])
    plain = toy.render(3.0)
    assert np.abs(plain.astype(int) - orig.render(3.0)).mean() < 0.5     # without the knobs: the original
    ring = toy.render(3.0, u_ring0=0.2, u_hue=0.0)
    calm = toy.render(3.0, u_ring0=100.0, u_hue=0.0)
    assert ring.mean() > calm.mean() + 2                                  # a fresh kick's ring lights it up
    r, g, b = (float(c) for c in calm.reshape(-1, 3).mean(0))
    assert r > g and r > b                                                # painted red (hue 0)


def test_sound_reaches_the_shader_as_on_shadertoy():
    from core.shadertoy import SOUND_TOP_HZ, sound_texture
    spectrum = np.linspace(0.0, 1.0, 1025)                     # 0 .. 22050 Hz, rising
    wave = np.full(512, 0.5)
    snd = sound_texture(spectrum, 22050.0, wave)
    assert snd.shape == (2, 512) and snd.dtype == np.uint8
    toy = _toy("void mainImage(out vec4 c, in vec2 f){ float x = f.x / iResolution.x;"
               " c = vec4(texture(iChannel0, vec2(x, 0.0)).r, texture(iChannel0, vec2(x, 1.0)).r, 0.0, 1.0); }",
               channels={"image": {0: "sound"}})
    out = toy.render(0.0, sound=snd)
    mid = out[H // 2, W // 2]                                  # x = 0.5: 5.5 kHz, a quarter of the way up
    assert abs(int(mid[0]) - int(255 * (SOUND_TOP_HZ / 2) / 22050)) <= 4    # row 0: the spectrum
    assert abs(int(mid[1]) - int(255 * 0.75)) <= 3                          # row 1: the waveform (0.5 -> 0.75)
    silent = toy.render(0.0)                                    # no sound given: silence, not garbage
    assert silent[..., 0].max() == 0


def test_starleidoscope_hears_the_music():
    from core.shadertoy import sound_texture
    shader = load("shaders/shadertoy/starleidoscope.glsl")
    assert shader["channels"]["image"] == {0: "sound"}
    toy = _toy(shader["image"], channels=shader["channels"])
    quiet = toy.render(5.0, sound=sound_texture(np.zeros(1025), 22050.0))
    loud = toy.render(5.0, sound=sound_texture(np.full(1025, 0.8), 22050.0))
    assert quiet.mean() > 3 and np.abs(quiet.astype(int) - loud).mean() > 1   # the music changes its colours


def test_a_buffer_read_with_mipmap_can_be_blurred():
    # Buffer A: a checkerboard of single pixels; read with the mipmap filter at a high level it is flat grey
    buf = "void mainImage(out vec4 c, in vec2 f){ c = vec4(mod(floor(f.x) + floor(f.y), 2.0)); }"
    img = "void mainImage(out vec4 c, in vec2 f){ c = textureLod(iChannel0, f / iResolution.xy, 4.0); }"
    sharp = _toy(img, buffers={"a": buf}, channels={"image": {0: "buffer_a"}}).render(0.0)
    soft = _toy(img, buffers={"a": buf}, channels={"image": {0: "buffer_a mipmap"}}).render(0.0)
    assert sharp.std() > 60                                     # no mipmaps: still the checkerboard
    assert soft.std() < 10 and abs(soft.mean() - 128) < 10     # mipmaps: its average


def test_diamond_dust_runs_with_its_credit():
    shader = load("shaders/shadertoy/diamond_dust")
    assert "Espeset" in shader["meta"]["author"] and shader["channels"]["image"] == {0: "buffer_c mipmap"}
    from core.shadertoy import BUFFERS
    toy = _toy(shader["image"], buffers={b: shader.get(b) for b in BUFFERS}, common=shader.get("common", ""),
               channels=shader["channels"])
    toy.render(2.0)
    out = toy.render(2.0 + 1 / 30)
    assert out.mean() > 15 and out.max() > 150                 # the golden dust, with bright sparkles


def test_feature_knob_scales_and_uniform_lists_are_seen():
    from core.video.layers import _music_knob
    knob = _music_knob("u", {"feature": "texture.noisiness", "gain": 0.3, "bias": -0.07}, [],
                       features_at=lambda t: {"texture": {"noisiness": 0.5}})
    assert abs(knob(0.0) - 0.08) < 1e-9
    fs = wrap("uniform float u_a, u_b;\nvoid mainImage(out vec4 c, in vec2 f){ c = vec4(u_a + u_b); }",
              extra=("u_a", "u_b", "u_c"))
    assert fs.count("u_b") == 2 and "uniform float u_c;" in fs   # u_b is in the list: not declared twice


def test_diamond_dust_arc_is_the_original_at_rest_and_moves_with_its_knobs():
    from core.shadertoy import BUFFERS
    knobs = ("u_warp", "u_rough", "u_flow", "u_breath", "u_ripple", "u_trem_phase", "u_glint", "u_spin")

    def make(folder, extra=()):
        sh = load(f"shaders/shadertoy/{folder}")
        return _toy(sh["image"], buffers={b: sh.get(b) for b in BUFFERS}, common=sh.get("common", ""),
                    channels=sh["channels"], extra=extra)
    orig, arc = make("diamond_dust"), make("diamond_dust_arc", knobs)
    orig.render(2.0), arc.render(2.0)
    a, b = orig.render(2.0 + 1 / 30), arc.render(2.0 + 1 / 30)
    assert np.abs(a.astype(int) - b).mean() < 0.5
    arc.render(2.0, u_warp=1.5, u_flow=0.2)
    moved = arc.render(2.0 + 1 / 30, u_warp=1.5, u_flow=0.2)
    assert np.abs(moved.astype(int) - b).mean() > 3


def test_prism_liquid_runs():
    from core.shadertoy import BUFFERS
    shader = load("shaders/shadertoy/prism_liquid")
    assert shader["channels"]["image"] == {0: "buffer_a"}
    toy = _toy(shader["image"], buffers={b: shader.get(b) for b in BUFFERS}, channels=shader["channels"])
    toy.render(4.0)
    out = toy.render(4.0 + 1 / 30)
    assert 20 < out.mean() < 220 and out.std() > 10


def test_prism_liquid_arc_is_the_original_at_rest_and_splashes_on_a_kick():
    from core.shadertoy import BUFFERS

    def make(folder, extra=()):
        sh = load(f"shaders/shadertoy/{folder}")
        return _toy(sh["image"], buffers={b: sh.get(b) for b in BUFFERS}, channels=sh["channels"], extra=extra)
    orig, arc = make("prism_liquid"), make("prism_liquid_arc", ("u_kick_age", "u_hue", "u_facets"))
    orig.render(4.0), arc.render(4.0)
    a, b = orig.render(4.0 + 1 / 30), arc.render(4.0 + 1 / 30)
    assert np.abs(a.astype(int) - b).mean() < 0.5
    arc.render(4.0, u_kick_age=0.1)
    splashed = arc.render(4.0 + 1 / 30, u_kick_age=0.1)
    assert np.abs(splashed.astype(int) - b).mean() > 1
    arc.render(4.0, u_hue=0.0)
    red = arc.render(4.0 + 1 / 30, u_hue=0.0).reshape(-1, 3).mean(0)
    assert red[0] > red[1] and red[0] > red[2]                 # the chord's colour (hue 0: red)


def test_layer_sources_list_matches_the_compositor():
    import inspect
    import re

    from core.video import layers
    handled = set(re.findall(r'src_name == "([a-z_0-9]+)"', inspect.getsource(layers.build_compositor)))
    assert handled == set(layers.LAYER_SOURCES)


def test_disabled_layer_is_left_out():
    from core.video.layers import build_compositor
    cfg = {"layers": [{"source": "solid", "color": [0, 0, 0]},
                      {"source": "solid", "color": [255, 0, 0], "enabled": False}]}
    stack = build_compositor(None, cfg, [], 8, 8)
    assert len(stack) == 1
    assert stack.frame_at(0.0).max() == 0


def test_the_chords_kaleidoscope_takes_each_symmetry():
    knobs = ("u_mode", "u_root", "u_third", "u_fifth", "u_kick", "u_snare", "u_orbit", "u_glow")
    toy = _toy(load("shaders/shadertoy/kifs_acorde_arc.glsl")["image"], extra=knobs)
    base = dict(u_root=4.0, u_third=7.0, u_fifth=11.0, u_kick=0.0, u_snare=0.0, u_orbit=0.1, u_glow=0.5)
    shots = [toy.render(3.0, u_mode=m, **base) for m in (0.0, 0.5, 1.0)]
    for img in shots:
        assert img.std() > 8                                      # a shape on the background, not a flat fill
    assert np.abs(shots[0].astype(int) - shots[2]).mean() > 5     # minor and major: other crystals


def test_newton_paints_one_basin_per_chord_note():
    knobs = ("u_t0", "u_t1", "u_t2", "u_t3", "u_size", "u_relax", "u_kick", "u_spin", "u_zoom", "u_video")
    toy = _toy(load("shaders/shadertoy/newton_acorde_arc.glsl")["image"], extra=knobs)
    base = dict(u_relax=1.0, u_kick=0.0, u_spin=0.0, u_zoom=1.0, u_video=0.0)
    triad = toy.render(1.0, u_t0=7.0, u_t1=11.0, u_t2=2.0, u_t3=7.0, u_size=3.0, **base)
    seventh = toy.render(1.0, u_t0=11.0, u_t1=3.0, u_t2=6.0, u_t3=9.0, u_size=4.0, **base)
    colours = lambda img: len({tuple(c) for c in (img[::4, ::4] // 64).reshape(-1, 3)})
    assert colours(triad) >= 3 and np.abs(triad.astype(int) - seventh).mean() > 10


def test_lyapunov_changes_with_the_groove():
    knobs = ("u_seq", "u_prev", "u_len", "u_bar", "u_hue", "u_pan", "u_kick")
    toy = _toy(load("shaders/shadertoy/lyapunov_bateria_arc.glsl")["image"], extra=knobs)
    base = dict(u_len=16.0, u_bar=0.0, u_hue=0.12, u_pan=0.0, u_kick=0.0)
    four = toy.render(1.0, u_seq=4369.0, u_prev=4369.0, **base)
    clave = toy.render(1.0, u_seq=float(0b0010010010010001), u_prev=float(0b0010010010010001), **base)
    assert four.std() > 20 and np.abs(four.astype(int) - clave).mean() > 5


@pytest.mark.parametrize("name, still, moved", [
    ("mandelbox_arc", {"u_scale": 2.3}, {"u_scale": 2.8}),             # a new chord, a new city
    ("mandelbulb_arc", {"u_power": 6.0}, {"u_power": 9.5}),            # more lobes
    ("mandelbulb_arc", {"u_julia": 0.0}, {"u_julia": 0.6}),            # towards a Julia bulb
    ("menger_arc", {"u_level": 0.0}, {"u_level": 2.0}),                # the kicks bore deeper
    ("menger_arc", {"u_kick": 0.0}, {"u_kick": 1.0}),
    ("tunel_arc", {"u_sectors": 4.0}, {"u_sectors": 6.0}),             # more bulbs round each ring
    ("tunel_arc", {"u_fly": 0.0}, {"u_fly": 0.5}),                     # half a ring further down
    ("tunel_arc", {"u_twist": 0.0}, {"u_twist": 0.15})])               # a spiral
def test_the_raymarched_fractals_take_their_knobs(name, still, moved):
    from core.shadertoy import uniforms_of
    path = f"shaders/shadertoy/{name}.glsl"
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                # every knob says what it does
    toy = _toy(load(path)["image"], extra=tuple(knobs))
    a = toy.render(2.0, **{**knobs, **still})
    b = toy.render(2.0, **{**knobs, **moved})
    assert a.std() > 8                                                # a shape on the background
    assert np.abs(a.astype(int) - b).mean() > 2


def test_escape_has_four_formulas_each_weaving_into_a_julia_set():
    from core.shadertoy import uniforms_of
    path = "shaders/shadertoy/escape_arc.glsl"
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))
    toy = _toy(load(path)["image"], extra=tuple(knobs))
    shot = lambda **kw: toy.render(1.0, **{**knobs, **kw}).astype(int)    # noqa: E731
    planes = [shot(u_formula=float(f)) for f in range(4)]
    for i, img in enumerate(planes):
        assert img.std() > 8                                              # a set on the dark plane
        for other in planes[i + 1:]:
            assert np.abs(img - other).mean() > 2                        # four different fractals
    assert np.abs(shot(u_formula=4.0) - planes[0]).mean() < 1             # round again after the fourth
    julia = shot(u_weave=1.0, u_k=0.33)
    assert np.abs(julia - planes[0]).mean() > 5
    halfway = shot(u_formula=0.5)                                         # the crossfade lies between
    assert np.abs(halfway - planes[0]).mean() > 1 and np.abs(halfway - planes[1]).mean() > 1


def test_the_ring_maze_dives_on_and_opens_on_the_tonic():
    from core.shadertoy import uniforms_of
    path, w, h = "shaders/shadertoy/ring_maze_arc.glsl", 180, 320
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    toy = _toy(load(path)["image"], size=(w, h), extra=tuple(knobs))
    shot = lambda **kw: toy.render(1.0, **{**knobs, **kw}).astype(int)    # noqa: E731
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    rest = shot(u_travel=0.4)
    assert diff(shot(u_travel=0.4, u_fifths=3.0), rest) > 2               # the walls turn apart
    assert diff(shot(u_travel=0.4, u_turn=1.0), rest) < 1                 # a whole turn: the same maze
    assert diff(shot(u_travel=0.4, u_arrive=1.0), rest) > 2               # the arrival lights the way
    # the camera travels, and the end of one maze is the start of the next: the step from 0.98 on
    # to 1.0 (shown as 0.0) is no bigger than any other step of 0.02
    assert diff(shot(u_travel=0.7), rest) > 5
    step = diff(shot(u_travel=0.02), shot(u_travel=0.0))
    assert diff(shot(u_travel=0.98), shot(u_travel=1.0)) < 1.5 * step + 0.5
    yy, xx = np.mgrid[:h, :w]
    radius = np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2)                # the camera looks at the eye

    def depth(fifths):
        """How far in the light gets along the maze ahead: its innermost lit pixel, from the eye."""
        at = dict(u_travel=0.85, u_fifths=fifths)
        lit = (shot(u_light=1.0, **at) - shot(**at)).sum(axis=2) > 120
        return radius[lit].min()

    open_, fifth, two, far = depth(0.0), depth(1.0), depth(2.0), depth(5.0)
    assert open_ < fifth < two < far                            # the tonic through, further off less far
    assert abs(depth(-2.0) - two) < 0.25 * two                  # either side of the tonic alike


def test_an_include_brings_in_the_shared_code(tmp_path, monkeypatch):
    import core.shadertoy as st
    monkeypatch.setattr(st, "LIB", tmp_path)
    (tmp_path / "a.glsl").write_text("float a() { return 1.0; }")
    (tmp_path / "b.glsl").write_text('#include "a.glsl"\nfloat b() { return a(); }')
    shader = tmp_path / "s.glsl"
    shader.write_text('// title: x\n#include "b.glsl"\n#include "a.glsl"\nvoid mainImage(out vec4 c, in vec2 f){ c = vec4(b()); }')
    code = load(shader)["image"]
    assert "#include" not in code and code.count("float a()") == 1 and "float b()" in code
    shader.write_text('#include "none.glsl"\nvoid mainImage(out vec4 c, in vec2 f){ c = vec4(1); }')
    with pytest.raises(ValueError, match="none.glsl"):
        load(shader)


def test_every_op_art_pattern_is_its_own_and_goes_grey_when_too_fine(tmp_path):
    shader = tmp_path / "p.glsl"
    shader.write_text('#include "opart.glsl"\nuniform float u_id = 0.0;\nuniform float u_w = 0.02;\nuniform float u_phase = 0.0;\n'
                      "void mainImage(out vec4 c, in vec2 f){ vec2 uv = f / iResolution.y * 2.0;"
                      " c = vec4(vec3(opart(int(u_id), uv, u_phase, vec2(u_w))), 1.0); }")
    toy = _toy(load(shader)["image"], size=(128, 128), extra=("u_id", "u_w", "u_phase"))
    shot = lambda i, w=0.02, ph=0.0: toy.render(0.0, u_id=float(i), u_w=w, u_phase=ph)[..., 0].astype(float)  # noqa: E731
    all_ = [shot(i) for i in range(9)]
    for i, img in enumerate(all_):
        assert img.min() < 20 and img.max() > 235 and 50 < img.mean() < 205      # black and white, both
        assert shot(i, w=6.0).std() < 12                                          # far off: an even grey
        assert all(np.abs(img - other).mean() > 20 for other in all_[i + 1:])
        if i not in (2, 7):                                                       # a whole period on: the same
            assert np.abs(shot(i, ph=1.0) - img).mean() < 4 < np.abs(shot(i, ph=0.5) - img).mean()


def test_the_op_art_corridor_is_the_bar_seen_in_perspective():
    from core.shadertoy import uniforms_of
    path, w, h = "shaders/shadertoy/opart_corridor_arc.glsl", 180, 320
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    toy = _toy(load(path)["image"], size=(w, h), extra=tuple(knobs))
    quiet = dict(u_kicks=0.0, u_kicks_next=0.0, u_snares=0.0, u_snares_next=0.0, u_hats=0.0, u_hats_next=0.0)
    shot = lambda **kw: toy.render(1.0, **{**knobs, **quiet, **kw}).astype(int)    # noqa: E731
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    rest = shot(u_travel=17.5, u_corner=0.0)
    assert diff(shot(u_travel=17.6, u_corner=0.0), rest) > 10             # the camera flies
    # no seam at the barline, where the next bar's hits become this bar's; nor where a corner's end
    # hands over to the next corner
    before = shot(u_travel=17.9999, u_kicks_next=1.0, u_hats_next=21845.0)
    assert diff(before, shot(u_travel=18.0, u_kicks=1.0, u_hats=21845.0)) < 1.0
    ring = [shot(u_travel=16.0 + x) for x in np.arange(0.0, 1.0, 0.02)]
    steps = [diff(a, b) for a, b in zip(ring, ring[1:])]
    assert max(steps) < 3.0 * np.median(steps)
    # a tile is written where its step sounds: step 4's kick is at the now line a quarter in, and
    # further up the floor (higher in the frame) before that
    row = lambda tr: np.nonzero((np.abs(shot(u_travel=tr, u_corner=0.0, u_kicks=16.0)                # noqa: E731
                                        - shot(u_travel=tr, u_corner=0.0)).sum(axis=2) > 90).any(axis=1))[0].mean()
    assert row(17.0) + 5 < row(17.1) and row(17.1) + 5 < row(17.2) and row(17.2) + 5 < row(17.25)
    left = np.abs(shot(u_travel=17.0, u_corner=0.0, u_kicks=16.0) - shot(u_travel=17.0, u_corner=0.0)).sum(axis=(0, 2))
    right = np.abs(shot(u_travel=17.0, u_corner=0.0, u_hats=16.0) - shot(u_travel=17.0, u_corner=0.0)).sum(axis=(0, 2))
    x = np.arange(w)
    assert (left * x).sum() / left.sum() < w / 2 < (right * x).sum() / right.sum()                   # kick lane left, hat right
    # the bar's beats make the cross-section; the snare swaps black and white; the chord colours
    assert diff(shot(u_travel=17.5, u_corner=0.0, u_steps=12.0), rest) > 15
    assert diff(shot(u_travel=17.5, u_corner=0.0, u_snare=0.6), rest) > 5
    assert diff(shot(u_travel=17.5, u_corner=0.0, u_hue=0.1), rest) > 10
    assert diff(shot(u_travel=15.9), shot(u_travel=15.9, u_corner=0.0)) > 10                         # a corner at bar 16


def test_the_chord_molecule_is_the_chord():
    from core.shadertoy import uniforms_of
    from core.video.layers import pack_chord
    path, w, h = "shaders/shadertoy/chord_molecule_arc.glsl", 240, 240
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    toy = _toy(load(path)["image"], size=(w, h), extra=tuple(knobs))
    alone = dict(u_was1=0.0, u_was2=0.0, u_was3=0.0, u_was4=0.0, u_back=0.0)
    shot = lambda *ps, **kw: toy.render(1.0, **{**knobs, **alone, "u_now": pack_chord(ps), **kw}).astype(int)    # noqa: E731
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731

    def hues(*ps, **kw):                                                  # share of the frame in saturated colour, by hue
        import cv2
        hsv = cv2.cvtColor(shot(*ps, **kw)[90:150].astype(np.uint8), cv2.COLOR_RGB2HSV)   # between two atoms: the rod
        lit = (hsv[..., 1] > 190) & (hsv[..., 2] > 170)
        return np.histogram(hsv[..., 0][lit], bins=6, range=(0, 180))[0]   # red yellow green cyan-blue violet pink
    fifth, third, minor = hues(60, 67), hues(60, 64), hues(60, 63)
    assert fifth.sum() > 50 and third.sum() > 50 and minor.sum() > 50
    assert fifth[2:4].sum() > 0.8 * fifth.sum()                           # green to blue
    assert third[0:2].sum() > 0.8 * third.sum()                           # orange to yellow
    assert minor[4:6].sum() > 0.8 * minor.sum()                           # violet
    # the rod is longer for a wider interval: the two atoms are further apart
    tall = lambda *ps: np.ptp(np.nonzero((shot(*ps).sum(axis=2) > 90).any(axis=1))[0])                   # noqa: E731
    assert tall(60, 63) < tall(60, 67) < tall(60, 72)
    assert diff(shot(60, 64, 67), shot(60, 63, 67)) > 2                   # major is not minor
    assert shot().max() < 60                                              # no chord, no molecule
    # let go, the bonds part and it goes dim; the kick's light, the snare's swap, the shaking bonds
    rest = shot(60, 64, 67, 70)
    assert shot(60, 64, 67, 70, u_level=0.0).mean() < 0.75 * rest.mean()
    assert shot(60, 64, 67, 70, u_kick=0.7).mean() > rest.mean() + 1
    assert diff(shot(60, 64, 67, 70, u_snare=0.75), rest) > 2
    assert diff(shot(60, 64, 67, 70, u_tension=1.0), rest) > 0.5
    # the chord before it is in sight, off the middle, and moves there without a jump
    old = dict(u_was1=pack_chord([60, 64, 67]))
    far = np.abs(shot(62, 65, 69, **old) - shot(62, 65, 69)).sum(axis=2) > 60
    assert far.sum() > 100 and not far[100:140, 100:140].any()
    before = shot(60, 64, 67, u_count=5.0, u_since=9.0)
    after = shot(62, 65, 69, u_count=6.0, u_since=0.0, **old)             # the new one not yet out
    assert diff(before, after) < 0.35 * before.mean()


def test_the_iris_reactor_moves_a_tooth_a_hit():
    from core.shadertoy import uniforms_of
    from core.video.layers import pack_chord
    path, w, h = "shaders/shadertoy/iris_reactor_arc.glsl", 240, 240
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    toy = _toy(load(path)["image"], size=(w, h), extra=tuple(knobs))
    still = dict(u_bass=0.0, u_bar=4.5, u_chord=0.0, u_kick_n=20.0, u_snare_n=20.0, u_hat_n=40.0,
                 u_kick_t=9.0, u_snare_t=9.0, u_hat_t=9.0)
    shot = lambda **kw: toy.render(1.0, **{**knobs, **still, **kw}).astype(int)    # noqa: E731
    y, x = np.mgrid[0:h, 0:w]
    r = np.hypot(x - w / 2 + 0.5, y - h / 2 + 0.5) / (h / 2)
    s = (r - 0.10) / 0.90                                                 # 0 the pupil's edge .. 1 the big gear's tips
    rings = {"hat": (s > 0.25) & (s < 0.36), "snare": (s > 0.45) & (s < 0.55), "kick": (s > 0.76) & (s < 0.88)}
    rest = shot()
    moved = lambda img, k: np.abs(img - rest).sum(axis=2)[rings[k]].mean()          # noqa: E731
    for drum in rings:                                                    # a hit moves its own ring and no other
        img = shot(**{f"u_{drum}_n": still[f"u_{drum}_n"] + 1})
        assert moved(img, drum) > 25, drum
        assert all(moved(img, other) < 1 for other in rings if other != drum), drum
        # between hits it stands still: only the time since the hit changes
        assert np.abs(shot(**{f"u_{drum}_t": 3.0}) - rest).max() <= 2
    # at the hit it leaves from where it stood: a turn of one tooth, sprung
    before = shot(u_kick_n=20.0, u_kick_t=9.0)
    mid = shot(u_kick_n=21.0, u_kick_t=0.02)
    assert moved(mid, "kick") > 10 and np.abs(shot(u_kick_n=21.0, u_kick_t=1.0) - mid).sum(axis=2)[rings["kick"]].mean() > 10
    # the note at the top is the key's tonic, a fifth up the next place clockwise
    track = (s > 0.66) & (s < 0.72)

    def place(pitch):                                                     # the lit arc's angle, in twelfths from the top
        img = shot(u_chord=pack_chord([pitch]), u_chord_t=9.0, u_play=1.0, u_key=1.0)
        lit = track & (np.ptp(img, axis=2) > 120)
        assert lit.sum() > 20
        v = np.exp(1j * np.arctan2(x - w / 2 + 0.5, h / 2 - 0.5 - y)[lit]).mean()
        return round(float(np.angle(v)) / (2 * np.pi) * 12) % 12
    assert [place(p) for p in (61, 68, 63, 66)] == [0, 1, 2, 11]          # C#, G#, D#, F#
    # the bass opens the pupil, the voice lights its hoop, the crash turns black to white
    dark = lambda img: (img.sum(axis=2) < 60)[r < 0.27].mean()            # noqa: E731
    assert dark(shot(u_bass=1.0)) > dark(rest) + 0.15
    hoop = (s > 0.01) & (s < 0.06)
    assert shot(u_voice=1.0)[hoop].mean() > shot(u_voice=0.0)[hoop].mean() + 60
    assert np.abs(shot(u_crash=0.75) - rest).mean() > 25
    assert before.std() > 60                                              # hard black and white


def test_the_op_art_room_winds_its_ring_with_the_phrase():
    from core.shadertoy import uniforms_of
    from core.video.layers import pack_chord
    path, w, h = "shaders/shadertoy/opart_room_arc.glsl", 216, 216
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    toy = _toy(load(path)["image"], size=(w, h), extra=tuple(knobs))
    base = dict(u_chord=pack_chord([48, 52, 55]), u_chord_t=9.0, u_gloss=0.0, u_hat=0.0, u_voice=0.3)
    shot = lambda **kw: toy.render(1.0, **{**knobs, **base, **kw}).astype(int)    # noqa: E731
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    # the clasp winds at the bar's start, then holds: a later bar of the phrase is more twisted
    # (more edges on the ring), and a new phrase is as loose as the first

    def changes(bar):                                                     # how often the face seen changes, round the ring
        import cv2
        img = shot(u_bar=bar, u_phrase_at=0.0, u_play=0.0, u_voice=0.0, u_bass=1.0).astype(np.uint8)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        lit = ((hsv[..., 1] > 170) & (hsv[..., 2] > 60)).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(lit)
        return int((stats[1:, cv2.CC_STAT_AREA] > 60).sum())
    loose, tight, again = changes(0.6), changes(3.6), changes(8.6)
    assert tight > loose and tight > again
    # no jump at a barline, nor where a phrase ends: the winding goes on from where it stood
    for bar in (2.0, 4.0):
        assert diff(shot(u_bar=bar - 1e-3), shot(u_bar=bar + 1e-3)) < (3.0 if bar == 2.0 else 40.0)
    rest = shot()
    assert diff(shot(u_kick=1.0), rest) > 10                              # the room lunges
    # a snare swaps the walls' black and white, and it stays so until the next
    odd = shot(u_snare_n=1.0)
    assert diff(odd, rest) > 25 and diff(shot(u_snare_n=2.0), rest) < 0.5
    early = shot(u_snare_n=1.0, u_snare_t=0.05)                           # .. from the back to the front
    assert diff(early, rest) > 2 and diff(early, odd) > 2
    red = lambda img: (img[..., 0] - img[..., 1:].max(axis=2)).clip(0).mean()     # noqa: E731
    assert red(shot(u_crash=1.0)) > red(rest) + 15                        # the root's colour floods it (C: red)
    assert shot(u_voice=1.0).mean() > rest.mean() + 1
    assert shot(u_play=1.0).mean() > shot(u_play=0.0).mean() + 3
    assert diff(shot(u_chord=pack_chord([50, 54, 57])), rest) > 5         # other notes, other triangles


def test_the_stained_glass_lets_the_sun_in_through_the_notes_of_the_chord():
    from core.shadertoy import uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/stained_glass_arc.glsl", 240
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    toy = _toy(load(path)["image"], size=(size, size), extra=tuple(knobs))
    base = dict(u_chord=pack_chord([48, 52, 55]), u_chord_t=9.0, u_voice=0.0, u_hat_t=9.0, u_bar=0.0)
    shot = lambda **kw: toy.render(1.0, **{**knobs, **base, **kw}).astype(int)    # noqa: E731

    def at(img, turn, radius):                                            # the mean of a patch, turn in twelfths from the top
        ro = np.array([0.42 * np.sin(0.4), -0.20, -3.1])                  # the camera at u_bar 0
        f = -ro / np.linalg.norm(ro)
        r = np.cross([0.0, 1.0, 0.0], f)
        r /= np.linalg.norm(r)
        a = turn / 12 * 2 * np.pi
        v = np.array([radius * np.sin(a), radius * np.cos(a), 0.0]) - ro
        x, y = (2.75 * v @ e / (v @ f) * size / 2 + size / 2 for e in (r, np.cross(f, r)))
        y = size - y
        return img[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4].max(axis=2).mean()
    petals = lambda img: [at(img, k, 0.55) for k in range(12)]            # noqa: E731
    brightest = lambda img: set(np.argsort(petals(img))[-3:].tolist())    # noqa: E731
    rest = shot()
    assert brightest(rest) == {0, 1, 4}                                   # C, G and E on the circle of fifths
    assert brightest(shot(u_chord=pack_chord([50, 54, 57]))) == {2, 3, 6}         # D, A, F#
    assert brightest(shot(u_key=7.0)) == {11, 0, 3}                       # the key's tonic at the top: G
    # the chord before stays in the small petals
    was = shot(u_chord_was=pack_chord([50, 54, 57]))
    assert at(was, 6, 0.27) > at(rest, 6, 0.27) + 20
    assert sum(petals(shot(u_play=1.0))) > sum(petals(shot(u_play=0.0))) + 60
    assert at(shot(u_kick=1.0), 0, 0.0) > at(rest, 0, 0.0) + 60           # the kick lights the eye
    assert min(petals(shot(u_crash=1.0))) > min(petals(rest)) + 60        # the crash, every petal
    hat = [at(shot(u_hat_n=n, u_hat_t=0.0), 5.5, 0.80) for n in (11.0, 12.0)]     # the 12th hat, the 12th roundel
    assert hat[1] > hat[0] + 60
    lead = lambda img: np.abs(np.diff(img.sum(axis=2), axis=1)).mean()    # noqa: E731
    full = dict(u_crash=1.0, u_bar=0.9)
    whole, once, twice = (lead(shot(u_split=n, **full)) for n in (0.0, 1.0, 2.0))
    assert whole < once < twice                                           # each snare, more lead
    assert shot(u_voice=1.0).mean() > rest.mean() + 2                     # dust shows the shafts


def test_the_harmonograph_draws_the_ratios_of_the_chord():
    from core.shadertoy import uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/harmonograph_arc.glsl", 240
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    toy = _toy(load(path)["image"], size=(size, size), extra=tuple(knobs))
    base = dict(u_chord=pack_chord([48, 52, 55]), u_chord_t=9.0, u_voice=0.0, u_play=0.1, u_bass=0.0)
    shot = lambda **kw: toy.render(1.0, **{**knobs, **base, **kw}).astype(int)    # noqa: E731
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    rest = shot()
    assert diff(shot(u_chord=pack_chord([48, 51, 55])), rest) > 4         # major and minor: two figures
    # the wire gets from one chord to the next: it starts as the old one and ends as the new
    f = pack_chord([53, 57, 60])
    going = dict(u_chord=f, u_chord_was=base["u_chord"])
    assert diff(shot(u_chord_t=0.0, **going), rest) < 0.5
    assert diff(shot(**going), shot(u_chord=f)) < 0.5
    # a note alone still draws (with its fifth and octave), and so does a chord of four
    assert shot(u_chord=48.0).max() > 100 and shot(u_chord=pack_chord([48, 52, 55, 58])).max() > 100
    # the kick swings it wider: light farther from the middle
    y, x = np.mgrid[0:size, 0:size]
    out = np.hypot(x - size / 2, y - size / 2)
    reach = lambda img: (np.quantile(out[img.max(axis=2) > 90], 0.98))    # noqa: E731
    assert reach(shot(u_kick_t=0.06)) > reach(rest) + 8
    assert diff(shot(u_snare_t=0.1), rest) > 1                            # the pluck
    assert diff(shot(u_hat_n=4.0), rest) > 0.5                            # the beads move ..
    assert diff(shot(u_hat_n=4.0, u_hat_t=0.0), rest) > 0.5               # .. with a flash
    assert diff(shot(u_crash=1.0), rest) > 5
    assert diff(shot(u_tension=1.0), rest) > 2
    assert min(shot(**{k: 1.0}).mean() for k in ("u_bass", "u_play", "u_voice")) > rest.mean() + 0.5


def test_the_magnetic_film_rings_the_notes_of_the_chord_and_remembers_the_hits():
    from core.shadertoy import BUFFERS, uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/ising_domains_arc", 288
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    sh = load(path)

    def run(frames=60, last=1, **kw):                                     # the last frames, a hit falling 6 frames from the end if given as "now"
        toy = _toy(sh["image"], size=(size, size), buffers={b: sh.get(b) for b in BUFFERS}, common=sh["common"],
                   channels=sh["channels"], extra=tuple(knobs))
        for i in range(frames):
            hit = {k: (max(0, i - frames + 6) / 30 if i >= frames - 6 else 9.0) if v == "now" else v for k, v in kw.items()}
            out = toy.render(i / 30, **{**knobs, "u_chord": pack_chord([48, 52, 55]), "u_bass": 0.15, "u_voice": 0.0, "u_bar": 1 + i / 60, **hit})
        return out.astype(int)
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    rest = run()
    assert rest.std() > 25 and np.array_equal(rest, run())                # domains out of noise, the same every time

    def rings(img, clock):                                                # how alike the film is all round a magnet, ring by ring
        a = clock / 12 * 2 * np.pi
        cx, cy = size / 2 * (1 + 0.6 * np.sin(a)), size / 2 * (1 - 0.6 * np.cos(a))
        t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        g = img.max(axis=2)
        circle = lambda r: g[(cy + r * np.sin(t)).astype(int), (cx + r * np.cos(t)).astype(int)].std()    # noqa: E731
        return np.mean([circle(r) for r in range(6, 26, 2)])
    assert rings(rest, 4) < 0.6 * rings(rest, 8)                          # E has a magnet, A flat has none
    moved = run(u_chord=pack_chord([53, 56, 60]))                         # F minor: a flat has one now
    assert rings(moved, 8) < 0.6 * rings(moved, 4)
    lit = lambda img: (img.max(axis=2) > 110).mean()                      # noqa: E731
    assert lit(run(u_bass=1.0)) > lit(rest) + 0.08                        # the field: bright swallows dark
    grains = lambda img: np.abs(np.diff(img.max(axis=2), axis=1)).mean()  # noqa: E731
    assert grains(run(u_snare_t="now")) > grains(rest) * 1.15             # the snare's heat
    assert diff(run(u_kick_t="now"), rest) > 5 and diff(run(u_hat_t="now"), rest) > 2
    assert diff(run(u_crash=1.0), rest) > 15 and diff(run(u_voice=1.0), rest) > 3
    # the same film at any size of picture
    big = _toy(sh["image"], size=(2 * size, 2 * size), buffers={b: sh.get(b) for b in BUFFERS}, common=sh["common"],
               channels=sh["channels"], extra=tuple(knobs))
    for i in range(60):
        out = big.render(i / 30, **{**knobs, "u_chord": pack_chord([48, 52, 55]), "u_bass": 0.15, "u_voice": 0.0, "u_bar": 1 + i / 60})
    small = out.reshape(size, 2, size, 2, 3).mean(axis=(1, 3))
    assert np.corrcoef(small.ravel(), rest.ravel())[0, 1] > 0.9


def test_the_cathedral_is_shaped_by_the_mouth_and_remembers_what_was_sung():
    from core.shadertoy import BUFFERS, uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/vocal_cathedral_arc", 200
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    sh = load(path)

    def run(before=None, frames=60, at_end=None, **now):                  # two bars; ``before`` until a beat ago
        toy = _toy(sh["image"], size=(size, size), buffers={b: sh.get(b) for b in BUFFERS}, common=sh["common"],
                   channels=sh["channels"], extra=tuple(knobs))
        for i in range(frames):
            kw = {**knobs, "u_chord": pack_chord([48, 52, 55]), "u_bar": 4 + i / 30, "u_bass": 0.0, **now}
            if before and i < 54:
                kw.update(before)
            if at_end and i >= frames - 4:
                kw.update({k: (i - frames + 4) / 30 for k in at_end})
            out = toy.render(i / 30, 1 / 30, **kw)
        return out.astype(int)
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    rest = run()
    assert rest.std() > 15 and np.array_equal(rest, run())

    # the door: taller for an open mouth, wider for spread lips (the front is the brightest ring round it)
    def door(img):
        lit = img.max(axis=2) > 70
        half = lit[:int(size * 0.72)]
        ys, xs = np.nonzero(half)
        return ys.min(), xs.max() - xs.min()
    tall, low = door(run(u_open=1.0)), door(run(u_open=0.2))
    assert tall[0] < low[0] - 15
    assert door(run(u_wide=1.0))[1] > door(run(u_wide=-1.0))[1] + 10
    # what was sung before still stands behind the door
    assert diff(run(before=dict(u_open=1.0, u_wide=1.0)), run(before=dict(u_open=0.1, u_wide=-1.0))) > 2
    assert diff(run(before=dict(u_level=0.0)), rest) > 2                  # nobody sang: no walls
    assert diff(run(before=dict(u_chord=pack_chord([50, 54, 57]))), rest) > 1     # its windows keep their chord
    for drum in ("u_kick_t", "u_snare_t", "u_hat_t"):
        assert diff(run(at_end=[drum]), rest) > (0.3 if drum == "u_hat_t" else 1.0), drum
    assert run(u_crash=1.0).mean() > rest.mean() + 5 and run(u_play=1.0).mean() > run(u_play=0.0).mean() + 2
    assert diff(run(u_bass=1.0), rest) > 0.5


def test_the_squiggles_are_the_tunes_they_sang():
    from core.shadertoy import BUFFERS, uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/squiggles_arc", 220
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    sh = load(path)

    def run(before=None, frames=70, at_end=None, **now):                  # ``before`` until a beat ago
        toy = _toy(sh["image"], size=(size, size), buffers={b: sh.get(b) for b in BUFFERS}, common=sh["common"],
                   channels=sh["channels"], extra=tuple(knobs))
        for i in range(frames):
            kw = {**knobs, "u_chord": pack_chord([48, 52, 55]), "u_bar": 4 + i / 60, "u_lens": 0.0, **now}
            if before and i < frames - 15:
                kw.update(before)
            if at_end and i >= frames - 4:
                kw.update({k: (i - frames + 4) / 30 for k in at_end})
            out = toy.render(i / 30, 1 / 30, **kw)
        return out.astype(int)
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    rest = run()
    assert rest.std() > 15 and np.array_equal(rest, run())

    def eyes(img, x=(0.35, 0.62)):                                        # the white of the front one's eyes
        cut = img[:, int(size * x[0]):int(size * x[1])].min(axis=2) > 225
        return np.nonzero(cut)[0]
    low, high = eyes(run(u_note1=55.0)), eyes(run(u_note1=66.0))
    assert len(low) > 10 and len(high) > 10 and high.mean() < low.mean() - 15     # a higher note, a higher head
    assert len(eyes(run(u_level1=0.0))) < 0.2 * len(eyes(rest))                   # it sings no more: asleep
    # its colour is its note, and what it sang before trails behind
    assert diff(run(u_note1=61.0), rest) > 1 and diff(run(before=dict(u_note1=67.0)), rest) > 1
    assert diff(run(before=dict(u_level1=0.0)), rest) > 0.5
    for name, other in (("u_note2", 45.0), ("u_level3", 1.0), ("u_mouth1", 1.0), ("u_flinch", 1.0), ("u_play", 0.0)):
        assert diff(run(**{name: other}), rest) > (0.02 if name == "u_mouth1" else 0.05), name
    assert diff(run(u_chord=pack_chord([50, 54, 57])), rest) > 0.3
    blink = run(at_end=["u_snare_t"])
    assert len(eyes(blink, (0, 1))) < 0.5 * len(eyes(rest, (0, 1)))
    assert run(at_end=["u_kick_t"]).mean() > rest.mean() + 2 and run(u_crash=1.0).mean() > rest.mean() + 5
    assert diff(run(before=dict(u_hat_t=0.0)), rest) > 0.1               # a ring down the body
    assert diff(run(u_lens=1.0), rest) > 0.3


def test_the_chip_sends_each_note_down_its_own_track():
    from core.shadertoy import BUFFERS, uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/die_shot_arc", 220
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    sh = load(path)

    def run(before=None, frames=60, at_end=None, **now):                  # two bars; ``before`` until a beat ago
        toy = _toy(sh["image"], size=(size, size), buffers={b: sh.get(b) for b in BUFFERS}, common=sh["common"],
                   channels=sh["channels"], extra=tuple(knobs))
        for i in range(frames):
            kw = {**knobs, "u_chord": pack_chord([48, 52, 55]), "u_bar": 8 + (i - frames) / 60, "u_lens": 0.0,
                  "u_level1": 0.0, "u_level2": 0.0, "u_play": 0.0, **now}
            if before and i < frames - 15:
                kw.update(before)
            if at_end and i >= frames - 4:
                kw.update({k: (i - frames + 4) / 30 for k in at_end})
            out = toy.render(i / 30, 1 / 30, **kw)
        return out.astype(int)
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    rest = run()
    assert rest.std() > 15 and np.array_equal(rest, run())

    def hour(img):                                                        # where round the wall it got brighter, in hours
        ys, xs = np.mgrid[:size, :size]
        x, y = xs - size / 2 + 0.5, size / 2 - 0.5 - ys
        ring = (np.hypot(x, y) > 0.12 * size) & (np.hypot(x, y) < 0.33 * size)
        w = np.clip(img.max(axis=2) - rest.max(axis=2), 0, None) * ring
        return (np.degrees(np.arctan2((w * x).sum(), (w * y).sum())) / 30) % 12
    for part in ("1", "2", "3"):                                          # C on top, G at one o'clock, F at eleven, A at three
        for note, at in ((60, 0), (67, 1), (65, 11), (69, 3)):
            off = abs(hour(run(**{f"u_note{part}": float(note), f"u_level{part}": 1.0})) - at)
            assert min(off, 12 - off) < 0.9, (part, note)
    # what was played before is still on its way; the chord has its wires, and gives the sheets their colours
    assert diff(run(before=dict(u_level1=1.0)), rest) > 0.1 and diff(run(u_play=1.0), rest) > 0.5
    assert diff(run(u_chord=pack_chord([50, 54, 57])), rest) > 3
    for name, other in (("u_kicks", 0.0), ("u_snares", 0.0), ("u_hats", 0.0), ("u_steps", 12.0), ("u_glow", 1.0), ("u_busy", 1.0)):
        assert diff(run(**{name: other}), rest) > 0.1, name
    for drum in ("u_kick_t", "u_snare_t", "u_hat_t"):
        assert run(at_end=[drum]).mean() > rest.mean() + 0.3, drum
    assert diff(run(at_end=["u_hat_t"], u_hat_n=5.0), run(at_end=["u_hat_t"])) > 0.1        # other lamps
    assert run(u_crash=1.0).mean() > rest.mean() + 8 and diff(run(u_lens=1.0), rest) > 0.3


def test_the_doyle_spiral_packs_a_bar_in_a_turn():
    import re
    from pathlib import Path
    from core.shadertoy import BUFFERS, uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/doyle_spiral_arc", 220
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    # the numbers of the packing: discs 0, 1, n and n + 1 (a step, a turn, both) touch, for every bar length
    table = re.findall(r"vec3\(([-\d.]+), ([-\d.]+), ([-\d.]+)\)", Path(path, "buffer_b.glsl").read_text(encoding="utf-8").split("PACKED")[1].split(");")[0])
    assert len(table) == 28
    for n, (g, t, r) in zip(range(5, 33), table):
        a = np.exp(float(g) + 1j * float(t))
        b = np.exp((float(g) + 1j * (float(t) + 2 * np.pi)) / n)
        for x, y in ((1, a), (1, b), (a, b)):
            assert abs(x - y) == pytest.approx(float(r) * (abs(x) + abs(y)), rel=1e-3), n
    sh = load(path)

    def run(before=None, frames=64, at_end=None, **now):                  # two bars, a sixteenth every other frame
        toy = _toy(sh["image"], size=(size, size), buffers={b: sh.get(b) for b in BUFFERS}, common=sh["common"],
                   channels=sh["channels"], extra=tuple(knobs))
        for i in range(frames):
            kw = {**knobs, "u_chord": pack_chord([48, 52, 55]), "u_bar": 4 + i / 32, "u_lens": 0.0, **now}
            if before and i < frames - 16:
                kw.update(before)
            if at_end and i >= frames - 4:
                kw.update({k: (i - frames + 4) / 30 for k in at_end})
            out = toy.render(i / 30, 1 / 30, **kw)
        return out.astype(int)
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    rest = run()
    assert rest.std() > 15 and np.array_equal(rest, run())
    # each part has its place on the discs, and the discs keep what they heard
    for name, other in (("u_note1", 67.0), ("u_level1", 0.0), ("u_note2", 47.0), ("u_level2", 0.0), ("u_play", 0.0),
                        ("u_chord", pack_chord([50, 54, 57]))):
        assert diff(run(**{name: other}), rest) > 0.4, name
        assert diff(run(before={name: other}), rest) > 0.15, name
    assert diff(run(u_level1=0.0, u_level3=1.0), run(u_level1=0.0)) > 0.4           # the third voice takes the lamp
    for drum in ("u_kick_t", "u_snare_t", "u_hat_t", "u_crash_t"):
        assert diff(run(at_end=[drum]), rest) > 0.1, drum
    # a kick two beats ago flashes again with the next one
    twice = run(before=dict(u_kick_t=0.0), at_end=["u_kick_t"])
    assert twice.mean() > run(before=dict(u_kick_t=0.0)).mean() + 2
    for name in ("u_kicks", "u_snares", "u_hats", "u_kicks_next", "u_snares_next", "u_hats_next"):       # the drums to come
        assert diff(run(frames=36, **{name: 65535.0}), run(frames=36)) > 0.03, name
    assert diff(run(u_steps=12.0), rest) > 5 and diff(run(u_lens=1.0), rest) > 0.1


def test_the_fractal_ribbons_carry_the_band_and_fold_on_the_beat():
    from core.shadertoy import BUFFERS, uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/fractal_ribbons_arc", 220
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    sh = load(path)

    def run(before=None, frames=48, at_end=None, **now):                 # a bar and a half
        toy = _toy(sh["image"], size=(size, size), buffers={b: sh.get(b) for b in BUFFERS}, common=sh["common"],
                   channels=sh["channels"], extra=tuple(knobs))
        for i in range(frames):
            kw = {**knobs, "u_chord": pack_chord([48, 52, 55]), "u_bar": 4 + i / 32, "u_lens": 0.0, **now}
            if before and i < frames - 6:
                kw.update(before)
            if at_end and i >= frames - 4:
                kw.update({k: (i - frames + 4) / 30 for k in at_end})
            out = toy.render(i / 30, 1 / 30, **kw)
        return out.astype(int)
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    rest = run()
    assert rest.std() > 15 and np.array_equal(rest, run())
    # each part moves the picture, and what it played a moment ago is still on its ribbon (until it meets a mirror)
    for name, other in (("u_note1", 67.0), ("u_level1", 0.0), ("u_note2", 47.0), ("u_level2", 0.0), ("u_guitar", 0.0),
                        ("u_organ", 0.0), ("u_chord", pack_chord([50, 54, 57]))):
        assert diff(run(**{name: other}), rest) > 0.4, name
        assert diff(run(before={name: other}), rest) > 0.1, name
    quiet = run(u_level1=0.0, u_level2=0.0, u_guitar=0.0, u_organ=0.0)
    assert quiet.mean() < 0.6 * rest.mean()                               # silence: threads
    assert diff(run(u_level1=0.0, u_level3=1.0), run(u_level1=0.0)) > 0.4           # the third voice takes the ribbon
    for drum in ("u_kick_t", "u_snare_t", "u_hat_t", "u_crash_t"):
        assert diff(run(at_end=[drum]), rest) > 0.05, drum
    # everything is mirrored round the middle (the camera looks straight at it on bar 8)
    straight = run(frames=33, u_note1=60.0, u_bar=8.0)
    assert diff(straight, straight[:, ::-1]) < 2.5 and diff(straight, straight[::-1]) < 2.5
    # a fold slides in at the start of a beat, then the figure rests: it changes more there
    steady = [run(frames=1, u_bar=6 + b / 4) for b in (0.02, 0.12, 0.70, 0.80)]
    assert diff(steady[0], steady[1]) > diff(steady[2], steady[3])
    assert diff(run(u_steps=12.0), rest) > 3 and diff(run(u_lens=1.0), rest) > 0.1


def test_the_comb_marbling_keeps_every_stroke():
    from core.shadertoy import BUFFERS, uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/comb_marbling_arc", 220
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    sh = load(path)
    DRUMS = ("u_kick_t", "u_snare_t", "u_hat_t", "u_crash_t")

    def run(hits=None, frames=48, start=4.0, frame=None, early=None, **now):     # a bar and a half
        toy = _toy(sh["image"], size=(size, size), buffers={b: sh.get(b) for b in BUFFERS}, common=sh["common"],
                   channels={**sh["channels"], "image": {**sh["channels"]["image"], **({} if frame is None else {1: "frame"})}}, extra=tuple(knobs))
        for i in range(frames):
            kw = {**knobs, "u_chord": pack_chord([48, 52, 55]), "u_bar": start + i / 32, **now}
            if early and i < 40:
                kw.update(early)
            for drum, at in (hits or {}).items():
                kw[drum] = (i - at) / 30 if i >= at else 9.0 + i / 30
            out = toy.render(i / 30, 1 / 30, frame=frame, **kw)
        return out.astype(int)
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    rest = run()
    assert rest.std() > 40 and np.array_equal(rest, run())
    # nothing hit: straight lines, running out of the middle both ways (the tray is level on bar 8)
    flat = run(frames=33, start=7.0, u_clear=0.0, u_relief=0.0)            # the lamp is above
    assert diff(flat, np.roll(flat, 20, axis=1)) < 1.5 and diff(flat, flat[::-1]) < 8
    # each drum leaves its mark, and the mark is still there a bar later
    marks = {d: run({d: 8}) for d in DRUMS}
    for d in DRUMS:
        assert diff(marks[d], rest) > 1.5, d
    assert diff(marks["u_snare_t"], rest) > 2 * diff(marks["u_hat_t"], rest)       # a comb has more teeth than a needle
    # strokes pile up: the second does not wipe out the first
    both = run({"u_kick_t": 8, "u_snare_t": 20})
    assert min(diff(both, marks["u_kick_t"]), diff(both, run({"u_snare_t": 20}))) > 2
    # the tray is combed straight at the end of the phrase (bar 8)
    late = dict(frames=60, start=6.4)
    assert diff(run({"u_snare_t": 6}, **late), run(**late)) < 0.05
    assert diff(run({"u_snare_t": 6}, u_clear=0.0, **late), run(u_clear=0.0, **late)) > 5
    # what was sung a beat ago is still in the lines; the drop has the bass's colour
    for name, other in (("u_note1", 67.0), ("u_level1", 0.0), ("u_guitar", 0.0), ("u_chord", pack_chord([50, 54, 57]))):
        assert diff(run(**{name: other}), rest) > 2 and diff(run(early={name: other}), rest) > 0.5, name
    assert diff(run({"u_kick_t": 8}, u_note2=44.0), marks["u_kick_t"]) > 0.6 and diff(run(u_note2=44.0), rest) == 0
    assert diff(run({"u_kick_t": 8}, u_level2=0.0), marks["u_kick_t"]) > 0.5
    assert diff(run(u_level1=0.0, u_level3=1.0), run(u_level1=0.0)) > 2             # the third voice takes the line
    # or the clip is marbled: it shows through, combed
    clip = np.zeros((size, size, 3), np.uint8)
    clip[:, : size // 2] = (230, 30, 30)
    plain, combed = run(frame=clip, u_video=1.0), run({"u_kick_t": 8, "u_snare_t": 20}, frame=clip, u_video=1.0)
    assert plain[30:-30, 20:80, 0].mean() > 3 * plain[30:-30, 20:80, 1].mean() and plain[30:-30, -80:-20].mean() < 20
    assert diff(combed, plain) > 4


def test_the_strings_move_as_they_are_played():
    from core.shadertoy import BUFFERS, uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/strings_arc", 360
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    sh = load(path)
    still = dict(u_level1=0.0, u_level2=0.0, u_level3=0.0, u_chord=0.0, u_guitar=0.0, u_organ=0.0, u_lens=0.0,
                 u_kick_t=9.0, u_snare_t=9.0, u_hat_t=9.0, u_crash_t=9.0, u_strum_t=9.0, u_bass_t=9.0)

    def run(frames=20, start=4.0, clocks=(), early=None, notes=None, **now):
        toy = _toy(sh["image"], size=(size, size), buffers={b: sh.get(b) for b in BUFFERS}, common=sh["common"],
                   channels=sh["channels"], extra=tuple(knobs))
        for i in range(frames):
            kw = {**knobs, **still, "u_bar": start + i / 57, **now, **{c: i / 30 for c in clocks}}
            if notes:
                kw["u_note2"] = notes[i]
            if early and i < frames - 8:
                kw.update(early)
            out = toy.render(i / 30, 1 / 30, **kw)
        return out.astype(int)
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    colour = lambda a: (a.max(2) - a.min(2))                              # noqa: E731
    where = lambda a: (colour(a).sum(1) * np.arange(size)).sum() / colour(a).sum()     # noqa: E731  the row it moves in
    rest = run()
    assert rest.std() > 10 and np.array_equal(rest, run()) and colour(rest).mean() < 3        # at rest: steel and lacquer
    # a note is a string: the higher, the further up; the louder, the wider it swings
    rows = [where(run(u_note1=n, u_level1=0.9)) for n in (45.0, 52.0, 59.0, 66.0)]
    assert all(a > b + 15 for a, b in zip(rows, rows[1:]))
    assert abs(where(run(u_note2=45.0, u_level2=0.9)) - rows[0]) < 12                         # the bass's, the same string
    lit = lambda a: (colour(a) > 60).mean()                               # noqa: E731
    soft, loud = run(u_level1=0.3), run(u_level1=1.0)
    assert lit(loud) > 1.5 * lit(soft) > 0
    # it rings on a little after the note, then lies still

    assert diff(run(frames=40, early=dict(u_level1=0.9)), rest) > 0.3 and diff(run(frames=130, start=4.0, early=None), run(frames=130)) == 0
    assert diff(run(u_level1=0.0, u_level3=0.9, u_note3=52.0), rest) > 0.5                    # the third voice takes the bow
    # a jump from one note to another leaves the strings between them alone
    leap = lambda notes: run(frames=20, u_level2=0.9, notes=notes)        # noqa: E731
    far, slid = leap([34.0] * 10 + [44.0] * 10), leap([34.0] * 10 + [36.5, 39.0, 41.5] + [44.0] * 7)
    middle = slice(*sorted(int(where(run(u_note2=n, u_level2=0.4))) for n in (41.0, 37.0)))
    assert np.abs(far - slid)[middle].mean() < 2 and lit(slid[middle]) <= lit(far[middle]) + 0.01
    # a strum: six strings, one after another
    chord = dict(u_chord=pack_chord([48, 52, 55]), u_guitar=0.9)
    first, all_ = run(frames=2, clocks=["u_strum_t"], **chord), run(frames=12, clocks=["u_strum_t"], **chord)
    assert lit(all_) > 1.7 * lit(first) > 0
    assert diff(all_, run(frames=12, clocks=["u_strum_t"], u_chord=pack_chord([50, 54, 57]), u_guitar=0.9)) > 1
    assert diff(run(u_organ=0.9, **chord), run(**chord)) > 1
    for drum in ("u_kick_t", "u_snare_t", "u_hat_t", "u_crash_t"):
        assert diff(run(frames=6, clocks=[drum]), run(frames=6)) > 0.05, drum


def test_the_mask_channels_reach_the_shader():
    code = "void mainImage(out vec4 o, in vec2 f){ o = vec4(texture(iChannel0, f / iResolution.xy).rrr, 1.0); }"
    toy = _toy(code, channels={"image": {0: "mask_distance"}})
    m = np.zeros((H, W), np.uint8)
    m[:, : W // 2] = 200
    out = toy.render(1.0, mask=m)
    assert out[H // 2, 5, 0] > 190 and out[H // 2, W - 5, 0] < 10
    with pytest.raises(ValueError, match="mask track"):
        ShadertoyLayer({"file": "shaders/shadertoy/julia_figuras_arc.glsl"}, [], W, H, 30)


def test_subframes_blur_what_moves():
    code = ("void mainImage(out vec4 o, in vec2 f){ float x = fract(iTime * 4.0) * iResolution.x;"
            " o = vec4(vec3(abs(f.x - x) < 2.0 ? 1.0 : 0.0), 1.0); }")
    import os, tempfile
    path = os.path.join(tempfile.mkdtemp(), "bar.glsl")
    open(path, "w").write(code)
    try:
        sharp = ShadertoyLayer({"file": path, "start": 0.0}, [], W, H, 30)
        blur = ShadertoyLayer({"file": path, "start": 0.0, "subframes": 6, "shutter": 1.0}, [], W, H, 30)
        for t in (0.0, 1 / 30, 2 / 30):
            a, b = sharp._draw(None, t), blur._draw(None, t)
    except Exception as e:
        if "context" in str(e).lower() or "moderngl" in str(e).lower():
            pytest.skip("no GPU/moderngl context available")
        raise
    lit = lambda img: (img[H // 2, :, 0] > 10).sum()
    assert lit(b) > 2 * lit(a)                                   # the moving bar smeared along its path


def test_cymatic_caustics_responds_to_voices_and_chord_mode():
    knobs = ("u_root", "u_third", "u_mode", "u_tension", "u_kick", "u_depth",
             "u_p0", "u_p1", "u_p2", "u_p3", "u_l0", "u_l1", "u_l2", "u_l3", "u_video")
    toy = _toy(load("shaders/shadertoy/cymatic_caustics_arc.glsl")["image"], extra=knobs)
    calm_min = toy.render(2.0, u_mode=0.0, u_l0=0.0, u_kick=0.0)
    calm_maj = toy.render(2.0, u_mode=1.0, u_l0=0.0, u_kick=0.0)
    voiced = toy.render(2.0, u_mode=0.0, u_p0=60.0, u_l0=1.0, u_p1=64.0, u_l1=1.0, u_kick=0.0)
    kicked = toy.render(2.0, u_mode=0.0, u_l0=0.0, u_kick=0.9)
    assert calm_min.std() > 12                                   # distinct caustic filaments, not flat
    assert np.abs(calm_min.astype(int) - calm_maj).mean() > 3    # minor (4-fold) vs major (6-fold)
    assert np.abs(voiced.astype(int) - calm_min).mean() > 5      # sounding notes add wave interference & glow
    assert np.abs(kicked.astype(int) - calm_min).mean() > 4      # kick sends a shock wave and deepens focus



def test_marbles_light_hop_and_glass_follow_the_music():
    knobs = ("u_p0", "u_p1", "u_p2", "u_p3", "u_l0", "u_l1", "u_l2", "u_l3",
             "u_hop", "u_kick", "u_root", "u_mode", "u_tension", "u_orbit", "u_video")
    toy = _toy(load("shaders/shadertoy/marbles_arc.glsl")["image"], extra=knobs)
    calm = toy.render(2.0)
    lit = toy.render(2.0, u_p0=60.0, u_l0=1.0, u_p1=64.0, u_l1=1.0, u_p2=67.0, u_l2=1.0)
    hop = toy.render(2.0, u_hop=0.5)
    minor = toy.render(2.0, u_mode=0.0)
    tense = toy.render(2.0, u_tension=1.0)
    assert calm.std() > 4                                         # marbles and highlights, not a flat frame
    assert lit.mean() > calm.mean() + 2                           # sounding notes light their marbles
    assert np.abs(hop.astype(int) - calm).mean() > 1              # mid-hop the marbles are off the floor
    assert np.abs(minor.astype(int) - calm).mean() > 0.5          # smoky glass in minor
    assert np.abs(tense.astype(int) - calm).mean() > 0.2          # dispersion splits the glass's edges



def test_orrery_gears_escapement_and_chord_lenses_follow_the_music():
    knobs = ("u_steps", "u_turn", "u_tick", "u_escape", "u_kick",
             "u_t0", "u_t1", "u_t2", "u_t3", "u_size", "u_mode", "u_video")
    toy = _toy(load("shaders/shadertoy/orrery_arc.glsl")["image"], extra=knobs)
    base = toy.render(1.0, u_steps=16.0, u_turn=1.0, u_tick=0.0, u_size=3.0)
    five_four = toy.render(1.0, u_steps=20.0, u_turn=1.0, u_tick=0.0, u_size=3.0)
    ticked = toy.render(1.0, u_steps=16.0, u_turn=2.0, u_tick=1.0, u_escape=0.8, u_size=3.0)
    kicked = toy.render(1.0, u_steps=16.0, u_turn=1.0, u_tick=0.0, u_kick=1.0, u_size=3.0)
    seventh = toy.render(1.0, u_steps=16.0, u_turn=1.0, u_tick=0.0, u_t0=0.0, u_t1=4.0, u_t2=7.0, u_t3=10.0, u_size=4.0)
    assert base.std() > 15                                        # detailed brass gears and beams on obsidian
    assert np.abs(five_four.astype(int) - base).mean() > 1.5      # 5/4 changes sun-wheel tooth count & bezel
    assert np.abs(ticked.astype(int) - base).mean() > 1.5         # hi-hat rocks the anchor & steps the gears
    assert kicked.mean() > base.mean()                            # kick lights the central hairspring & beams
    assert np.abs(seventh.astype(int) - base).mean() > 4          # chord tones move the astrolabe arms & lenses


def test_mycelium_physarum_connects_chords_pulses_on_kick_and_laces_on_snare():
    from core.shadertoy import BUFFERS
    knobs = ("u_kick", "u_snare", "u_t0", "u_t1", "u_t2", "u_t3",
             "u_size", "u_mode", "u_voice", "u_vlevel", "u_flow", "u_video")

    def run_sim(frames=16, **kw):
        sh = load("shaders/shadertoy/mycelium_arc")
        toy = _toy(sh["image"], buffers={b: sh.get(b) for b in BUFFERS}, common=sh.get("common", ""),
                   channels=sh["channels"], extra=knobs)
        out = None
        for i in range(frames):
            out = toy.render(i / 30.0, **kw)
        return out

    arteries = run_sim(16, u_t0=0.0, u_t1=4.0, u_t2=7.0, u_size=3.0, u_mode=0.0, u_snare=0.0)
    other_chord = run_sim(16, u_t0=2.0, u_t1=6.0, u_t2=9.0, u_t3=0.0, u_size=4.0, u_mode=0.0, u_snare=0.0)
    laced = run_sim(16, u_t0=0.0, u_t1=4.0, u_t2=7.0, u_size=3.0, u_mode=0.0, u_snare=1.0)
    pulsed = run_sim(16, u_t0=0.0, u_t1=4.0, u_t2=7.0, u_size=3.0, u_mode=0.0, u_kick=0.9)
    major = run_sim(16, u_t0=0.0, u_t1=4.0, u_t2=7.0, u_size=3.0, u_mode=1.0, u_snare=0.0)
    repeat = run_sim(16, u_t0=0.0, u_t1=4.0, u_t2=7.0, u_size=3.0, u_mode=0.0, u_snare=0.0)
    assert arteries.std() > 15                                        # bright bioluminescent hyphae on dark agar
    assert np.array_equal(arteries, repeat)                           # 100% deterministic multipass simulation
    assert np.abs(other_chord.astype(int) - arteries).mean() > 2.0    # chord change reorganises colonies & veins
    assert np.abs(laced.astype(int) - arteries).mean() > 1.5          # snare sensor_angle switches morphology
    assert pulsed.mean() > arteries.mean() + 1.0                      # kick conducts bioluminescent wave along veins
    assert major[..., 0].mean() > arteries[..., 0].mean() + 3.0       # major shifts palette to warm golden amber


def test_lightning_cage_pitch_snare_and_faraday_mask_follow_the_music():
    knobs = ("u_p0", "u_p1", "u_p2", "u_p3", "u_l0", "u_l1", "u_l2", "u_l3",
             "u_snare", "u_kick", "u_flux", "u_mode", "u_tension",
             "u_fx", "u_fy", "u_fsize", "u_mask", "u_video")
    sh = load("shaders/shadertoy/lightning_cage_arc.glsl")
    toy = _toy(sh["image"], extra=knobs)
    calm = toy.render(1.5)
    bass_arc = toy.render(1.5, u_p0=38.0, u_l0=1.0)               # D2: same electrode (2), thick plasma
    treble_arc = toy.render(1.5, u_p0=86.0, u_l0=1.0)             # D6: same electrode (2), thin jagged filament
    snare_burst = toy.render(1.5, u_p0=38.0, u_l0=1.0, u_snare=1.0)
    assert calm.std() > 8                                         # cage, electrodes and St. Elmo corona
    assert treble_arc.mean() > calm.mean() + 1.5                  # a sounding note fires an arc from its electrode
    assert bass_arc.mean() > treble_arc.mean() + 0.4              # low octave = thicker plasma column than high octave
    assert np.abs(bass_arc.astype(int) - treble_arc).mean() > 1.0 # octave changes spatial frequency & morphology
    assert snare_burst.mean() > bass_arc.mean() + 3.0             # snare fires cross-cage disruptive flashover

    # Faraday silhouette mode (channel1: mask_distance): interior of the figure stays shielded (E = 0)
    mask = np.zeros((H, W), np.uint8)
    mask[H // 4: 3 * H // 4, W // 3: 2 * W // 3] = 220            # well inside the figure (> 128)
    toy_m = _toy(sh["image"], extra=knobs, channels={"image": {1: "mask_distance"}})
    masked = toy_m.render(1.5, mask=mask, u_p0=45.0, u_l0=1.0, u_snare=1.0, u_mask=1.0, u_fx=0.5, u_fy=0.5)
    assert masked[H // 2, W // 2].mean() < 15                     # center of figure is dark & Faraday-shielded
    assert masked.max() > 180                                     # while bright arcs strike outside & on the contour


def test_origami_tessellations_breathing_and_bistable_kick_follow_the_music():
    from core.shadertoy import uniforms_of
    path = "shaders/shadertoy/origami_arc.glsl"
    us = uniforms_of(path)
    assert all(u["about"] for u in us)
    knobs = {u["name"]: u["default"] for u in us}
    sh = load(path)
    toy = _toy(sh["image"], extra=tuple(knobs), channels={"image": {0: "frame"}})

    miura = toy.render(2.0, **{**knobs, "u_mode": 1.0, "u_size": 3.0, "u_tension": 0.0, "u_breath": 0.75})
    resch = toy.render(2.0, **{**knobs, "u_mode": 0.0, "u_size": 3.0, "u_tension": 0.0, "u_breath": 0.75})
    tetrad = toy.render(2.0, **{**knobs, "u_mode": 1.0, "u_size": 4.0, "u_tension": 0.0, "u_breath": 0.75})
    tense = toy.render(2.0, **{**knobs, "u_mode": 0.0, "u_size": 3.0, "u_tension": 0.95, "u_breath": 0.75})
    open_sheet = toy.render(2.0, **{**knobs, "u_mode": 1.0, "u_size": 3.0, "u_breath": 0.05})
    popped = toy.render(2.0, **{**knobs, "u_mode": 1.0, "u_size": 3.0, "u_breath": 0.75, "u_kick": 0.9})
    latched = toy.render(2.0, **{**knobs, "u_mode": 1.0, "u_size": 3.0, "u_breath": 0.75, "u_flip": 1.0})

    assert miura.std() > 25 and resch.std() > 25                  # high-contrast raking relief on paper facets
    assert np.abs(miura.astype(int) - resch).mean() > 15          # major (Miura-ori) vs minor (Ron Resch)
    assert np.abs(tetrad.astype(int) - miura).mean() > 8          # 7th chord unfolds reverse-fold ridge channels
    assert np.abs(tense.astype(int) - resch).mean() > 10          # tension twists creases chirally
    assert np.abs(open_sheet.astype(int) - miura).mean() > 12     # dihedral breathing contracts & raises the folds
    assert np.abs(popped.astype(int) - miura).mean() > 15         # kick pops mountains into valleys under grazing light
    assert np.abs(latched.astype(int) - miura).mean() > 15        # latched flip holds the inverted bistable relief

    # Camera crane choreography (u_cam): walks forward, zooms, and tilts the horizon across phrases
    tripod = toy.render(2.0, **{**knobs, "u_cam": 0.0, "u_bar": 3.2, "u_mode": 1.0, "u_breath": 0.75})
    horizon_skim = toy.render(2.0, **{**knobs, "u_cam": 1.0, "u_bar": 3.2, "u_mode": 1.0, "u_breath": 0.75})
    birdseye = toy.render(4.0, **{**knobs, "u_cam": 1.0, "u_bar": 6.4, "u_mode": 1.0, "u_breath": 0.75})
    assert np.abs(horizon_skim.astype(int) - tripod).mean() > 12  # active crane leaves fixed tripod pose
    assert np.abs(birdseye.astype(int) - horizon_skim).mean() > 12  # zooms & changes horizon angle across stages

    # u_video prints the underlying clip onto the folded paper facets
    checker = np.zeros((H, W, 3), np.uint8)
    checker[::2, :, 1] = 240
    printed = toy.render(2.0, frame=checker, **{**knobs, "u_mode": 1.0, "u_breath": 0.75, "u_video": 0.85})
    assert np.abs(printed.astype(int) - miura).mean() > 10


def test_the_cubes_write_the_chord_before_it_sounds():
    from core.shadertoy import BUFFERS, uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/voxel_glyph_arc", 360
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    sh = load(path)
    toy = _toy(sh["image"], size=(size, size), buffers={b: sh.get(b) for b in BUFFERS}, common=sh["common"],
               channels=sh["channels"], extra=tuple(knobs))
    still = dict(u_since=5.0, u_next=0.0, u_next_t=-1000.0, u_bar=2.0, u_level1=0.0, u_level2=0.0, u_guitar=0.0, u_organ=0.0,
                 u_lens=0.0, u_kick_t=9.0, u_snare_t=9.0, u_hat_t=9.0, u_crash_t=9.0)
    run = lambda **now: toy.render(0.0, 1 / 60, **{**knobs, **still, **now}).astype(int)      # noqa: E731
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    a, dm7, bb = pack_chord([57, 61, 64]), pack_chord([50, 53, 57, 60]), pack_chord([58, 62, 65])
    swarm, word = run(u_chord=0.0), run(u_chord=a)
    bright = lambda f: (f.min(2) > 150).mean()                            # noqa: E731
    assert np.array_equal(word, run(u_chord=a)) and bright(word) > 0.08 > 0.01 > bright(swarm)   # no chord: no word
    # the same chord however it is voiced; another chord, another word; flats when asked
    assert diff(run(u_chord=pack_chord([57, 64, 69, 73])), word) < 25 and diff(run(u_chord=dm7), word) > 10
    assert diff(run(u_chord=bb, u_flats=1.0), run(u_chord=bb)) > 5 and np.array_equal(run(u_flats=1.0, u_chord=a), word)
    # the word that comes stands complete as it sounds, is on its way before that, and has not begun long before
    ahead = lambda t: run(u_chord=a, u_since=4.0, u_next=dm7, u_next_t=-t)     # noqa: E731
    assert np.array_equal(ahead(2.0), word)
    sounds = run(u_chord=dm7)
    letters = lambda f: f.min(2) > 150                                    # noqa: E731
    same = lambda f, g: (letters(f) & letters(g)).sum() / max(1, (letters(f) | letters(g)).sum())   # noqa: E731
    assert same(ahead(0.001), sounds) > 0.7 > 0.4 > same(ahead(0.35), sounds)
    # kick, snare, the bar's steps, crash, voice, bass, organ, guitar: each does something to it
    assert diff(run(u_chord=a, u_kick_t=0.04), word) > 3 and diff(run(u_chord=a, u_snare_t=0.1, u_snare_n=1.0), word) > 3
    assert diff(run(u_chord=a, u_snare_t=9.0, u_snare_n=4.0), word) < 0.5                     # four quarters: round again
    on = [np.abs(run(u_chord=a, u_kicks=float(1 << k), u_bar=2.0 + (k + 0.6) / 16)
                 - run(u_chord=a, u_bar=2.0 + (k + 0.6) / 16)).sum((0, 2)) for k in (0, 15)]
    where = [(c * np.arange(size)).sum() / c.sum() for c in on]
    assert where[0] < size * 0.42 and where[1] > size * 0.58                                   # the first step is on the left
    assert same(run(u_chord=a, u_crash_t=0.12), word) < 0.4
    low, high = (np.abs(run(u_chord=a, u_level1=1.0, u_note1=n) - word).sum((1, 2)) for n in (50.0, 76.0))
    assert (low * np.arange(size)).sum() / low.sum() > (high * np.arange(size)).sum() / high.sum() + 40
    assert all(diff(run(u_chord=a, **{k: 0.9}), word) > 0.5 for k in ("u_level2", "u_organ", "u_guitar"))


def test_the_led_stage_runs_the_bar_s_drums_up_its_screens():
    from core.shadertoy import uniforms_of
    from core.video.layers import pack_chord
    path, w, h = "shaders/shadertoy/led_stage_arc.glsl", 216, 216
    shader = load(path)
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    toy = _toy(shader["image"], size=(w, h), extra=tuple(knobs), channels={"image": {0: "frame"}})
    quiet = {k: 0.0 for k in ("u_kicks", "u_snares", "u_hats", "u_kicks_was", "u_snares_was", "u_hats_was", "u_haze", "u_cut")}
    base = dict(quiet, u_kick_t=9.0, u_snare_t=9.0, u_hat_t=9.0, u_crash_t=9.0, u_chord=pack_chord([48, 52, 55]))
    shot = lambda frame=None, **kw: toy.render(1.0, frame=frame, **{**knobs, **base, **kw}).astype(int)      # noqa: E731
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    at = lambda s: 8.0 + (s + 0.15) / 16.0                                # noqa: E731   just into a step

    def where(a, b):                                                     # how far up the frame (0 the bottom) b differs from a
        d = np.abs(a - b).sum(axis=2)
        return 1.0 - (d * np.arange(h)[:, None]).sum() / d.sum() / h
    # a kick on a step lights that step's screens, higher the later in the bar, and nothing before its time
    lit = [where(shot(u_bar=at(s)), shot(u_bar=at(s), u_kicks=float(1 << s))) for s in (0, 3, 5, 14)]
    assert lit == sorted(lit) and lit[-1] > lit[0] + 0.3
    assert diff(shot(u_bar=at(5)), shot(u_bar=at(5), u_kicks=float(1 << 6))) < 1e-6
    # the bar before's last screens go on fading over the barline
    assert diff(shot(u_bar=at(0)), shot(u_bar=at(0), u_kicks_was=float(1 << 14))) > 0.2
    # a kick in the root's colour (C: red), a snare white, a hat only round the edge
    rest = shot(u_bar=at(8))
    kick, snare, hat = (shot(u_bar=at(8), **{k: 256.0}) for k in ("u_kicks", "u_snares", "u_hats"))
    gain = lambda img: (img - rest)[np.abs(img - rest).sum(axis=2) > 60].mean(axis=0)           # noqa: E731
    assert gain(kick)[0] > gain(kick)[1:].max() + 40
    assert np.ptp(gain(snare)) < 0.5 * gain(snare).max()
    area = lambda img: (np.abs(img - rest).sum(axis=2) > 60).sum()        # noqa: E731
    assert 0 < area(hat) < 0.6 * area(snare)
    assert diff(shot(u_steps=12.0, u_bar=8.0 + 6.1 / 12.0, u_kicks=64.0), shot(u_steps=12.0, u_bar=8.0 + 6.1 / 12.0)) > 0.3     # 3/4
    # the hits also act on the whole hall, at once
    for knob, much in (("u_kick_t", 2.0), ("u_snare_t", 2.0), ("u_hat_t", 0.4), ("u_crash_t", 3.0)):
        assert diff(shot(u_bar=at(2), **{knob: 0.05}), shot(u_bar=at(2))) > much, knob
    # voice, guitar, bass and organ each have their own light
    for knob in ("u_voice", "u_play", "u_bass", "u_haze"):
        assert shot(u_bar=at(2), **{knob: 1.0}).mean() > shot(u_bar=at(2), **{knob: 0.0}).mean() + 0.3, knob
    assert diff(shot(u_bar=9.99, u_cut=2.0), shot(u_bar=10.01, u_cut=2.0)) > 8          # another camera
    assert diff(shot(u_bar=at(2)), shot(u_bar=at(2), u_chord=pack_chord([50, 54, 57]))) > 3
    green = np.zeros((h, w, 3), np.uint8)
    green[..., 1] = 255                                                   # a clip on the screens
    out = shot(frame=green, u_bar=at(2), u_video=1.0) - shot(u_bar=at(2))
    assert out[..., 1].mean() > out[..., 0].mean() + 5


def test_the_led_stage_and_blender_film_the_band_through_the_same_camera():
    """The screen on the stage's front falls on the pixels Blender's camera would put it on."""
    from core.blender.camera import place
    from core.shadertoy import uniforms_of
    from core.video.blender_layer import euler_xyz
    path, w, h, lens = "shaders/shadertoy/led_stage_arc.glsl", 270, 480, 28.0
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    toy = _toy(load(path)["image"], size=(w, h), extra=tuple(knobs), channels={"image": {0: "frame"}})
    dark = {k: 0.0 for k in ("u_kicks", "u_snares", "u_hats", "u_kicks_was", "u_snares_was", "u_hats_was", "u_haze", "u_voice",
                             "u_play", "u_bass")}
    scale, deck, lip, rim = 0.48, 0.20, -1.32, 0.034                      # led_stage_arc.glsl: BAND, deck, lip; its rim is lit anyway
    corners = [np.array([0.65 + x / scale, (lip + 0.62) / scale, (y - deck) / scale]) for x in (rim - 0.80, 0.80 - rim)
               for y in (0.015 + rim, 0.185 - rim)]
    for azimuth, elevation, distance in ((0, 3, 8.0), (-24, 6, 7.0), (20, 12, 7.5)):
        shot = {"target": [0.65, 0.0, 1.2], "azimuth": azimuth, "elevation": elevation, "distance": distance}
        eye, turn = place(shot)
        seen = [(np.asarray(c) - eye) @ euler_xyz(*turn) for c in corners]            # the camera's own axes: it looks down -z
        px = [(w / 2 + p[0] / -p[2] * lens / 18.0 * h / 2, h / 2 - p[1] / -p[2] * lens / 18.0 * h / 2) for p in seen]
        cam = dict(u_band=1.0, u_lens=lens, u_eye_x=eye[0], u_eye_y=eye[1], u_eye_z=eye[2],
                   u_to_x=0.65, u_to_y=0.0, u_to_z=1.2, u_kick_t=9.0, u_snare_t=9.0, u_hat_t=9.0, u_crash_t=9.0, u_bar=8.01)
        off, lit = (toy.render(1.0, frame=None, **{**knobs, **dark, **cam, "u_snares": s}).astype(int) for s in (0.0, 1.0))
        ys, xs = np.where((lit - off).min(axis=2) > 90)                   # a snare on the first step: that screen, white
        assert abs(xs.min() - min(p[0] for p in px)) < 3 and abs(xs.max() - max(p[0] for p in px)) < 3
        assert abs(ys.min() - min(p[1] for p in px)) < 3 and abs(ys.max() - max(p[1] for p in px)) < 3


def test_the_led_stage_puts_light_and_crowd_before_the_band():
    from core.shadertoy import uniforms_of
    path, w, h = "shaders/shadertoy/led_stage_arc.glsl", 180, 320
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    toy = _toy(load(path)["image"], size=(w, h), extra=tuple(knobs), channels={"image": {0: "frame"}})
    below = np.full((h, w, 3), 90, np.uint8)
    shot = lambda **kw: toy.render(1.0, frame=below, **{**knobs, "u_band": 2.0, "u_lens": 28.0, "u_kick_t": 9.0,        # noqa: E731
                                                       "u_snare_t": 9.0, "u_crash_t": 9.0, **kw}).astype(int)
    calm = shot()
    assert np.abs(calm[: h // 2] - 90).max() <= 2                         # nothing happening: the band shows as it is
    assert calm[-20:].mean() < 30                                         # the crowd covers the bottom
    assert (shot(u_kick_t=0.1) - calm).max() > 60                         # lasers
    assert (shot(u_snare_t=0.02) - calm).max() > 60                       # beams
    assert np.abs(shot(u_crash_t=0.4) - calm).mean() > 2                  # smoke


def test_each_stem_totem_lives_only_by_its_own_stem():
    from core.shadertoy import uniforms_of
    from core.video.layers import pack_chord
    path, w, h = "shaders/shadertoy/stem_totems_arc.glsl", 320, 320
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    toy = _toy(load(path)["image"], size=(w, h), extra=tuple(knobs))
    levels, runs = [f"u_level{i}" for i in range(1, 7)], [f"u_run{i}" for i in range(1, 7)]
    base = dict({k: 0.0 for k in levels}, u_kick_t=9.0, u_hat_t=9.0, u_crash_t=9.0, u_tour=0.0, u_chord=pack_chord([48, 52, 55]))
    shot = lambda **kw: toy.render(1.0, **{**knobs, **base, **kw}).astype(int)      # noqa: E731
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    dark = shot()
    assert dark.mean() < 12                                               # nobody plays: a dark room
    # each stem lights its own screen, left to right in the order given
    lit = [np.abs(shot(**{k: 0.9}) - dark).sum(axis=2) for k in levels]
    middle = [float((d * np.arange(w)).sum() / d.sum()) for d in lit]
    assert middle == sorted(middle) and min(np.diff(middle)) > 10
    # its pattern moves with its own run, and not at all while it rests
    for level, run in zip(levels, runs):
        assert diff(shot(**{level: 0.9}), shot(**{level: 0.9, run: 0.4})) > 0.3, run
        assert diff(dark, shot(**{run: 0.4})) < 1e-6, run
    # louder is brighter, and the loudspeaker goes with it
    assert shot(u_level2=0.3).mean() < shot(u_level2=0.6).mean() < shot(u_level2=1.0).mean()
    # the drums also have their hits; nothing of them shows on a dark drum screen
    for knob in ("u_kick_t", "u_hat_t"):
        assert diff(shot(u_level1=0.8), shot(u_level1=0.8, **{knob: 0.02})) > 0.05, knob
    assert diff(shot(u_level1=0.8), shot(u_level1=0.8, u_snare_n=1.0)) > 0.5
    assert diff(shot(u_level1=0.8), shot(u_level1=0.8, u_snare_n=2.0)) < 1e-6
    assert diff(dark, shot(u_crash_t=0.05)) > 1                           # the crash is the room's
    # the chord colours all of them
    every = {k: 0.8 for k in levels}
    change = np.abs(shot(**every) - shot(**every, u_chord=pack_chord([50, 54, 57]))).sum(axis=2)
    assert all(change[d > 60].mean() > 20 for d in lit)
    # the tour: a screen a bar, the visited one alone in the middle; then two bars of all, and it goes round again
    for bar in range(6):
        tour = dict(u_tour=1.0, u_bar=8.2 + bar)
        off = shot(**tour)
        seen = [np.abs(shot(**tour, **{k: 0.9}) - off).sum(axis=2)[:, w // 3:2 * w // 3].mean() for k in levels]
        assert int(np.argmax(seen)) == bar, (bar, seen)
    assert diff(shot(**every, u_tour=1.0, u_bar=0.2), shot(**every, u_tour=1.0, u_bar=8.2)) < 0.01
    assert diff(shot(**every, u_tour=1.0, u_bar=7.9999), shot(**every, u_tour=1.0, u_bar=8.0)) < 3        # no jump


def test_the_sphere_shows_the_clip_and_the_city_answers_the_drums():
    from core.shadertoy import uniforms_of
    from core.video.layers import pack_chord
    path, w, h = "shaders/shadertoy/sphere_stage_arc.glsl", 240, 320
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    toy = _toy(load(path)["image"], size=(w, h), extra=tuple(knobs), channels={"image": {0: "frame"}})
    base = dict(u_kick_t=9.0, u_snare_t=9.0, u_hat_t=9.0, u_crash_t=9.0, u_video=1.0, u_bar=0.5, u_chord=pack_chord([48, 52, 55]))
    black = np.zeros((h, w, 3), np.uint8)
    shot = lambda frame=black, **kw: toy.render(1.0, frame=frame, **{**knobs, **base, **kw}).astype(int)      # noqa: E731
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    calm = shot()
    # the clip's middle square is on the sphere, the right way up and round; what is beside it is not
    clip, edge = black.copy(), (h - w) // 2
    clip[edge:h // 2, :w // 2], clip[edge:h // 2, w // 2:] = (255, 0, 0), (0, 255, 0)
    clip[h // 2:h - edge, :w // 2], clip[h // 2:h - edge, w // 2:] = (0, 0, 255), (255, 255, 0)
    on = shot(clip)
    ys, xs = np.where((on - calm).max(axis=2) > 60)
    ys, xs = ys[ys < h * 0.55], xs[ys < h * 0.55]                         # the sphere, not its image in the water
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    at = lambda v, u: on[int(y0 + (y1 - y0) * v), int(x0 + (x1 - x0) * u)]      # noqa: E731
    assert [int(np.argmax(at(0.25, u))) for u in (0.35, 0.65)] == [0, 1]
    assert int(np.argmax(at(0.85, 0.3))) == 2 and at(0.85, 0.7)[2] < at(0.85, 0.7)[:2].min()
    beside = clip.copy()
    beside[:edge - 3], beside[h - edge + 3:] = 255, 255
    assert diff(shot(beside), on) < 1.0
    # the line climbs it once a bar
    middle = (x0 + x1) // 2
    line = [int(np.argmax(shot(u_bar=8.0 + f, u_cut=0.0)[y0 - 3:y1 - 3, middle - 6:middle + 6].sum(axis=(1, 2)))) for f in (0.15, 0.4, 0.65, 0.9)]
    assert line == sorted(line, reverse=True) and line[0] - line[-1] > 0.4 * (y1 - y0)
    # without a clip, an eye in the chord's colours; u_video takes it over from its foot up
    eye = shot(clip, u_video=0.0)
    half = shot(clip, u_video=0.4)
    low, high = slice(y1 - 8, y1 - 2), slice(y0 + 3, y0 + 12)
    across = slice(middle - 15, middle + 15)
    assert diff(half[low, across], on[low, across]) < 6 and diff(half[high, across], eye[high, across]) < 6
    assert diff(eye, shot(clip, u_video=0.0, u_chord=pack_chord([50, 54, 57]))) > 3
    assert diff(eye[y0:y1, x0:x1], shot(clip, u_video=0.0, u_sing=1.0)[y0:y1, x0:x1]) > 2
    # the city: a kick in the root's colour (C: red), a snare white, a hat, fireworks
    town = np.ones((h, w), bool)
    town[:, x0 - 6:x1 + 6] = False
    gain = lambda img: (img - calm)[town & (np.abs(img - calm).sum(axis=2) > 60)]           # noqa: E731
    kick, snare = gain(shot(u_kick_t=0.06)), gain(shot(u_snare_t=0.02))
    assert len(kick) > 100 and kick.mean(axis=0)[0] > kick.mean(axis=0)[1:].max() + 30
    assert len(snare) > 100 and np.ptp(snare.mean(axis=0)) < 0.35 * snare.mean(axis=0).max()
    assert diff(calm, shot(u_hat_t=0.01)) > 0.1 and diff(calm, shot(u_crash_t=0.5)) > 1.0
    # voice, guitar, bass and organ
    assert shot(clip, u_voice=1.0)[y0:y1, x0:x1].mean() > shot(clip, u_voice=0.0)[y0:y1, x0:x1].mean() + 15
    assert shot(u_play=1.0)[town].mean() > shot(u_play=0.0)[town].mean() + 1
    assert diff(shot(clip, u_bass=0.0)[y1 + 12:], shot(clip, u_bass=1.0)[y1 + 12:]) > 1
    assert shot(u_haze=1.0)[:y0].mean() > shot(u_haze=0.0)[:y0].mean() + 3
    assert diff(shot(clip, u_bar=3.999), shot(clip, u_bar=4.001)) > 10    # another camera every u_cut bars


def test_each_instrument_grows_its_part_of_the_ornament_mask():
    from core.shadertoy import BUFFERS, uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/ornament_mask_arc", 320
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    parts = ("u_voice", "u_bass", "u_play", "u_haze", "u_riff")
    base = dict(u_kick_t=9.0, u_snare_t=9.0, u_hat_t=9.0, u_crash_t=9.0, u_bar=4.0, u_mouth=0.0, u_chord=pack_chord([48, 52, 55]))
    sh = load(path)
    toy_ = lambda: _toy(sh["image"], size=(size, size), extra=tuple(knobs), common=sh["common"], channels=sh["channels"],      # noqa: E731
                        buffers={b: sh.get(b) for b in BUFFERS})
    draw = lambda toy, **kw: toy.render(1.0, 1 / 60, **{**knobs, **base, **kw}).astype(int)      # noqa: E731
    shot = lambda **kw: draw(toy_(), **kw)                                # noqa: E731
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    full, bare = shot(u_riff=1.0), shot(**dict.fromkeys(parts, 0.0))
    assert np.abs(full - full[:, ::-1]).mean() < 1.0                      # one half is the other's mirror
    # each part in its own place: where the picture is bright only with it
    where = {}
    for part in parts:
        ys, xs = np.nonzero((shot(**{**dict.fromkeys(parts, 0.0), part: 1.0}) - bare).max(axis=2) > 90)
        assert len(ys) > 400, part
        where[part] = ys.mean() / size, np.abs(xs / size - 0.5).mean(), np.abs(xs / size - 0.5).max()
    assert where["u_play"][0] < 0.35 and where["u_riff"][0] < 0.35 and where["u_bass"][0] > 0.65
    assert where["u_riff"][1] < where["u_play"][1] and 0.45 < where["u_voice"][0] < 0.72 and where["u_haze"][2] > 0.40
    # a high note rolls the whiskers up, a low one lets them reach out
    reach = lambda note: np.abs(np.nonzero((shot(**{**dict.fromkeys(parts, 0.0), "u_voice": 1.0, "u_note": note}) - bare).max(axis=2) > 90)[1] / size - 0.5).max()      # noqa: E731
    assert reach(48.0) > reach(63.0) + 0.03
    # a part grows at once and takes a moment to draw back
    toy = toy_()
    draw(toy)
    first = diff(draw(toy, u_bass=0.0), draw(toy_(), u_bass=0.0))
    for _ in range(60):
        last = draw(toy, u_bass=0.0)
    assert first > 5 * max(diff(last, draw(toy_(), u_bass=0.0)), 0.05)
    # two colours, the chord's root (C: red) and the one across the wheel; the crash makes them change places
    sat = full[(full.max(axis=2) > 150) & (np.ptp(full, axis=2) > 0.6 * full.max(axis=2))]
    red, cyan = sat[:, 0] > sat[:, 1:].max(axis=1), sat[:, 0] < sat[:, 1:].min(axis=1)
    assert min(red.sum(), cyan.sum()) > 500 and (red | cyan).mean() > 0.97
    swap = shot(u_riff=1.0, u_crash_t=0.2)
    brow = (full[..., 0] > 200) & (full[..., 1:].max(axis=2) < 90)
    assert np.median(swap[brow][:, 0]) < 80 and np.median(swap[brow][:, 1:].max(axis=1)) > 150
    assert diff(full, shot(u_riff=1.0, u_chord=pack_chord([50, 54, 57]))) > 10
    # the drums: eyes that open for the kick, white outlines, beads; the voice opens the mouth
    white = lambda img: int((img.min(axis=2) > 200).sum())                # noqa: E731
    assert white(shot(u_open=1.0)) > 1.3 * white(shot()) and diff(shot(u_kick_t=0.1), shot()) > 2
    assert white(shot(u_snare_t=0.01)) > white(shot()) + 1500 and white(shot(u_hat_t=0.0)) > white(shot()) + 300
    mouth = np.abs(shot(u_mouth=1.0) - shot()).max(axis=2)[int(size * 0.55):int(size * 0.75), int(size * 0.42):int(size * 0.58)]
    assert (mouth > 90).mean() > 0.1
    assert diff(shot(u_bar=3.99), shot(u_bar=4.01)) > 5                   # another mask every u_cut bars


def test_the_hive_lights_a_chord_as_three_cells_and_tears_its_lids():
    from core.shadertoy import BUFFERS, uniforms_of
    from core.video.layers import pack_chord
    path, size = "shaders/shadertoy/hive_arc", 240
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    base = dict(u_kick_t=9.0, u_snare_t=9.0, u_tick_t=9.0, u_tom1_t=9.0, u_tom2_t=9.0, u_tom3_t=9.0, u_bar=8.5, u_fine=1.0, u_cut=0.0,
                u_bass=0.0, u_guitar=0.0, u_keys=0.8, u_chord=pack_chord([48, 52, 55]))
    sh = load(path)
    toy_ = lambda: _toy(sh["image"], size=(size, size), extra=tuple(knobs), common=sh["common"], channels=sh["channels"],      # noqa: E731
                        buffers={b: sh.get(b) for b in BUFFERS})
    draw = lambda toy, dt=1 / 30, **kw: toy.render(1.0, dt, **{**knobs, **base, **kw}).astype(int)      # noqa: E731
    shot = lambda **kw: draw(toy_(), **kw)                                # noqa: E731
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    # the map of the notes: a fifth to the right, a major third up to the right; so a major chord is three
    # cells round one corner, and a minor one the three round the corner under it
    assert "7 * c.x + 4 * c.y" in sh["common"]
    note = lambda c: (7 * c[0] + 4 * c[1]) % 12                           # noqa: E731
    beside = {(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)}
    for chord, cells in (({0, 4, 7}, [(0, 0), (1, 0), (0, 1)]), ({0, 3, 7}, [(0, 0), (1, 0), (1, -1)])):
        assert {note(c) for c in cells} == chord
        assert all((a[0] - c[0], a[1] - c[1]) in beside for a in cells for c in cells if a != c)
    # the chord lights cells in its three notes' colours, as bright as the keys
    dark = shot(u_chord=0.0)
    lit = shot()
    assert diff(lit, dark) > 3 and diff(shot(u_keys=0.1), dark) < 0.6 * diff(lit, dark)
    import colorsys
    ys, xs = np.nonzero(np.abs(lit - dark).max(axis=2) > 60)
    hues = np.array([colorsys.rgb_to_hsv(*(lit[y, x] / 255))[0] for y, x in zip(ys, xs)])
    for want in (0.95, 0.95 + 1 / 12, 0.95 + 4 / 12):                     # C, G and E, round the circle of fifths from C
        away = np.abs((hues - want + 0.5) % 1 - 0.5)
        assert (away < 0.11).mean() > 0.04, want                          # the amber wax turns the green to lime
    assert diff(lit, shot(u_chord=pack_chord([50, 54, 57]))) > 3
    # the bass swells and lights its own note's larvae, the guitar moves them all, bees and smoke come with their stems
    assert diff(shot(u_bass=1.0, u_bass_note=38.0), lit) > 1 and diff(shot(u_bass=1.0, u_bass_note=38.0), shot(u_bass=1.0, u_bass_note=43.0)) > 1
    assert diff(shot(u_guitar=1.0), lit) > 0.5
    some, many = shot(u_bees=0.4), shot(u_bees=1.0)
    changed = lambda img: (np.abs(img - lit).max(axis=2) > 40).mean()     # noqa: E731
    assert 0.01 < changed(some) < changed(many)
    assert np.ptp(shot(u_smoke=1.0), axis=2).mean() < 0.9 * np.ptp(lit, axis=2).mean()
    # a snare tears some lids, and the wax grows back
    toy = toy_()
    before = draw(toy)
    draw(toy, u_snare_t=0.0)
    for i in range(1, 25):
        torn = draw(toy, u_snare_t=i / 30)
    later = draw(toy)
    assert diff(torn, before) > 2 and diff(later, before) > 2
    for _ in range(140):
        healed = draw(toy)
    assert diff(healed, before) < 0.25 * diff(later, before)
    # kick, snare and the glint that goes right with the bar; three toms, left, middle and right
    assert diff(shot(u_kick_t=0.1), lit) > 3 and diff(shot(u_snare_t=0.05), lit) > 2
    side = lambda img: float((np.abs(img - lit).sum(axis=(0, 2)) * np.arange(size)).sum() / np.abs(img - lit).sum())      # noqa: E731
    glint = lambda f: side_of(shot(u_tick_t=0.0, u_bar=8 + f), shot(u_bar=8 + f))      # noqa: E731
    side_of = lambda a, b: float((np.abs(a - b).sum(axis=(0, 2)) * np.arange(size)).sum() / max(np.abs(a - b).sum(), 1))      # noqa: E731
    assert glint(0.1) + 20 < glint(0.9)
    knocks = [side(shot(**{k: 0.03})) for k in ("u_tom1_t", "u_tom2_t", "u_tom3_t")]
    assert knocks[0] + 15 < knocks[1] < knocks[2] - 15
    assert diff(shot(u_cut=4.0, u_bar=11.99), shot(u_cut=4.0, u_bar=12.01)) > 10      # another camera every u_cut bars


@pytest.mark.parametrize("name", ["hive_arc", "hex_city_arc"])
def test_the_map_of_the_notes_holds_on_both_sides_of_its_middle(name):
    # GLSL leaves % undefined below 0, so what the GPU says is what counts
    code = load(f"shaders/shadertoy/{name}")["common"] + """
        void mainImage(out vec4 o, in vec2 p) { o = vec4(vec3(float(noteOfCell(ivec2(p) - 32)) / 255.0), 1.0); }"""
    got = _toy(code, size=(64, 64)).render(0.0)[::-1, :, 0].astype(int)
    y, x = np.mgrid[-32:32, -32:32]
    assert (got == (7 * x + 4 * y) % 12).all()


def _hex_city(size=(180, 320)):
    from core.shadertoy import BUFFERS, uniforms_of
    from core.video.layers import pack_chord
    path = "shaders/shadertoy/hex_city_arc"
    assert all(u["about"] for u in uniforms_of(path))                    # every knob says what it does
    knobs = {u["name"]: u["default"] for u in uniforms_of(path)}
    knobs.update(u_chord=pack_chord([48, 52, 55]), u_chord1=pack_chord([48, 52, 55]), u_bar=5.3, u_form=0.0, u_fine=1.0, u_voice=0.0)
    sh = load(path)

    def toy(swap=("", "")):
        parts = {b: sh.get(b) for b in BUFFERS}
        assert swap[0] in parts["a"]
        parts["a"] = parts["a"].replace(*swap) if swap[0] else parts["a"]
        return _toy(sh["image"], size=size, extra=tuple(knobs), common=sh["common"], channels=sh["channels"], buffers=parts)

    def draw(t, time=1.0, **kw):
        assert set(kw) <= set(knobs)
        t.render(time, 1 / 30, **{**knobs, **kw})                        # what it remembers is read a frame later
        return t.render(time, 1 / 30, **{**knobs, **kw}).astype(int)
    return toy, draw


def test_the_hex_city_folds_without_a_cut_or_a_seam():
    toy, draw = _hex_city()
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    shapes = [draw(toy(), u_form=float(f)) for f in range(4)]
    assert all(im.std() > 12 for im in shapes)
    assert min(diff(a, b) for i, a in enumerate(shapes) for b in shapes[i + 1:]) > 8
    # it leaves each shape, and comes into the next, little by little: also from the ball to the ground
    for f in range(4):
        assert diff(draw(toy(), u_form=f + 0.002), shapes[f]) < 6, f
        assert diff(draw(toy(), u_form=f + 0.998), shapes[(f + 1) % 4]) < 6, f
    # the tube closes on itself: where the ground meets its other edge makes no difference
    roll = "th = atan(x, w);"
    elsewhere = draw(toy((roll, roll + " if (th < -1.0) th += 6.2831853;")), u_form=2.0)
    assert np.abs(elsewhere - shapes[2]).max() < 30 and diff(elsewhere, shapes[2]) < 0.1
    # by the phrases: four bars each, and the change takes u_melt bars
    by = lambda bar, **kw: draw(toy(), u_bar=bar, u_form=-1.0, **kw)      # noqa: E731
    assert diff(by(6.5), draw(toy(), u_bar=6.5, u_form=1.0)) == 0
    assert diff(by(4.5), draw(toy(), u_bar=4.5, u_form=0.5)) < 0.01


def test_the_hex_city_plays_the_band():
    from core.video.layers import pack_chord
    toy, draw = _hex_city()
    diff = lambda a, b: np.abs(a - b).mean()                              # noqa: E731
    calm = draw(toy())
    # the chord gives the colours, and each column changes in its turn
    d = dict(u_chord=pack_chord([50, 54, 57]))
    new = draw(toy(), **d)
    assert diff(new, calm) > 5
    assert diff(draw(toy(), u_chord_t=0.0, **d), calm) < 1.0 and 1 < diff(draw(toy(), u_chord_t=0.12, **d), new) < diff(calm, new)
    # each drum, in every shape of the world
    for form in range(4):
        still = draw(toy(), u_form=form)
        for hit in (dict(u_kick_t=0.10), dict(u_snare_t=0.02), dict(u_hat_t=0.02), dict(u_crash_t=0.05)):
            assert (np.abs(draw(toy(), u_form=form, **hit) - still).max(axis=2) > 25).mean() > 0.002, (form, hit)
    # a hat strikes further right as the bar goes
    side = lambda bar: (lambda e: float((e.sum(axis=(0, 2)) * np.arange(e.shape[1])).sum() / e.sum()))(      # noqa: E731
        np.abs(draw(toy(), u_bar=bar, u_hat_t=0.0) - draw(toy(), u_bar=bar)))
    assert side(5.15) + 20 < side(5.85)
    # bass and guitar move the city
    assert diff(draw(toy(), u_relief=0.0), draw(toy(), u_relief=1.0)) > 5 and diff(draw(toy(), u_rings=0.0), draw(toy(), u_rings=1.0)) > 5


def test_the_voice_draws_a_trail_in_the_hex_city():
    toy, draw = _hex_city()

    def sung(note):
        """Where across the picture two bars of a held note light it, and how much of that is left four bars later."""
        a, b, out = toy(), toy(), []
        for i in range(180):
            bar = 5.0 + i / 30
            on, off = (draw(t, 1.0, u_bar=bar, u_voice=v if i < 60 else 0.0, u_note=note, u_low=50.0, u_top=70.0) for t, v in ((a, 0.9), (b, 0.0)))
            if i in (59, 179):
                out.append(np.abs(on - off).astype(float))
        first = out[0].sum(axis=(0, 2))
        return float((first * np.arange(len(first))).sum() / first.sum()), out[0].mean(), out[1].mean()
    low, high = sung(53), sung(67)
    assert low[0] + 25 < high[0] and min(low[1], high[1]) > 0.5
    assert high[2] < 0.1 * high[1]
