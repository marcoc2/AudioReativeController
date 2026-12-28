"""painting_flight_arc and fixed image channels (GPU): skips without a moderngl context."""
import numpy as np
import pytest

from core.shadertoy import load

W, H = 36, 64


def _toy(code, **kw):
    try:
        from core.shadertoy import Shadertoy
        return Shadertoy(code, W, H, **kw)
    except Exception as e:                      # only a missing GPU is a skip; bad GLSL must fail
        if "context" in str(e).lower() or "moderngl" in str(e).lower():
            pytest.skip("no GPU/moderngl context available")
        raise


def test_a_fixed_image_channel_reaches_the_shader():
    img = np.zeros((H, W, 3), np.uint8)
    img[:H // 2, :, 0] = 255                                   # red on top
    toy = _toy("void mainImage(out vec4 c, in vec2 f){ c = texture(iChannel1, f / iResolution.xy); }",
               channels={"image": {1: img}})
    for _ in range(2):                                         # uploaded once, read every frame
        out = toy.render(0.0)
        assert out[2, W // 2, 0] > 240 and out[-3, W // 2, 0] < 15


def _flight():
    """A painting all green, its top half far and its bottom half near, over a black frame."""
    painting = np.zeros((H * 4, W * 4, 3), np.uint8)
    painting[..., 1] = 200
    depth = np.zeros_like(painting)
    depth[H * 2:] = 255                                        # the bottom rows (near)
    shader = load("shaders/shadertoy/painting_flight_arc.glsl")
    assert shader["channels"]["image"][0] == "frame"
    return _toy(shader["image"], channels={"image": {0: "frame", 1: painting, 2: depth}})


def test_the_painting_comes_in_from_its_far_end():
    toy = _flight()
    black = np.zeros((H, W, 3), np.uint8)
    knobs = dict(u_start=0.0, u_end=10.0, u_reveal=2.0, u_as=0.7, u_bs=0.7, u_cs=0.7, u_lean=0.0, u_relief=0.05)
    early = toy.render(0.85, frame=black, **knobs).astype(int)
    top, bottom = early[: H // 4, :, 1].mean(), early[-H // 4:, :, 1].mean()
    assert top > 120 and bottom < 40                           # the far half first
    late = toy.render(2.5, frame=black, **knobs).astype(int)
    assert late[..., 1].mean() > 150                           # then all of it


def test_a_note_lights_the_near_things_first():
    toy = _flight()
    black = np.zeros((H, W, 3), np.uint8)
    knobs = dict(u_start=0.0, u_end=10.0, u_reveal=0.0, u_as=0.7, u_bs=0.7, u_cs=0.7, u_lean=0.0, u_relief=0.05,
                 u_wind=0.0, u_motes=0.0)
    still = toy.render(5.0, frame=black, **knobs).astype(int)
    lit = toy.render(5.0, frame=black, u_w0=0.1, **knobs).astype(int)
    gain = lit.sum(-1) - still.sum(-1)
    assert gain[-H // 4:].mean() > 20 > gain[: H // 4].mean()  # the ring starts at the near half


def _striped(w, h):
    """A painting of green stripes, its top half far and its bottom half near."""
    painting = np.zeros((h * 4, w * 4, 3), np.uint8)
    painting[..., 1] = np.where((np.arange(h * 4) // 6) % 2, 220, 60)[:, None]
    painting[..., 0] = 40
    depth = np.zeros_like(painting)
    depth[h * 2:] = 255
    return painting, depth


STILL = dict(u_start=0.0, u_end=10.0, u_reveal=0.0, u_as=0.7, u_bs=0.7, u_cs=0.7, u_lean=0.0, u_relief=0.1,
             u_wind=0.0, u_ring=0.0, u_motes=0.0)


def test_a_pluck_moves_the_near_things_and_not_the_far_ones():
    painting, depth = _striped(W, H)
    shader = load("shaders/shadertoy/painting_flight_arc.glsl")
    toy = _toy(shader["image"], channels={"image": {0: "frame", 1: painting, 2: depth}})
    black = np.zeros((H, W, 3), np.uint8)
    still = toy.render(5.0, frame=black, u_dip=0.0, u_shake=0.0, **STILL).astype(int)
    plucked = toy.render(5.0, frame=black, u_dip=0.0, u_shake=0.0, u_p0=0.06, **STILL).astype(int)
    moved = np.abs(plucked - still).sum(-1)
    assert moved[-H // 3:].mean() > 30 and moved[: H // 4].mean() < 5      # the near half leaps
    dipped = toy.render(5.0, frame=black, u_shake=0.0, u_throb=0.0, u_dip=0.2, u_p0=0.06, **STILL).astype(int)
    assert np.abs(dipped - still).sum(-1)[: H // 4].mean() > 5             # the camera dips: all of it


def test_the_strings_bring_the_colour():
    toy = _flight()
    black = np.zeros((H, W, 3), np.uint8)

    def saturation(**kw):
        out = toy.render(5.0, frame=black, **{**STILL, **kw}).astype(int)
        return (out.max(-1) - out.min(-1)).mean()
    own = saturation()
    assert saturation(u_pale=0.5) < own * 0.7                               # pale without them
    assert saturation(u_pale=0.5, u_swell=1.0) > own                        # full colour with them


def test_a_note_lets_out_fireflies():
    w, h = 90, 160
    painting, depth = _striped(w, h)
    shader = load("shaders/shadertoy/painting_flight_arc.glsl")
    try:
        from core.shadertoy import Shadertoy
        toy = Shadertoy(shader["image"], w, h, channels={"image": {0: "frame", 1: painting, 2: depth}})
    except Exception as e:
        if "context" in str(e).lower() or "moderngl" in str(e).lower():
            pytest.skip("no GPU/moderngl context available")
        raise
    black = np.zeros((h, w, 3), np.uint8)
    knobs = {**STILL, "u_motes": 1.0}
    still = toy.render(5.0, frame=black, **knobs).astype(int)
    lit = toy.render(5.0, frame=black, u_w0=0.5, **knobs).astype(int)
    gain = (lit - still).sum(-1)
    assert (gain > 150).sum() >= 10 and gain.mean() < 25                    # bright points, not a wash
    gone = toy.render(5.0, frame=black, u_w0=5.0, **knobs).astype(int)
    assert np.abs(gone - still).sum(-1).max() < 6                           # out after a few seconds
