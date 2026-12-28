"""blacklight_cover_arc (GPU) and tools/lift_lettering: the GPU tests skip without a moderngl context."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from core.shadertoy import load

W, H = 90, 160

# a view square on to the whole picture, nothing sounding (a knob keeps the value of the
# render before: one a test changes is given in every render of that test)
STILL = dict(u_start=0.0, u_end=10.0, u_as=1.0, u_bs=1.0, u_cs=1.0, u_lean=0.0, u_relief=0.1,
             u_strings=0.0, u_glitter=0.0)


def _toy(title=None):
    """A dull red picture with one neon yellow spot, its left half the figure (near)."""
    picture = np.zeros((H * 4, H * 4, 3), np.uint8)
    picture[...] = (150, 60, 40)
    yy, xx = np.mgrid[: H * 4, : H * 4]
    picture[(yy - H * 2) ** 2 + (xx - H * 2) ** 2 < (H // 4) ** 2] = (235, 230, 20)
    depth = np.zeros_like(picture)
    depth[:, : H * 2] = 230
    shader = load("shaders/shadertoy/blacklight_cover_arc.glsl")
    image = {1: picture, 2: depth}
    if title is not None:
        image[3] = title
    try:
        from core.shadertoy import Shadertoy
        return Shadertoy(shader["image"], W, H, channels={"image": image})
    except Exception as e:                      # only a missing GPU is a skip; bad GLSL must fail
        if "context" in str(e).lower() or "moderngl" in str(e).lower():
            pytest.skip("no GPU/moderngl context available")
        raise


def _spot(out):
    return out[H // 2 - 4: H // 2 + 4, W // 2 - 4: W // 2 + 4].mean()


def test_in_the_dark_only_the_neon_paint_shows():
    toy = _toy()
    lit = toy.render(5.0, **STILL).astype(int)
    dark = toy.render(5.0, u_light_a=0.0, u_light_b=0.0, **STILL).astype(int)
    assert _spot(dark) > 0.8 * _spot(lit) > 80                 # the spot as bright as in the light
    assert dark[H // 5].mean() < 25 < lit[H // 5].mean()       # the paint around it gone


def test_a_kick_moves_the_figure_and_not_what_is_behind_it():
    toy = _toy()
    knobs = {**STILL, "u_dip": 0.0, "u_cx": 0.3, "u_ax": 0.3, "u_bx": 0.3}     # the figure's edge off the middle
    still = toy.render(5.0, **knobs).astype(int)
    kicked = toy.render(5.0, u_k0=0.05, **knobs).astype(int)
    moved = np.abs(kicked - still).sum(-1)
    assert moved.max() > 60                                    # the relief swells: its edge moves
    assert moved[:, -W // 5:].mean() < 3                       # far from it nothing does


def test_a_snare_flares_the_neon_and_leaves_the_rest():
    toy = _toy()
    still = toy.render(5.0, u_split=0.0, **STILL).astype(int)
    hit = toy.render(5.0, u_split=0.0, u_s0=0.04, **STILL).astype(int)
    gain = (hit - still).sum(-1)
    near = gain[H // 2 - 14: H // 2 + 14, W // 2 - 14: W // 2 + 14].mean()
    assert near > 25 and gain[: H // 6].mean() < 4             # a halo round the spot, none far from it
    gone = toy.render(5.0, u_split=0.0, u_s0=1.5, **STILL).astype(int)
    assert np.abs(gone - still).sum(-1).max() < 8


def test_a_ride_stroke_puts_sparks_on_the_figure_only():
    toy = _toy()
    knobs = {**STILL, "u_glitter": 1.0}
    still = toy.render(5.0, **knobs).astype(int)
    lit = toy.render(5.0, u_r0=0.05, **knobs).astype(int)
    gain = (lit - still).sum(-1)
    assert (gain[:, : W // 2 - 4] > 120).sum() >= 4            # bright points on the near half
    assert gain[:, W // 2 + 4:].max() < 10                     # none on what is behind
    other = toy.render(5.4, u_r0=0.05, **knobs).astype(int) - toy.render(5.4, u_r0=1000.0, **knobs).astype(int)
    assert np.abs(other.sum(-1) - gain).max() > 120            # another stroke, other sparks


def test_the_strings_light_up_and_move_with_the_guitar():
    toy = _toy()
    knobs = {**STILL, "u_strings": 1.0}
    none = toy.render(5.0, **STILL).astype(int)
    quiet = toy.render(5.0, **knobs).astype(int)
    loud = toy.render(5.0, u_strum=1.0, **knobs).astype(int)
    rest, sound = (quiet - none).sum(-1), (loud - none).sum(-1)
    assert 0 < rest.mean() < sound.mean() / 3                  # dim at rest, lit while it strums
    assert (sound > 40).sum() > 3 * (rest > 40).sum()         # and wider: they wave and blur


def test_past_its_edges_the_picture_goes_on_as_a_blurred_reflection():
    toy = _toy()
    wide = {**STILL, "u_as": 2.0, "u_bs": 2.0, "u_cs": 2.0, "u_relief": 0.0, "u_dim": 1.0}
    out = toy.render(5.0, **wide).astype(int)
    band = out[: H // 5]                                       # above the picture, which fills the middle half
    assert band.mean() > 40                                    # not left empty
    assert np.abs(band.mean((0, 1)) - (150, 60, 40)).max() < 25      # the picture's own paint
    spot = out[H // 2 - 2: H // 2 + 2, W // 2 - 2: W // 2 + 2].mean((0, 1))
    assert spot[1] > 180                                       # the picture itself still sharp: its spot
    dim = toy.render(5.0, **{**wide, "u_dim": 0.5}).astype(int)
    assert dim[: H // 5].mean() < 0.65 * band.mean()           # and the reflection dimmer when asked
    assert abs(dim[H // 2].mean() - out[H // 2].mean()) < 3


def test_the_title_stays_in_its_corner_whatever_the_camera_does():
    title = np.zeros((40, 120, 4), np.uint8)
    title[10:30, 10:110] = (40, 60, 250, 255)                  # a blue bar on a clear ground
    toy = _toy(title)
    none = toy.render(5.0, u_title=0.0, **STILL).astype(int)
    here = toy.render(5.0, u_title=1.0, **STILL).astype(int)
    blue = (here[..., 2] - none[..., 2]) > 100
    ys, xs = np.nonzero(blue)
    assert len(ys) > 30 and ys.min() > H * 0.8 and xs.max() < W * 0.6       # the bottom left corner
    top = toy.render(5.0, u_title=1.0, u_title_x=1.0, u_title_y=1.0, **STILL).astype(int)
    ys, xs = np.nonzero((top[..., 2] - none[..., 2]) > 100)
    assert ys.max() < H * 0.2 and xs.min() > W * 0.4           # the top right one when asked
    away = {**STILL, "u_cx": 0.8, "u_cy": 0.3, "u_cs": 0.5, "u_title_x": 0.0, "u_title_y": 0.0}
    moved = toy.render(8.0, u_title=1.0, **away).astype(int) - toy.render(8.0, u_title=0.0, **away).astype(int)
    assert ((moved[..., 2] > 100) == blue).mean() > 0.995      # the camera moved, it did not


def test_lettering_is_lifted_off_a_picture():
    from lift_lettering import lettering_mask, paint_out
    rng = np.random.default_rng(1)
    picture = np.clip(rng.normal((60, 110, 50), 6, (120, 200, 3)), 0, 255).astype(np.uint8)   # grainy green paint
    picture[40:80, 60:70] = (96, 35, 48)                       # a letter's stroke in magenta ink
    picture[20:24, 150:154] = (96, 35, 48)                     # and a speck of the same ink
    mask = lettering_mask(picture, (0, 0, 200, 120), [((96, 35, 48), None)], reach=45, speck=40)
    assert mask[45:75, 62:68].min() > 0.9 and mask[20:24, 150:154].max() == 0 and mask[:, 100:140].max() == 0
    clean = paint_out(picture, mask).astype(int)
    stroke = clean[40:80, 60:70]
    assert np.abs(stroke.mean((0, 1)) - (60, 110, 50)).max() < 8          # the paint around it carried in
    assert stroke.std() > 2.5                                             # with its grain
    assert np.array_equal(clean[:, 120:], picture[:, 120:])               # and nothing else touched
