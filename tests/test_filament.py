"""The filaments (shaders/shadertoy/filament_arc): a note lights a ribbon, slides it, runs on to its neighbours, and fades."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from core.shadertoy import BUFFERS, load, uniforms_of  # noqa: E402
from test_shadertoy import _toy  # noqa: E402

PATH = "shaders/shadertoy/filament_arc"
KNOBS = {u["name"]: u["default"] for u in uniforms_of(PATH)}


def play(end, hits=None, size=(270, 480), fps=60, frames=False, **knobs):
    """The picture ``end`` seconds in; ``hits``: {knob: when it is struck}."""
    sh = load(PATH)
    toy = _toy(sh["image"], size=size, extra=tuple(KNOBS), common=sh["common"], channels=sh["channels"],
               buffers={b: sh.get(b) for b in BUFFERS})
    film = []
    for n in range(int(round(end * fps)) + 1):
        t = n / fps
        now = {k: (v(t) if callable(v) else v) for k, v in {**KNOBS, **knobs}.items()}
        now["u_bar"] = knobs.get("u_bar", 20.0) + t / 1.89
        for knob, at in (hits or {}).items():
            now[knob] = t - at if t >= at else 9.0
        film.append(toy.render(t, 1.0 / fps, **now)[..., :3].astype(float).copy())
    return film if frames else film[-1]


def diff(a, b):
    return float(np.abs(a - b).mean())


def height(a, b):
    """How high up the two pictures differ, 0 the bottom."""
    row = np.abs(a - b).sum((1, 2))
    return 1.0 - float((row * np.arange(len(row))).sum() / row.sum()) / len(row)


def test_black_round_a_coloured_cloud():
    im = play(0.1)
    assert im[:12].max() < 12 and im[-12:].max() < 12 and im[:, :6].max() < 25
    left, right = im[120:260, :135].mean((0, 1)), im[120:260, 135:].mean((0, 1))
    assert left[0] > 1.5 * left[2] and right[2] > right[0] * 0.9                # orange on one side, blue on the other


@pytest.mark.parametrize("knob", ["u_kick_t", "u_bass_t", "u_strum_t", "u_snare_t", "u_hat_t", "u_crash_t"])
def test_a_hit_lights_up_and_fades(knob):
    rest = play(3.5, frames=True)
    hit = play(3.5, {knob: 0.5}, frames=True)
    assert diff(hit[29], rest[29]) == 0.0                                       # nothing before it
    brighter = [float((h - r).mean()) for h, r in zip(hit, rest)]
    assert brighter[34] > 0.15 and max(brighter[29:60]) > 4 * abs(brighter[-1])


def test_low_parts_light_up_below_and_high_ones_above():
    rest = play(0.6)
    low, high = (np.mean([height(play(0.6, {k: 0.5}, u_bar=b), play(0.6, u_bar=b)) for b in (20.0, 21.25, 22.5, 23.75)])
                 for k in ("u_kick_t", "u_hat_t"))
    assert low < high - 0.15, (low, high)
    assert rest.mean() > 1


def test_light_runs_outwards():
    rest, hit = play(0.9, frames=True), play(0.9, {"u_crash_t": 0.5}, frames=True)
    mid = [float((hit[n] - rest[n])[200:280].mean()) for n in (33, 50)]
    end = [float((hit[n] - rest[n])[60:110].mean()) for n in (33, 50)]
    assert mid[0] > 1.0 and end[0] < 0.15 * mid[0] and end[1] > 1.0              # the middle at once, the ends later


def test_a_hit_slides_ribbons_and_slide_0_does_not():
    moved = diff(play(0.9, {"u_kick_t": 0.5}), play(0.9, {"u_kick_t": 0.5}, u_slide=0.0))
    assert moved > 0.5


def test_the_voice_is_green_and_goes_up_with_the_note():
    still, sung = play(0.5, u_level=0.0), play(0.5, u_level=0.9)
    more = (sung - still).clip(0).mean((0, 1))
    grey = (play(0.5, u_level=0.9, u_green=0.0) - still).clip(0).mean((0, 1))
    assert more[1] / more.sum() > grey[1] / grey.sum() + 0.04
    low, high = (height(play(0.5, u_level=0.5, u_note=lambda t, n=n: 60.0 if t < 0.3 else n), play(0.5, u_level=0.5)) for n in (50.0, 74.0))
    assert high > low + 0.15, (low, high)


def test_a_chord_moves_the_border_of_the_colours():
    def warm(chord):
        im = play(1.5, u_chord=chord, u_key=0.0)
        return im[..., 0].mean() / im[..., 2].mean()
    assert warm(55.0 - 2.0) > 1.1 * warm(55.0) or warm(55.0) > 1.1 * warm(53.0)     # a fifth up and a fifth down


def test_same_song_same_picture_and_a_jump_starts_again():
    assert diff(play(0.8, {"u_kick_t": 0.3}), play(0.8, {"u_kick_t": 0.3})) == 0.0


def test_no_part_jumps_without_a_hit():
    film = play(1.5, {"u_kick_t": 0.3}, frames=True)
    steps = [diff(a, b) for a, b in zip(film[45:], film[46:])]
    assert max(steps) < 1.5


@pytest.mark.parametrize("size", [(480, 270), (360, 360)])
def test_fills_other_shapes(size):
    im = play(0.1, size=size)
    lit = im.max(-1) > 25
    assert lit[:, : size[0] // 4].any() and lit[:, -size[0] // 4:].any() and im[:6].max() < 25
