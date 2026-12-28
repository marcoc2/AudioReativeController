"""glyph_ticker: a poster's frame of letters that the song writes."""
import cv2
import numpy as np
import pytest

from core.rhythm.grid import RhythmGrid
from core.rhythm.midi_reader import MidiNote
from core.video.glyph_ticker import GlyphTicker, _ROWS, chord_name, glyph, letters, qr

W, H, FPS = 540, 960, 30
GRID = RhythmGrid(bpm=120.0)                      # a beat is 0.5 s, a bar 2 s
BELOW = np.full((H, W, 3), (40, 120, 200), np.uint8)


def _hit(t, pitch):
    return MidiNote(time=t, pitch=pitch, velocity=100, channel=0, duration=0.1, track="drums", track_index=0)


NOTES = [_hit(2.0 * b + s * 0.125, p) for b in range(8) for p, steps in ((36, (0, 6)), (38, (8,))) for s in steps]
KICK, SNARE = {"track": "drums", "notes": [36]}, {"track": "drums", "notes": [38]}


@pytest.fixture
def score(tmp_path):
    (tmp_path / "chord.lab").write_text("0.0\t2.0\tC#:min\n2.0\t4.0\tD:maj7\n4.0\t16.0\tA:maj\n", encoding="utf-8")
    (tmp_path / "key.lab").write_text("0.0\t16.0\tC#:min\n", encoding="utf-8")
    return {"score": str(tmp_path), "snap": "off"}


def _ticker(score=None, cuts=None, grid=GRID, size=(W, H), **spec):
    base = {"title": "Uni", "text": "UNI - ", "steps": [KICK, SNARE], "flip": SNARE, "mark": KICK}
    if score:
        base["chords"] = score
    return GlyphTicker({**base, **spec}, NOTES, *size, FPS, grid=grid, cuts=cuts)


def test_the_letters_are_five_modules_square_and_all_different():
    masks = {c: glyph(c, 4) for c in [*_ROWS, "O", "X"]}
    assert all(m.shape == (20, 20) and 0.0 <= m.min() and m.max() == 1.0 for m in masks.values())
    keys = [m.tobytes() for m in masks.values()]
    assert len(set(keys)) == len(keys)
    assert glyph(" ", 4).max() == 0.0
    assert letters("Às vezes é tarde_7") == "AS VEZES E TARDE 7"


def test_a_chord_is_written_the_brazilian_way():
    assert [chord_name(c) for c in ("G#:min", "D:maj7", "A:maj", "E:7", "B:hdim7", "N")] == ["G#m", "D7M", "A", "E7", "Bh7", ""]
    assert chord_name("A#:maj", flats=True) == "Bb"


def test_the_code_can_be_read_in_the_frame(score):
    out = _ticker(score, link="https://example.org/uni").frame_at_over(BELOW, 0.8)
    assert cv2.QRCodeDetector().detectAndDecode(out)[0] == "https://example.org/uni"
    assert qr("") is None
    plain = _ticker(score, link="none").frame_at_over(BELOW, 0.8)
    assert cv2.QRCodeDetector().detectAndDecode(plain)[0] == ""


def test_the_picture_stays_untouched_inside_the_frame(score):
    out = _ticker(score).frame_at_over(BELOW, 0.8)
    assert out.shape == BELOW.shape and out.dtype == np.uint8
    assert (out[H // 4: H // 2, W // 4: 3 * W // 4] == BELOW[0, 0]).all()
    assert (BELOW == (40, 120, 200)).all()                              # and the frame it was given too
    assert out[:, :10].mean() < 200 and not (out[H // 3, :40] == BELOW[0, 0]).all()


def test_a_glyph_a_beat_and_a_name_a_chord(score):
    t = _ticker(score, steps=[], flip=None, mark=None, link="none", text="UNIHKLEF")
    text = lambda s: t.frame_at(s)[60:700, :47]                         # noqa: E731  the left column
    names = lambda s: t.frame_at(s)[60:700, -47:]                       # noqa: E731  the right one
    assert np.array_equal(text(0.6), text(0.9)) and not np.array_equal(text(0.9), text(1.1))
    assert np.array_equal(names(0.6), names(1.9)) and not np.array_equal(names(1.9), names(2.3))
    # the letter of the beat is the lowest one, in the chord's colour
    k = t.p
    now = lambda s: t.frame_at(s)[:, t.pad: t.pad + 5 * k]              # noqa: E731
    floor = H - (5 * k + 2 * t.pad) * 2 - t.pad
    for beat, letter in enumerate("UNIH"):
        got = now(0.5 * beat + 0.4)[floor - 7 * k: floor - 2 * k].max(2) > 90
        assert np.array_equal(got, glyph(letter, k) > 0.5), letter


def test_the_groove_is_written_in_binary_and_lights_as_it_sounds(score):
    t = _ticker(score, chords=None, link="none")
    row = H - (2 * (5 * t.small + t.pad) + t.pad)                       # the kick's row
    cell = (W - 2 * t.pad) / 16
    at = lambda s, k: t.frame_at(s)[row: row + 5 * t.small, int(t.pad + cell * k): int(t.pad + cell * (k + 1))].astype(int)  # noqa: E731
    solid = lambda a: a[a.shape[0] // 2, a.shape[1] // 2].min() > 120   # noqa: E731  a stroke through the middle, or a hole
    assert [solid(at(1.95, k)) for k in range(16)] == [k in (0, 6) for k in range(16)]
    lit = lambda a: (a.max(2) - a.min(2)).mean()                        # noqa: E731
    assert lit(at(0.74, 6)) < 5 and lit(at(0.77, 6)) > 60 and lit(at(1.9, 6)) < 5


def test_a_snare_prints_its_beat_in_negative(score):
    same = dict(chords=score, steps=[], mark=None, link="none", text="U")
    with_, without = _ticker(**same).frame_at(1.4), _ticker(**same, flip=None).frame_at(1.4)
    changed = np.argwhere((with_ != without).any(2))
    assert len(changed) and changed[:, 1].max() < 60                    # only in the text's column
    assert with_[:, :47].mean() > without[:, :47].mean()


def test_the_sides_change_places_when_the_clip_cuts(score):
    t = _ticker(score, cuts=lambda until: [3.0])
    still = _ticker(score, cuts=lambda until: [3.0], swap=False)
    a, b = t.frame_at(2.9), t.frame_at(3.4)
    assert np.array_equal(a, still.frame_at(2.9)) and not np.array_equal(b, still.frame_at(3.4))
    side = 5 * t.p + 2 * t.pad                                          # a column's width
    assert np.array_equal(b[200:600, -side:], still.frame_at(3.4)[200:600, :side])
    assert np.array_equal(b[200:600, :side], still.frame_at(3.4)[200:600, -side:])


def test_what_is_left_out_leaves_no_trace_and_the_tempo_is_needed():
    bare = GlyphTicker({"title": "Uni", "text": ""}, [], W, H, FPS, grid=GRID)
    only = GlyphTicker({}, [], W, H, FPS, grid=GRID).frame_at_over(BELOW, 1.0)
    assert (only[H // 2] == BELOW[0, 0]).all() and bare.chords == []
    with pytest.raises(ValueError, match="tempo"):
        GlyphTicker({}, [], W, H, FPS)
    with pytest.raises(ValueError, match="four rows"):
        _ticker(steps=[KICK] * 5)


def test_its_alpha_gives_the_same_picture(score):
    t = _ticker(score, band=0.6)
    rgb, alpha = t.frame_rgba(1.3)
    laid = rgb + BELOW * (1.0 - alpha[..., None])
    assert alpha.shape == (H, W) and np.abs(laid - t.frame_at_over(BELOW, 1.3)).max() <= 4


def test_other_meters_and_a_wide_frame(score):
    three = RhythmGrid(bpm=120.0, time_signature=(3, 4))
    wide = _ticker(score, grid=three, size=(960, 540))
    assert wide.frame_at(4.0).shape == (540, 960, 3)
    assert wide._count(2) == 6 and wide._beat(1.5) == 3                 # the second bar begins on beat 3


def test_a_scene_can_use_it(score):
    from core.video.layers import build_compositor

    class Base:
        def frame_at(self, t):
            return BELOW
    comp = build_compositor(Base(), {"layers": [{"source": "clips"}, {"source": "glyph_ticker", "title": "Uni", "chords": score}]},
                            NOTES, W, H, fps=FPS, grid=GRID)
    comp.use_gpu = False
    assert not np.array_equal(comp.frame_at(1.0), BELOW)
