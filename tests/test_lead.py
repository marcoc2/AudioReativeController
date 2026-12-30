"""A solo's own track read as one line (core/lead.py), and what follows it."""
import numpy as np
import pytest

from core.lead import SR, analyse, notes, tracks


def tone(hz, seconds, force=1.0, partials=12):
    """A plucked string: ``hz`` a number or a curve of ``seconds``."""
    n = int(seconds * SR)
    phase = 2 * np.pi * np.cumsum(np.broadcast_to(hz, (n,))) / SR
    t = np.arange(n) / SR
    return force * sum(np.sin(k * phase) / k for k in range(1, partials)) * np.minimum(t / 0.004, 1) * np.exp(-t / 1.2) * np.minimum((seconds - t) / 0.01, 1)


def hz(note):
    return 440.0 * 2 ** ((np.asarray(note, dtype=float) - 69) / 12)


@pytest.fixture(scope="module")
def line():
    t = np.arange(SR) / SR
    bent = 62 + 2.0 * np.clip((t - 0.25) / 0.4, 0, 1)
    trembling = 67 + 0.35 * np.sin(2 * np.pi * 5.5 * t)
    return analyse(np.concatenate([np.zeros(SR // 2), tone(hz(57), 0.5), tone(hz(64), 0.5), tone(hz(bent), 1.0), np.zeros(SR), tone(hz(trembling), 1.0, 0.5), np.zeros(SR // 2)]).astype(np.float32))


def test_it_follows_the_notes_and_holds_the_last_one_through_a_rest(line):
    assert [line.at("note", t) for t in (0.8, 1.3, 1.65)] == pytest.approx([57, 64, 62], abs=0.25)
    assert line.at("note", 3.0) == pytest.approx(64, abs=0.4) and line.at("level", 3.2) < 0.05


def test_a_bend_is_told_from_a_new_note(line):
    assert line.at("bend", 2.4) == pytest.approx(2.0, abs=0.35)
    assert abs(line.at("bend", 1.3)) < 0.15                      # seven semitones up, but struck


def test_vibrato_shakes_and_a_plain_note_does_not(line):
    assert line.at("shake", 4.1) > 0.5 and line.at("shake", 0.85) < 0.2


def test_it_flows_while_it_is_played_and_nearly_stops_in_a_rest(line):
    assert np.all(np.diff(line.flow) > 0)
    assert line.at("flow", 2.0) - line.at("flow", 1.0) > 5 * (line.at("flow", 3.4) - line.at("flow", 2.9)) * 2


def test_its_notes_and_the_phrases_they_make(line):
    found = notes(line)
    assert [round(a, 1) for a, *_ in found][:3] == pytest.approx([0.5, 1.0, 1.5], abs=0.06)
    assert [p for _, _, p, _ in found][:3] == [57, 64, 62]
    assert [round(a, 1) for a, *_ in tracks(line)["solo phrases"]] == pytest.approx([0.5, 3.5], abs=0.06)


def test_the_wah_is_where_the_resonance_is():
    from scipy.signal import iirpeak, lfilter
    y = np.concatenate([lfilter(*iirpeak(f, 2.5, fs=SR), tone(hz(50), 1.0, partials=40)) for f in (500, 2200, 500, 2200, 900, 1300)])
    line = analyse(y.astype(np.float32))
    low, high = ([line.at("wah", t) for t in when] for when in ((0.6, 2.6), (1.6, 3.6)))
    assert max(low) + 0.4 < min(high) and max(low) < line.at("wah", 4.6) < min(high)
    assert max(line.at("quack", t) for t in np.arange(0.95, 1.15, 0.01)) > 0.3


def test_the_knob_and_the_camera_follow_it(tmp_path, line):
    import soundfile as sf
    from core.flight import Flight
    from core.video.layers import _music_knob
    path = tmp_path / "solo.wav"
    sf.write(path, np.concatenate([tone(hz(60), 2.0), np.zeros(2 * SR), tone(hz(60), 4.0)]).astype(np.float32) * 0.3, SR)
    knob = lambda **kw: _music_knob("u", {"lead": str(path), **kw}, [])                              # noqa: E731
    assert knob(part="note")(1.0) == pytest.approx(60, abs=0.25)
    assert knob(part="has", note=0)(1.0) > 0.3 and knob(part="has", note=5)(1.0) == 0
    assert knob(part="level", gain=2, bias=1)(3.5) == pytest.approx(1.0, abs=0.05)
    with pytest.raises(ValueError, match="lead part"):
        knob(part="mood")
    keys = [{"at": 0, "eye": [0, 0, 5], "to": [0, 0, 0]}, {"at": 4, "eye": [8, 0, 5], "to": [8, 0, 0]}]
    led, even = Flight({"keys": keys, "follow": {"lead": str(path)}}), Flight({"keys": keys})
    went = lambda f, a, b: f(b).eye[0] - f(a).eye[0]                                                # noqa: E731
    assert went(led, 2.6, 3.6) < 0.6 * went(even, 2.6, 3.6) and went(led, 0.6, 1.6) > went(even, 0.6, 1.6)
    assert led(0.0).eye[0] == pytest.approx(0, abs=0.2) and led(8.0).eye[0] == pytest.approx(8, abs=0.2)
