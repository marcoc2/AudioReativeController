"""ARC drives a Blender scene: the performers, the motion and the layer (Blender itself faked)."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.blender import drummer, face, guitarist, motion
from core.rhythm.midi_reader import MidiNote
from core.score import Span

FPS = 30.0


def _note(t, pitch, vel=100, track="drums"):
    return MidiNote(time=t, pitch=pitch, velocity=vel, channel=9, duration=0.1, track=track, track_index=1)


def _grid(bpm=120.0, seconds=12.0):
    from core.rhythm import RhythmGrid
    beat = 60.0 / bpm
    beats = np.arange(0.0, seconds, beat)
    return RhythmGrid(bpm=bpm, time_signature=(4, 4), beats=beats, downbeats=beats[::4])


# ----------------------------------------------------------------------------- the drummer

def test_hands_play_as_a_right_handed_drummer():
    s = drummer.strokes_of([_note(0.0, 42), _note(0.0, 38), _note(1.0, 38), _note(2.0, 49), _note(2.0, 36),
                            _note(3.0, 38), _note(3.0, 51)])
    hands = drummer.assign_hands(s)
    assert [(x.time, x.piece) for x in hands["R"]] == [(0.0, "hihat"), (2.0, "crash"), (3.0, "ride")]
    assert [(x.time, x.piece) for x in hands["L"]] == [(0.0, "snare"), (1.0, "snare"), (3.0, "snare")]
    assert all(x.piece != "kick" for h in hands.values() for x in h)          # the kick is a foot's


def test_a_left_handed_drummer_mirrors_hands_and_feet():
    notes = [_note(0.0, 42), _note(0.0, 38), _note(1.0, 36), _note(1.5, 44)]
    hands = drummer.assign_hands(drummer.strokes_of(notes), lead="L")
    assert [x.piece for x in hands["L"]] == ["hihat"] and [x.piece for x in hands["R"]] == ["snare"]
    chans = drummer.channels({"rig": "R", "handed": "left"}, notes, np.arange(0, 60) / FPS)
    sticks = {c["bone"]: c["tip"] for c in chans if c["kind"] == "reach"}
    assert sticks == {"hand_ik.L": "Drumstick.L", "hand_ik.R": "Drumstick.R"}
    lead = next(c for c in chans if c.get("bone") == "hand_ik.L")
    assert "ARC_hit_hihat" in lead["targets"] and "ARC_hit_snare" not in lead["targets"]
    feet = {c["bone"] for c in chans if c["kind"] == "rotate" and c.get("bone", "").startswith("foot")}
    assert feet == {"foot_fk.L", "foot_fk.R"}                       # kick: left foot, hi-hat pedal: right
    kick_foot = next(c for c in chans if c.get("bone") == "foot_fk.L")
    assert max(kick_foot["degrees"]) > 10 and kick_foot["degrees"][30] == pytest.approx(14)
    with pytest.raises(ValueError):
        drummer.channels({"rig": "R", "handed": "both"}, notes, np.arange(0, 6) / FPS)


def test_a_fast_roll_alternates_hands():
    roll = drummer.strokes_of([_note(i * 0.06, 38) for i in range(8)])
    hands = drummer.assign_hands(roll)
    assert len(hands["R"]) == len(hands["L"]) == 4
    for h in hands.values():
        gaps = np.diff([x.time for x in h])
        assert (gaps >= drummer.FAST).all()


def test_the_floor_tom_and_the_ride_stay_with_the_lead_hand():
    fill = drummer.strokes_of([_note(i * 0.12, 48 if i % 2 else 41) for i in range(8)])   # tom1, floor tom
    for lead, other in (("R", "L"), ("L", "R")):
        hands = drummer.assign_hands(fill, lead)
        assert not any(s.piece == "floor_tom" for s in hands[other])
        assert any(s.piece == "tom1" for s in hands[other])           # the near tom it still shares
    hands = drummer.assign_hands(fill, "L", {"R": ["snare"]})           # a hand that reaches the snare alone
    assert not hands["R"] and len(hands["L"]) == 8


def test_a_pitch_with_no_piece_is_not_played():
    assert drummer.strokes_of([_note(0.0, 81)]) == []
    assert [s.piece for s in drummer.strokes_of([_note(0.0, 60)], pieces={60: "snare"})] == ["snare"]


def test_a_stroke_lands_on_its_note_frame():
    strokes = [drummer.Stroke(1.0, "snare", 100), drummer.Stroke(1.5, "tom1", 60), drummer.Stroke(3.0, "snare", 127)]
    pieces = ["snare", "tom1"]
    times = np.arange(0, 120) / FPS
    frm, to, travel, lift = drummer.stroke_curves(strokes, times, pieces, "snare", rest=0.35, fps=FPS)
    for s in strokes:
        k = int(round(s.time * FPS))
        assert lift[k] == 0.0 and frm[k] == to[k] == pieces.index(s.piece) and travel[k] == 1.0
    k_mid = int(round(1.25 * FPS))
    assert lift[k_mid] > 0.1 and to[k_mid] == 1                     # up, on its way to the tom
    k_before = int(round(1.5 * FPS)) - 1
    assert travel[k_before] > 0.9                                  # there just before the note
    assert lift[int(round(2.2 * FPS))] == pytest.approx(0.35, abs=0.01)   # waiting up between phrases
    # the louder note is struck from higher
    peak_soft = lift[int(round(1.0 * FPS)) + 1:int(round(1.5 * FPS))].max()
    peak_loud = lift[int(round(2.7 * FPS)):int(round(3.0 * FPS))].max()
    assert peak_loud > peak_soft


def test_pedal_presses_on_the_hit_and_rises_before():
    times = np.arange(0, 60) / FPS
    p = drummer.pedal_curve(times, [1.0], fps=FPS)
    k = int(round(1.0 * FPS))
    assert p[k] == pytest.approx(1.0)
    assert p[k + 6] < 0.2                                          # back up within a fifth of a second
    assert p[k - 2] < 0                                            # the toe lifted just before
    assert p[0] == 0


def test_a_cymbal_swings_after_its_hit_and_settles():
    times = np.arange(0, 120) / FPS
    sw = drummer.swing_curve(times, [drummer.Stroke(1.0, "crash", 127)], decay=0.5, hz=2.0)
    assert (sw[:30] == 0).all()
    assert np.abs(sw[31:45]).max() > 0.3
    assert np.abs(sw[100:]).max() < 0.1


def test_drummer_channels_for_the_bridge():
    grid = _grid()
    notes = [_note(0.5, 38), _note(0.5, 42), _note(1.0, 36), _note(1.25, 49)]
    times = np.arange(0, 60) / FPS
    chans = drummer.channels({"rig": "Capybara_rig"}, notes, times, grid, FPS)
    reach = [c for c in chans if c["kind"] == "reach"]
    assert {c["bone"] for c in reach} == {"hand_ik.R", "hand_ik.L"}
    right = next(c for c in reach if c["bone"] == "hand_ik.R")
    assert right["tip"] == "Drumstick.R" and "ARC_hit_crash" in right["targets"]
    assert all(len(c[k]) == 60 for c in reach for k in ("from", "to", "travel", "lift"))
    assert right["aim"]["shoulder"] == "ORG-upper_arm.R" and right["aim"]["fps"] == FPS
    names = {c.get("bone") or c["object"] for c in chans if c["kind"] == "rotate"}
    assert {"foot_fk.R", "ARC_kick_beater", "ARC_cymbal_crash", "head"} <= names
    assert "foot_fk.L" not in names                                # no hi-hat pedal notes
    body = next(c for c in chans if c["kind"] == "body")           # the chest leans toward the pieces,
    assert body["bone"] == "chest" and set(body["hands"]) == {"hand_ik.R", "hand_ik.L"}
    assert body["dip"]["bone"] == "torso" and len(body["dip"]["degrees"]) == 60   # counting the dip
    with pytest.raises(ValueError):
        drummer.channels({}, notes, times)


def test_a_drummer_without_aim_holds_the_sticks_as_at_rest_and_keeps_still():
    grid = _grid()
    times = np.arange(0, 60) / FPS
    chans = drummer.channels({"rig": "R", "aim": False}, [_note(0.5, 38)], times, grid, FPS)
    assert not any(c.get("aim") for c in chans) and not any(c["kind"] == "body" for c in chans)
    assert any(c["kind"] == "rotate" and c.get("bone") == "torso" for c in chans)   # the dip on its own
    chans = drummer.channels({"rig": "R", "body": False, "aim": {"prefer": 20}}, [_note(0.5, 38)], times, grid, FPS)
    assert all(c["aim"]["prefer"] == 20 for c in chans if c["kind"] == "reach")
    assert not any(c["kind"] == "body" for c in chans)
    hands = {"L": {"bone": "hand_ik.L", "stick": "Drumstick.L", "home": "hihat"},      # one hand's own aim:
             "R": {"bone": "hand_ik.R", "stick": "Drumstick.R", "home": "snare", "aim": {"side": 0.1, "turn": 0}}}
    chans = drummer.channels({"rig": "R", "handed": "left", "hands": hands}, [_note(0.5, 38)], times, grid, FPS)
    aims = {c["aim"]["hand"]: c["aim"] for c in chans if c["kind"] == "reach"}
    assert aims["R"]["side"] == 0.1 and aims["R"]["turn"] == 0   # its stick comes in from its own side
    assert "side" not in aims["L"] and aims["L"]["turn"] == 60


# ----------------------------------------------------------------------------- the guitarist

def test_strums_go_down_on_the_beat_and_up_between():
    grid = _grid()                                                  # beats every 0.5 s
    assert guitarist.directions([0.0, 0.25, 0.5, 0.74, 1.24], grid.beats) == [1, -1, 1, -1, -1]
    assert guitarist.strum_times([_note(1.0, 40), _note(1.01, 44), _note(1.02, 47), _note(1.5, 40)]) == [1.0, 1.5]


def test_strum_crosses_the_strings_on_the_hit_and_comes_back_unheard():
    times = np.arange(0, 60) / FPS
    travel, lift = guitarist.strum_curves(times, [0.5, 1.0], [1, 1], sweep=0.1)
    k1, k2 = int(round(0.5 * FPS)), int(round(1.0 * FPS))
    assert travel[k1] == pytest.approx(0.5, abs=0.05)              # mid-strings on the hit
    assert travel[k1 + 2] == pytest.approx(1.0, abs=0.02) and travel[k2 - 2] == pytest.approx(0.0, abs=0.02)
    assert lift[int(round(0.75 * FPS))] > 0.9                      # down twice: back up off the strings
    assert lift[k1] == 0 and lift[k2] == 0
    t2, l2 = guitarist.strum_curves(times, [0.5, 0.75], [1, -1], sweep=0.1)
    assert (l2 == 0).all()                                          # down then up: never off the strings


def test_the_strumming_hand_keeps_moving_with_the_shuffled_eighths():
    grid = _grid()                                                  # beats every 0.5 s
    strums = [1.0, 1.0 + 0.33, 1.5, 2.0 + 0.33, 2.5, 2.83]          # the eighth after 1.5 unplayed
    fine = np.arange(0, 600) / 100.0
    travel, lift = guitarist.strum_path(fine, strums, grid.beats, swing=0.66)
    at = {round(t, 2): k for k, t in enumerate(fine)}
    for t in strums:                                                # the strings' middle as each sounds
        k = at[round(t, 2)]
        assert travel[k] == pytest.approx(0.5, abs=0.02) and lift[k] == pytest.approx(0)
    assert travel[at[1.01]] > travel[at[1.0]] and travel[at[1.34]] < travel[at[1.33]]   # down, then up
    assert travel[at[1.2]] > 1.0 and travel[at[1.4]] < 0.0          # on past the strings, turning
    k = at[1.83]                                                    # the unplayed eighth: by, off them
    assert travel[k] == pytest.approx(0.5, abs=0.02) and lift[k] == pytest.approx(1)
    assert lift[at[5.5]] == 1 and travel[at[5.5]] > 1.0             # long after: at rest, off them
    assert np.abs(np.diff(travel)).max() < 0.2                      # no jumps (a step is 10 ms)


def test_the_guitarist_shifts_her_weight_from_foot_to_foot_in_time():
    grid = _grid()                                                  # beats every 0.5 s, bars of 2 s
    times = np.arange(0, 240) / FPS
    sw = guitarist.sway_curves(times, grid.beats, grid.downbeats, {"swing": 0.67})
    shift = guitarist.SWAY["shift"]
    assert sw["side"][60] > 0.8 * shift and sw["side"][120] > 0.8 * shift    # on the left foot on the 1
    assert sw["side"][90] < -0.8 * shift                                      # on the right on the 3
    assert sw["roll"][60] > 0 and sw["roll"][90] < 0                         # the hip up over that foot
    assert sw["lift_R"][62] > 0.8 and sw["lift_L"][62] == 0                  # the free foot up as it lands
    assert sw["lift_R"][72] == pytest.approx(0, abs=1e-6)                     # and down again before the 2
    assert sw["heel_R"][72] == pytest.approx(1) and sw["heel_L"][72] == 0     # its heel still up, unweighted
    assert sw["rise"][75] < sw["rise"][85]                                    # down on a beat, up on its swung eighth
    late = guitarist.sway_curves(times[100:], grid.beats, grid.downbeats, {"swing": 0.67})
    assert np.allclose(late["side"], sw["side"][100:]) and np.allclose(late["head_nod"], sw["head_nod"][100:])
    eighths = [_note(b + 0.33, 40) for b in grid.beats[:8]] + [_note(b, 40) for b in grid.beats[:8]]
    assert guitarist.swing_of(eighths, grid.beats) == pytest.approx(0.66)
    assert guitarist.swing_of(eighths[8:], grid.beats) == 0.5                # nothing between the beats


def test_the_guitarist_sway_moves_the_hips_feet_chest_and_head():
    grid = _grid()
    times = np.arange(0, 120) / FPS
    chans = guitarist.channels({"rig": "G"}, [], None, times, grid)
    moves = {c["bone"]: c for c in chans if c["kind"] == "move"}
    assert set(moves) == {"torso", "foot_ik.L", "foot_ik.R"}
    assert len(moves["torso"]["side"]) == len(moves["torso"]["rise"]) == 120
    turns = {(c["bone"], c["axis"]) for c in chans if c["kind"] == "rotate"}
    assert {("torso", "front"), ("torso", "up"), ("chest", "front"), ("head", "X"),
            ("foot_heel_ik.L", "side")} <= turns
    assert not [c for c in guitarist.channels({"rig": "G", "sway": False}, [], None, times, grid)
                if c.get("bone") == "torso"]
    strums = [_note(0.5, 40), _note(1.0, 40)]
    chans = guitarist.channels({"rig": "G", "strum": {"bone": "hand_ik.L"}}, strums, None, times, grid)
    hunch = next(c for c in chans if c.get("bone") == "shoulder.L")   # the strumming side's shoulder
    assert set(hunch["degrees"]) == {-22.0}
    # a move's lists are per-frame columns of the cache's digests ("front" is a setting elsewhere)
    mo = {"start": 0, "count": 120, "channels": [moves["torso"]]}
    before = motion.frame_digests(mo)
    moves["torso"]["side"][50] += 0.01
    after = motion.frame_digests(mo)
    assert [i for i in range(120) if before[i] != after[i]] == [50]


def test_frets_follow_the_chords():
    assert [guitarist.fret_of(r) for r in (4, 5, 9, 2, 7, 0)] == [0, 1, 0, 5, 3, 3]
    assert guitarist.along_neck(0) == 0 and guitarist.along_neck(12) == pytest.approx(1.0)
    chords = [Span(0.0, 1.0, "E:min"), Span(1.0, 2.0, "G:maj"), Span(2.0, 3.0, "N")]
    times = np.arange(0, 75) / FPS
    travel, lift = guitarist.fret_curves(times, chords, slide=0.2)
    g = guitarist.along_neck(3)
    assert travel[0] == 0 and travel[30] == pytest.approx(g) and travel[70] == pytest.approx(g)
    assert 0 < travel[27] < g and lift[27] > 0                     # sliding, off the strings, before G


def test_the_paws_turn_with_their_forearms():
    grid = _grid()
    times = np.arange(0, 60) / FPS
    hands = [c for c in drummer.channels({"rig": "R"}, [_note(0.5, 38), _note(0.7, 42)], times, grid, FPS)
             if c["kind"] == "reach"]
    for c in hands:
        side = c["bone"][-1]
        assert c["wrist"] == {"forearm": f"ORG-forearm.{side}", "pole": f"upper_arm_ik_target.{side}", "free": 10}
        assert c["aim"]["turn"] == 60                              # the stick may turn to spare the wrist
    hands = [c for c in drummer.channels({"rig": "R", "wrist": {"free": 25}}, [_note(0.5, 38)], times, grid, FPS)
             if c["kind"] == "reach"]
    assert {c["wrist"]["free"] for c in hands} == {25}
    assert not any("wrist" in c for c in drummer.channels({"rig": "R", "wrist": False}, [_note(0.5, 38)],
                                                           times, grid, FPS))
    spec = {"rig": "G", "strum": {"bone": "hand_ik.L"}, "fret": {"bone": "hand_ik.R"}, "sway": False}
    chords = [Span(0.0, 2.0, "E:min")]
    hands = {c["bone"]: c for c in guitarist.channels(spec, [_note(0.5, 40)], chords, times, grid)
             if c["kind"] == "reach"}
    assert hands["hand_ik.L"]["wrist"] == {"forearm": "ORG-forearm.L", "pole": "upper_arm_ik_target.L"}
    assert hands["hand_ik.R"]["wrist"]["forearm"] == "ORG-forearm.R"
    assert not any("wrist" in c for c in guitarist.channels({**spec, "wrist": False}, [_note(0.5, 40)], chords,
                                                             times, grid))


# ----------------------------------------------------------------------------- the faces

def test_the_eyes_blink_now_and_then_at_random():
    starts = face.blink_starts(7, 120.0)
    assert starts == face.blink_starts(7, 120.0) and starts != face.blink_starts(8, 120.0)
    gaps = np.diff(starts)
    single = gaps[gaps > 1.0]
    assert single.min() >= 2.0 and single.max() <= 6.0 + face.CLOSE + face.SHUT + face.OPEN + face.AGAIN
    assert 15 <= len(starts) <= 70                                 # one every 2 to 6 s, a few twice over
    times = np.arange(0, 3600) / FPS
    shut = face.blink_curve(times, starts)
    assert shut.min() == 0.0 and shut.max() == 1.0
    assert (shut > 0.5).mean() < 0.1                               # open most of the time
    k = int(np.ceil((starts[0] + face.CLOSE + 0.01) * FPS))
    assert shut[k] == 1.0 or shut[k + 1] == 1.0 or shut[k - 1] > 0.5   # shut for a frame or so


def test_blinks_look_the_same_whatever_stretch_is_rendered():
    whole = face.blink_channel("Capybara_rig", {}, np.arange(0, 900) / FPS)[0]
    part = face.blink_channel("Capybara_rig", {}, np.arange(300, 600) / FPS)[0]
    assert part["values"] == whole["values"][300:600]
    assert part["kind"] == "shape" and part["key"] == "ARC_blink" and part["optional"]
    other = face.blink_channel("Capybara_guitar_rig", {}, np.arange(0, 900) / FPS)[0]
    assert other["values"] != whole["values"]                      # two capybaras don't blink together
    assert face.blink_channel("R", False, np.arange(10) / FPS) == []
    with pytest.raises(ValueError):
        face.blink_channel("R", {"every": [3, 1]}, np.arange(10) / FPS)
    grid = _grid()
    chans = motion.performer_channels({"kind": "drummer", "rig": "R", "notes": {"track": "drums"}},
                                      [_note(0.5, 38)], np.arange(0, 60) / FPS, FPS, grid)
    assert [c["object"] for c in chans if c["kind"] == "shape"] == ["R"]
    chans = motion.performer_channels({"kind": "guitarist", "rig": "G", "blink": False}, [],
                                      np.arange(0, 60) / FPS, FPS, grid)
    assert not any(c["kind"] == "shape" for c in chans)


def test_the_mouth_opens_with_the_voice_and_shuts_in_its_silences(monkeypatch):
    t = np.arange(0, 4 * face.RATE) / face.RATE
    hum = lambda f: sum(np.sin(2 * np.pi * h * t) for h in f)  # noqa: E731
    voice = 0.1 * (hum([700, 1000]) * ((t > 1) & (t < 1.5)) + hum([250, 300]) * ((t > 2) & (t < 2.5)))
    curve = face.mouth_opening(voice)
    at = lambda s: curve[int(s * face.HOP)]  # noqa: E731
    assert at(0.5) < 0.02 and at(1.9) < 0.02 and at(3.5) < 0.02        # silence: shut
    assert at(1.3) > 0.8 and 0.2 < at(2.3) < 0.5                       # an open vowel wide, a closed one less
    assert not face.mouth_opening(np.zeros(face.RATE)).any()
    shut, wide = face.mouth_shapes(np.array([0.0, face.DRAWN, 1.0]))
    assert shut.tolist() == [1, 0, 0] and wide.tolist() == [0, 0, 1]

    monkeypatch.setattr(face, "_opening_of", lambda path: curve)
    whole = face.sing_channels("R", {"audio": "v.wav"}, np.arange(0, 120) / FPS)
    part = face.sing_channels("R", {"audio": "v.wav"}, np.arange(30, 60) / FPS)
    assert [c["key"] for c in whole] == ["ARC_mouth_shut", "ARC_mouth_open"]
    assert [c["values"] for c in part] == [c["values"][30:60] for c in whole]
    late = face.sing_channels("R", {"audio": "v.wav", "late": 0.1}, np.arange(0, 120) / FPS)
    assert late[1]["values"][3:] == whole[1]["values"][:-3]
    assert face.sing_channels("R", None, np.arange(3) / FPS) == []
    with pytest.raises(ValueError):
        face.sing_channels("R", {"open": 1}, np.arange(3) / FPS)


# ----------------------------------------------------------------------------- the motion

def test_motion_covers_the_frames_asked_and_names_the_bars():
    grid = _grid()
    spec = {"performers": [{"kind": "drummer", "rig": "R", "notes": {"track": "drums"}}],
            "drive": [{"object": "Lamp", "path": "energy", "knob": 0.5, "gain": 100, "add": True},
                      {"object": "R", "bone": "head", "rotate": "z", "knob": 1.0, "gain": 3}]}
    notes = [_note(2.0, 38), _note(2.5, 36)]
    mo = motion.build(spec, notes, 45, 60, FPS, grid)
    assert mo["start"] == 45 and mo["count"] == 60
    assert all(len(c.get("values") or c.get("degrees") or c.get("lift") or c["dip"]["degrees"]) == 60
               for c in mo["channels"])
    lamp = next(c for c in mo["channels"] if c["object"] == "Lamp")
    assert lamp["kind"] == "value" and lamp["add"] and set(lamp["values"]) == {50.0}
    head = next(c for c in mo["channels"] if c.get("bone") == "head" and c["kind"] == "rotate" and c["axis"] == "Z")
    assert set(head["degrees"]) == {3.0}
    assert mo["markers"] == [[60, "2"]]                            # bar 2 starts at 2 s = frame 60


def test_digests_change_only_where_the_motion_does():
    grid = _grid()
    spec = {"performers": [{"kind": "drummer", "rig": "R", "notes": {"track": "drums"}}]}
    a = motion.frame_digests(motion.build(spec, [_note(1.0, 38), _note(3.0, 38)], 0, 120, FPS, grid))
    b = motion.frame_digests(motion.build(spec, [_note(1.0, 38), _note(3.2, 38)], 0, 120, FPS, grid))
    same = [i for i in range(120) if a[i] == b[i]]
    assert 0 in same and 40 in same                              # before the moved note's stroke
    assert a[96] != b[96]                                        # the note that moved


def test_a_frame_digest_counts_the_neighbours_blender_smooths_over():
    mo = {"start": 0, "count": 100, "channels": [
        {"kind": "rotate", "object": "A", "axis": "X", "degrees": [0.0] * 100},
        {"kind": "body", "object": "R", "bone": "chest", "hands": ["h"], "smooth": 0.2, "fps": 30.0,
         "dip": {"bone": "torso", "degrees": [0.0] * 100}}]}
    around = motion.frames_around(mo)
    assert around == 24                                          # 4 x 0.2 s at 30 fps
    a = motion.frame_digests(mo)
    mo["channels"][0]["degrees"][50] = 1.0
    b = motion.frame_digests(mo)
    changed = [i for i in range(100) if a[i] != b[i]]
    assert changed == list(range(50 - around, 50 + around + 1))
    mo["channels"][1]["pitch"] = [0, 30]                         # a setting changes every frame
    assert all(x != y for x, y in zip(b, motion.frame_digests(mo)))


# ----------------------------------------------------------------------------- the layer

@pytest.fixture
def fake_blender(tmp_path, monkeypatch):
    """Blender faked: a render job writes each frame as a flat colour (its frame number in red)."""
    from core.blender import run
    from core.video import blender_layer
    monkeypatch.setattr(blender_layer, "CACHE", tmp_path / "cache")
    calls = []

    def run_job(job, worker=True, on_line=None, **kw):
        calls.append(job)
        w, h = job["resolution"]
        for i, f in enumerate(job["frames"]):
            img = np.zeros((h, w, 4 if job["transparent"] else 3), np.uint8)
            img[..., 2] = f % 256                                 # BGR(A): red = frame
            if job["transparent"]:
                img[: h // 2, :, 3] = 255                         # the top half solid
            cv2.imwrite(job["out"].format(frame=f), img)
            on_line and on_line(f"frame {f} {i + 1}/{len(job['frames'])} 0.1s")
        if job.get("out_uv"):
            for f in job["frames"]:
                uv = np.zeros((h, w, 4), np.uint16)
                ys, xs = np.mgrid[0:h, 0:w]
                uv[..., 2] = (xs / (w - 1) * 65535).astype(np.uint16)          # red: u
                uv[..., 1] = ((1 - ys / (h - 1)) * 65535).astype(np.uint16)    # green: v
                uv[..., 0] = int(65535 / 16)                                   # blue: screen 0
                uv[:, : w // 2, 3] = 65535                                     # left half shows it
                cv2.imwrite(job["out_uv"].format(frame=f), uv)
                on_line and on_line(f"map {f} 1/1 0.1s")
        return []
    monkeypatch.setattr(run, "run_job", run_job)
    blend = tmp_path / "scene.blend"
    blend.write_bytes(b"BLENDER-v502 fake")
    return blend, calls


def test_renders_only_what_is_missing(fake_blender):
    from core.video.blender_layer import BlenderLayer
    blend, calls = fake_blender
    grid = _grid()
    spec = {"file": str(blend), "performers": [{"kind": "drummer", "rig": "R", "notes": {"track": "drums"}}]}
    notes = [_note(1.0, 38)]
    layer = BlenderLayer(spec, notes, 64, 36, FPS, grid=grid, span=(1.0, 1.5))
    assert len(calls) == 1 and calls[0]["frames"] == list(range(30, 46))
    mo = calls[0]["motion"]                                         # with a margin either side
    assert mo["start"] == 0 and mo["start"] + mo["count"] - 1 == 45 + 45 and calls[0]["resolution"] == [64, 36]
    assert layer.frame_at(40 / FPS)[0, 0, 0] == 40                 # the frame's own picture
    BlenderLayer(spec, notes, 64, 36, FPS, grid=grid, span=(1.0, 1.5))
    assert len(calls) == 1                                          # all there: no job
    BlenderLayer(spec, notes, 64, 36, FPS, grid=grid, span=(1.0, 2.0))
    assert calls[-1]["frames"] == list(range(46, 61))               # only the new stretch
    BlenderLayer(spec, [_note(1.0, 38), _note(1.9, 38)], 64, 36, FPS, grid=grid, span=(1.0, 2.0))
    redone = calls[-1]["frames"]
    reach = drummer.WIND * FPS + motion.frames_around(calls[-1]["motion"]) + 2
    assert 57 in redone and min(redone) >= 57 - reach               # round where the new note is played


def test_bars_window_and_a_transparent_scene_over_the_layers_below(fake_blender):
    from core.video.blender_layer import BlenderLayer
    blend, calls = fake_blender
    grid = _grid()                                                   # 2 s bars
    spec = {"file": str(blend), "bars": [[2, 2]], "transparent": True, "scale": 0.5}
    layer = BlenderLayer(spec, [], 64, 36, FPS, grid=grid, span=(0.0, 6.0))
    assert calls[0]["frames"] == list(range(60, 120)) and calls[0]["resolution"] == [32, 18]
    below = np.full((36, 64, 3), 200, np.uint8)
    out = layer.frame_at_over(below, 70 / FPS)
    assert out.shape == (36, 64, 3)
    assert out[2, 10, 0] == 70 and out[2, 10, 1] == 0               # the top half: the scene
    assert (out[30, 10] == 200).all()                               # the bottom half: see-through
    assert layer.frame_at_over(below, 10 / FPS) is None             # outside its bars: nothing


def _surfaces(h, w, normal, kind=1, gloss=0.0, metal=0.0, depth=3.0):
    """What the bridge's out_data holds, the same all over (cv2's channel order)."""
    n = np.asarray(normal, float) / np.abs(normal).sum()
    o = n[:2] if n[2] >= 0 else (1 - np.abs(n[1::-1])) * np.where(n[:2] >= 0, 1, -1)
    q = np.rint((o * 0.5 + 0.5) * 1023).astype(int)
    out = np.zeros((h, w, 3), np.uint16)
    out[..., 2] = q[0] * 64 + round(gloss * 63)
    out[..., 1] = q[1] * 64 + round(metal * 7) * 8 + kind
    out[..., 0] = round(depth / 32 * 65535)
    return out


def test_a_shader_lights_the_players_from_where_its_lamps_are(tmp_path):
    pytest.importorskip("moderngl")
    from core.video.blender_layer import Lamps
    w, h = 96, 96
    base = {"u_band": 3, "u_lens": 28, "u_eye_x": 0.65, "u_eye_y": -5, "u_eye_z": 1.5, "u_to_x": 0.65, "u_to_y": 0,
            "u_to_z": 1.5, "u_voice": 1, "u_play": 1, "u_bar": 1.3}
    try:
        lamps = Lamps({"file": "shaders/shadertoy/led_stage_arc.glsl", "uniforms": base}, [], w, h, None, None, None)
    except Exception as e:                                                  # no GPU here
        pytest.skip(str(e))
    skin = np.full((h, w, 4), 255, np.uint8)
    skin[..., :3] = (60, 110, 190)
    skin[:, : w // 2, 3] = 0                                                # nobody on the left half
    none, no_data = np.zeros((h // 2, w // 2, 4), np.uint8), np.zeros((h // 2, w // 2, 3), np.uint16)
    below = np.full((h, w, 3), 40, np.uint8)
    shot = lambda data, **k: (lamps.knobs.update({n: (lambda t, v=v: v) for n, v in k.items()})       # noqa: E731
                              or lamps.light(below, 0.0, skin, data, none, no_data).astype(int))
    front, top = _surfaces(h, w, (0, -1, 0), kind=2), _surfaces(h, w, (0, 0, 1), kind=2)
    quiet = shot(front, u_kick_t=9, u_snare_t=9)
    assert (quiet[:, : w // 2 - 2] == 40).all()                             # the stage is left as it was
    here = np.s_[30:60, 60:90]
    gain = lambda data, **k: (shot(data, **{"u_kick_t": 9, "u_snare_t": 9, **k})[here]                 # noqa: E731
                              - shot(data, u_kick_t=9, u_snare_t=9)[here]).mean()
    assert gain(top, u_snare_t=0) > gain(front, u_snare_t=0) + 5            # a snare's lamps hang above
    assert gain(front, u_kick_t=0) > 5                                      # a kick's lasers stand before them
    edges = []
    for how in ({"gloss": 0.95, "metal": 1.0}, {}):                         # a drum's curve: chrome, then felt
        curve = np.concatenate([_surfaces(h, 1, (np.sin(a), -np.cos(a), 0.45), **how)
                                for a in np.linspace(-1.3, 1.3, w)], axis=1)
        lit = shot(curve, u_kick_t=9, u_snare_t=9)[here]
        edges.append(np.abs(np.diff(lit, axis=1)).max())
    assert edges[0] > 2 * edges[1]                                          # the screens' own edges show in it


def test_the_floor_shows_the_players_mirrored():
    pytest.importorskip("moderngl")
    from core.video.blender_layer import Lamps
    w, h = 96, 96
    base = {"u_band": 3, "u_lens": 28, "u_eye_x": 0.65, "u_eye_y": -5, "u_eye_z": 1.8, "u_to_x": 0.65, "u_to_y": 0, "u_to_z": 0.3}
    try:
        lamps = Lamps({"file": "shaders/shadertoy/led_stage_arc.glsl", "uniforms": base}, [], w, h, None, None, None)
    except Exception as e:
        pytest.skip(str(e))
    nobody, no_data = np.zeros((h, w, 4), np.uint8), np.zeros((h, w, 3), np.uint16)
    red = np.zeros((h // 2, w // 2, 4), np.uint8)
    red[..., 2] = red[..., 3] = 255
    below = np.full((h, w, 3), 20, np.uint8)
    plain = lamps.light(below, 0.0, nobody, no_data, np.zeros_like(red), no_data[::2, ::2])
    wet = lamps.light(below, 0.0, nobody, no_data, red, _surfaces(h // 2, w // 2, (0, -1, 0), depth=5.5))
    assert (plain == 20).all()
    assert (wet[:10] == 20).all() and (wet[60, 48].astype(int) - 20)[0] > 15   # on the floor, not in the air


def test_a_lit_scene_asks_blender_for_surfaces_and_a_mirror(fake_blender, monkeypatch):
    from core.video import blender_layer
    blend, calls = fake_blender

    class Fake:
        mirror = 0.5

        def __init__(self, *a):
            pass

        def light(self, below, t, *pics):
            assert len(pics) == 4
            return below + 1
    monkeypatch.setattr(blender_layer, "Lamps", Fake)
    spec = {"file": str(blend), "transparent": True, "lit": {"file": "x.glsl", "surfaces": {"Skin": {"skin": True}}}}
    make = lambda: blender_layer.BlenderLayer(spec, [], 64, 36, FPS, grid=_grid(), span=(5.0, 5.2))    # noqa: E731
    layer = make()
    job = calls[0]
    assert job["surfaces"] == {"Skin": {"skin": True}} and job["mirror"]["scale"] == 0.5
    assert layer.missing() == layer.frames                                   # the surfaces are not there yet
    for k in layer.frames:
        for kind in "gmn":
            cv2.imwrite(str(layer.extra_path(kind, k)), np.zeros((4, 4, 3), np.uint16))
    assert layer.missing() == []
    make()
    assert len(calls) == 1
    assert (layer.frame_at_over(np.zeros((36, 64, 3), np.uint8), 152 / FPS) == 1).all()


def test_a_screen_is_painted_through_the_map(fake_blender):
    from core.video.blender_layer import BlenderLayer
    blend, calls = fake_blender
    spec = {"file": str(blend), "screens": {"painel": {"source": "solid", "color": [10, 220, 30]}},
            "screen_size": 16}
    layer = BlenderLayer(spec, [], 64, 36, FPS, grid=_grid(), span=(0.0, 0.2))
    assert calls[0]["screens"] == ["painel"] and "out_uv" in calls[0]
    img = layer.frame_at(3 / FPS)
    assert (img[10, 5] == [10, 220, 30]).all()                      # the left half: the screen
    assert img[10, 50, 0] == 3 and img[10, 50, 1] == 0              # the right half: the scene


def test_the_drummer_needs_its_notes_and_the_layer_its_file(tmp_path):
    from core.video.blender_layer import BlenderLayer
    with pytest.raises(ValueError):
        motion.build({"performers": [{"kind": "drummer", "rig": "R"}]}, [], 0, 10, FPS)
    with pytest.raises(ValueError):
        motion.build({"performers": [{"kind": "dancer"}]}, [], 0, 10, FPS)
    with pytest.raises(FileNotFoundError):
        BlenderLayer({"file": str(tmp_path / "nope.blend")}, [], 64, 36, FPS, span=(0, 1))


# ----------------------------------------------------------------------------- the life

LIFE = {"look": {"at": {"out": [0, 0], "hands": [-8, 11]}, "partner": [18, 0], "accent": [-4, -4]}, "ears": {}}


def test_a_life_moves_the_drummer_with_the_beat_and_replaces_the_dip_and_the_nod():
    grid = _grid()
    times = np.arange(0, 240) / FPS
    notes = [_note(0.5 * i, 42) for i in range(16)] + [_note(4.0, 49)]
    chans = drummer.channels({"rig": "R", "life": LIFE}, notes, times, grid, FPS)
    body = next(c for c in chans if c["kind"] == "body")
    assert "dip" not in body and set(body["loose"]) == {"side", "rise", "roll", "lean"}
    rise = np.array(body["loose"]["rise"])
    assert rise[45] < rise[37] - 0.01 and rise[75] < rise[67] - 0.01       # down on the beats, up between them
    assert rise[114] > rise[84] + 0.01                                     # she opens up before the crash (frame 120)
    assert np.abs(np.diff(rise)).max() < 0.016                             # and nothing jumps (the old dip: 2 cm a frame)
    heads = [c for c in chans if c.get("bone") == "head"]
    assert [c["axis"] for c in heads] == ["up", "front", "side"]
    assert max(np.abs(np.diff(c["degrees"])).max() for c in heads) < 8
    foot = next(c for c in chans if c.get("bone") == "foot_fk.L")          # the hi-hat's foot, nothing to play
    assert min(foot["degrees"]) < -5 and max(foot["degrees"]) == 0
    assert {c["key"] for c in chans if c["kind"] == "shape"} == {"ARC_ear_L", "ARC_ear_R"}
    plain = drummer.channels({"rig": "R", "aim": False, "life": LIFE}, notes, times, grid, FPS)
    assert any(c["kind"] == "move" and c["bone"] == "chest" for c in plain)   # with no body channel, on its own


def test_the_life_looks_the_same_whatever_stretch_is_rendered():
    from core.blender import life
    grid = _grid()
    times = np.arange(0, 330) / FPS
    whole = life.curves("R", LIFE, times, grid.beats, grid.downbeats, [4.0])
    late = life.curves("R", LIFE, times[200:300], grid.beats, grid.downbeats, [4.0])
    for key in ("side", "rise", "nod", "turn"):
        assert np.allclose(whole[key][200:300], late[key]), key
    assert np.allclose(whole["ears"][0][200:300], late["ears"][0])
    other = life.curves("G", LIFE, times, grid.beats, grid.downbeats, [4.0])
    assert not np.allclose(whole["turn"], other["turn"])                   # two players are not one


def test_the_players_look_at_each_other_at_a_phrases_end_and_blink_on_the_way():
    from core.blender import life
    grid = _grid()                                                         # bars of 2 s: the phrase ends at 8 s
    times = np.arange(0, 330) / FPS
    for rig in ("R", "G"):
        moved = life.curves(rig, LIFE, times, grid.beats, grid.downbeats)
        assert moved["turn"][240] == pytest.approx(18, abs=1.5)
        assert any(6.8 < b < 7.4 for b in moved["blinks"])
    chans = motion.performer_channels({"kind": "guitarist", "rig": "G", "life": LIFE}, [], times, FPS, grid)
    assert not any("blinks" in c for c in chans)
    eyes = next(c for c in chans if c.get("key") == "ARC_blink")
    assert max(eyes["values"][204:225]) == 1.0
    keys = life.looks({**life.LOOK, **LIFE["look"]}, 60.0, grid.beats, grid.downbeats, [4.0], 1)
    assert min(np.diff([k[0] for k in keys])) >= life.GLANCE - 1e-6        # none too short to read


def test_a_guitarists_life_leaves_the_body_to_the_sway():
    times = np.arange(0, 120) / FPS
    with_life = guitarist.channels({"rig": "G", "life": LIFE}, [], None, times, _grid())
    without = guitarist.channels({"rig": "G"}, [], None, times, _grid())
    assert with_life[:len(without)] == without
    assert all(c.get("bone") == "head" or c["kind"] == "shape" for c in with_life[len(without):])


def test_a_waiting_hand_is_never_still_and_still_lands_on_its_notes():
    grid = _grid()
    times = np.arange(0, 300) / FPS
    notes = [_note(0.5 + i, 38) for i in range(9)]                         # the snare, a second apart
    hand = lambda spec: next(c for c in drummer.channels({"rig": "R", "life": spec}, notes, times, grid, FPS)
                             if c.get("bone") == "hand_ik.L")
    loose, held = hand(LIFE), hand({**LIFE, "hands": 0})
    assert "side" not in held
    on = [15 + 30 * i for i in range(9)]
    for key in ("lift", "side", "front", "rise", "twist"):
        assert np.allclose(np.array(loose[key])[on], 0.0), key             # the stick on the piece on its frame
    waits = [np.array(loose["lift"])[f + 6:f + 20] for f in on[:-1]]
    assert all(np.abs(np.diff(w)).max() > 0.01 for w in waits) and min(w.min() for w in waits) >= 0.15
    assert np.ptp([w.mean() for w in waits]) > 0.1                         # no two waits alike
    assert np.ptp(loose["side"]) > 0.01                                    # and it goes along with the body


def test_the_players_alone_under_the_light_of_what_is_behind_them(fake_blender):
    from core.video.blender_layer import BlenderLayer
    blend, calls = fake_blender
    grid = _grid()
    plain = {"file": str(blend), "transparent": True}
    spec = {**plain, "hide": ["Forest"], "lens": 28, "shift": [0, 0], "lit": {"level": 0.5, "spill": 0.5, "rim": 0.0}}
    layer = BlenderLayer(spec, [], 64, 36, FPS, grid=grid, span=(5.0, 5.2))
    assert calls[0]["hide"] == ["Forest"] and calls[0]["lens"] == 28 and calls[0]["shift"] == [0, 0]
    other = BlenderLayer(plain, [], 64, 36, FPS, grid=grid, span=(5.0, 5.2))
    assert other.folder != layer.folder and "hide" not in calls[1]           # another picture, its own frames
    dark, light = (layer.frame_at_over(np.full((36, 64, 3), v, np.uint8), 152 / FPS) for v in (0, 200))
    assert dark[4, 30, 0] == pytest.approx(76, abs=1)                        # its own light only
    assert light[4, 30, 0] > dark[4, 30, 0] + 40                             # the screens behind light it too
    assert (light[30, 30] == 200).all()
    with pytest.raises(ValueError):
        BlenderLayer({"file": str(blend), "lit": {"level": 1}}, [], 64, 36, FPS, grid=grid, span=(5.0, 5.2))
