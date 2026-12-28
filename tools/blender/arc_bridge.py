"""ARC's side inside Blender: put a performance into a scene and render the frames ARC asks for.

Runs in Blender's own Python (bpy, mathutils and the standard library; nothing from ARC).
One job:

    blender --factory-startup -b scene.blend --python tools/blender/arc_bridge.py -- job.json

or a worker that stays up and takes jobs from a folder, so Blender's start-up is paid once
(here it waits ~3 min on a drive that does not answer before it does anything):

    blender --factory-startup -b --python tools/blender/arc_bridge.py -- --serve <folder> --idle 1800

``--factory-startup`` keeps add-ons out (the MCP add-on keeps a server alive and the process
would never end). A job is JSON:

    {"mode": "render",                 # render | perform | inspect | script
     "file": "C:/.../scene.blend",     # the scene (a worker keeps it open between jobs, the
                                       # scene put back as it came, and opens it again only
                                       # when it changed on disk: opening costs ~3 min here)
     "fps": 30,                        # the song's frame rate: Blender frame k is song second k / fps
     "motion": {...},                  # what moves (below); optional
     "frames": [1080, 1081, ...],      # render: the song frames to render
     "out": "C:/.../b_{frame:06d}.png",# render: where each picture goes
     "out_uv": "C:/.../u_{frame:06d}.png",   # render: optional, the screens' map (below)
     "screens": ["painel"],            # render: the ARC_screen_<name> materials, in this order
     "out_data": "C:/.../g_{frame:06d}.png", # render: optional, each picture's surfaces (below)
     "surfaces": {"Material": {"gloss": 0.9, "metal": 1, "skin": true, "thin": ["Ear.L"]}},
                                       # out_data: what the materials do not say themselves (thin:
                                       # shape keys, the skin they move is thin: an ear)
     "mirror": {"out": "C:/.../m_{frame:06d}.png", "out_data": "...", "scale": 0.5},  # render:
                                       # optional, the scene as the ground (z = 0) mirrors it
     "resolution": [480, 854],         # render: the picture's size
     "camera": "Camera_9x16",          # render: optional, the scene's camera otherwise
     "view_layer": "ViewLayer",        # render: optional, the active one otherwise (only it renders)
     "transparent": false,             # render: the sky see-through (an RGBA picture)
     "samples": 16,                    # render: optional EEVEE samples
     "hide": ["Forest", "Ground"],     # render: optional, collections left out of the picture
     "lens": 28.0,                     # render: optional, the camera's lens (mm)
     "shift": [0, 0],                  # render: optional, its shift
     "save": true,                     # perform: write the scene back to its .blend
     "report": "C:/.../inspect.json",  # inspect: where the scene's names go
     "script": "C:/.../x.py",          # script: Python run on the scene (tests build scenes so)
     "save_as": "C:/.../copy.blend"}   # script: a copy saved after it

``perform`` is what a person opening the .blend sees: the motion goes into an NLA track named
"ARC" (their own animation stays theirs, on top of it), the song goes into the sequencer and
markers name its bars, sections and chords, so the camera can be animated by ear. ``render``
applies the same motion to the scene in memory (nothing saved) and renders. ``inspect``
writes the scene's cameras, rigs and ARC_* objects for ARC to check its names against.

The screens' map: with ``out_uv``, every frame is rendered a second time with every
material swapped, in memory, for a flat colour: a screen (a material ``ARC_screen_<name>``)
shows its texture coordinates (red = u, green = v, blue = (its index + 1) / 16), everything
else is cut out (alpha 0), so what stands in front of a screen hides it. 16-bit, no colour
transform: ARC paints its own layers onto the screens through it.

The surfaces: with ``out_data``, the same render also writes, for each pixel, which way the
surface there faces, how far it is and what it is made of, so that ARC can light the picture
itself. 16-bit, three channels: red = the normal's first octahedral coordinate (10 bits, high)
and the gloss (6 bits), green = its second one (10), the metal (3) and the kind (3: 0 ink or
nothing, 1 a surface, 2..7 skin, thicker to thinner), blue = the distance along the camera's
axis over ``DEPTH`` metres. ``mirror`` renders once more from under the ground, the camera
mirrored in it, the picture turned back upright: what a wet floor shows at the same pixel.

The motion (ARC computes every value; this only puts them in place):

    {"start": 1080, "count": 900,          # song frames the arrays cover, one value a frame
     "audio": "C:/.../song.wav",           # perform: the song (Blender frame 0 = its start)
     "markers": [[1080, "18"], [1080, "E:min7"], ...],
     "channels": [
       {"kind": "value", "object": "Capybara_rig", "bone": "head", "path": "location", "index": 2,
        "values": [...], "add": true},                 # add: on top of the pose it has at rest
       {"kind": "rotate", "object": "ARC_cymbal_crash", "axis": "X", "degrees": [...]},
                                                       # axis: X, Y, Z (the part's own, as posed
                                                       # at rest) or side, front, up (the object's:
                                                       # its left, where it faces (-Y), up)
       {"kind": "move", "object": "Capybara_guitar_rig", "bone": "torso",
        "side": [...], "front": [...], "rise": [...]},  # metres in the scene along those, on top
                                                       # of where it rests
       {"kind": "reach", "object": "Capybara_rig", "bone": "hand_ik.R", "tip": "Drumstick.R",
        "targets": ["ARC_hit_snare", "ARC_hit_hihat"],
        "from": [...], "to": [...], "travel": [...],   # target indexes, 0..1 of the way between
        "lift": [...], "height": 0.05, "angle": 50.0,  # 0..1 up (m, degrees at 1)
        "side": [...], "front": [...], "rise": [...],  # optional: metres the wrist strays between
        "twist": [...],                                # hits, and degrees the stick turns about up
        "up": "ARC_strum_top",                         # optional: lift along this object's Z
        "aim": {"shoulder": "ORG-upper_arm.R",         # optional: the stick points at the piece
                "pair": ["ORG-upper_arm.L", "ORG-upper_arm.R"], "arm": ["ORG-upper_arm.R", "ORG-forearm.R"],
                "pitch": [-20, 55], "prefer": 15, "front": 0.35, "clear": 0.35, "fold": 0.45,
                "most": 0.96, "smooth": 0.06, "turn": 60, "fps": 30},
        "wrist": {"forearm": "ORG-forearm.R",          # optional: the paw kept as it is against
                  "pole": "upper_arm_ik_target.R",     # its forearm at rest
                  "free": 10}},
       {"kind": "shape", "object": "Capybara_rig", "key": "ARC_blink", "values": [...]},
                                                       # a shape key's value on the object's meshes
                                                       # that have it (itself, its children, those
                                                       # its armature deforms)
       {"kind": "body", "object": "Capybara_rig", "bone": "chest", "hands": ["hand_ik.L", "hand_ik.R"],
        "yaw": 30, "pitch": [-6, 24], "share": 0.35, "smooth": 0.15, "fps": 30,
        "dip": {"bone": "torso", "axis": "X", "degrees": [...]},
        "loose": {"side": [...], "rise": [...], "roll": [...], "lean": [...]}}]}
                                                       # loose: the chest's own give with the beat
                                                       # (metres; degrees, + its left side up, + forward)
                                                       # (any channel: "optional": true, left
                                                       # out when its object or bone is not there)

A ``reach`` puts the stick's tip (the far end of ``tip``; with no ``tip``, the control itself)
on the target the limb travels to: at ``lift`` 0 the tip is on the target (the hit); ``lift``
raises the wrist (``height`` metres at 1) and turns the stick up about it (``angle`` degrees),
as a stroke from the wrist does. The hand holds the stick the way it does at rest, or, with
``aim``, turned so the stick points at the piece from ``front`` metres in front of the
shoulders' middle (``pair``, left and right; as seen from above), down by the pitch (within
``pitch``) nearest ``prefer`` degrees that keeps the wrist ``fold`` to ``most`` of the arm
from its shoulder and ``clear`` metres in front of the shoulders, off the chest and the
belly (_hold; the IK must not stretch the arm to get there).

With ``wrist``, the paw keeps the turn against its forearm (the ``forearm`` bone, as the IK
puts it) that it has at rest: once everything is keyed, the rig is played frame by frame, each
hand turned with its forearm and its stick then pointed where the reach wants by the least
further bend of the wrist (settle_wrists). With ``aim`` too, the stick's way is chosen among
turns about the up of up to ``aim.turn`` degrees off the front point's, the wrist bent less
than ``free`` degrees off its rest preferred: the elbow is worked out from the shoulder, the
wrist and the pole (``pole``; two bones, the elbow toward the pole, as the IK puts it).

A ``body`` turns and leans the chest toward what its ``hands`` play, so they reach it without
stretching (put_body); the reach channels then aim from where it put the shoulders. Two
``rotate`` channels on one part (a dip and a sway) add up, and so do two ``move`` channels.

Before a motion goes in, everything ARC moved goes back to rest (``ARC_rest``): the body and
the sticks are measured there, and what the motion no longer moves stays there.

The pose at rest is kept on the object (``ARC_rest``, written the first time) so that a second
``perform`` adds to the pose the person made, not to the last performance. An object without
ARC's track has no performance on it: its pose is the rest, and an old ``ARC_rest`` goes.
"""
import json
import math
import os
import sys
import shutil
import tempfile
import time
import types
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

# What a render looks like as this file makes it: ARC keeps rendered frames per version, so raise
# it when a change here changes the pictures (not for one that only tidies or explains).
RENDER_VERSION = 3
TRACK = "ARC"
REST_KEY = "ARC_rest"
MARKERS_KEY = "ARC_markers"
SCREEN = "ARC_screen_"
ID_STEPS = 16.0                 # a screen's blue in the map: (index + 1) / ID_STEPS


class Stopped(RuntimeError):
    """ARC asked for the job to stop."""


# What outlives a job in a worker, which runs each job with this file loaded afresh (an edit
# to it applies from the next job on, without starting Blender again): the open file and where
# the job's lines go.
_STATE = sys.modules.setdefault("arc_bridge_state", types.ModuleType("arc_bridge_state"))
if not hasattr(_STATE, "open"):
    _STATE.open = {"path": None, "mtime": None, "settings": None}
    _STATE.sink = []                # extra places a line goes (the worker's job log)
    _STATE.stop_file = [None]
_sink, _stop_file = _STATE.sink, _STATE.stop_file


def say(msg):
    line = f"ARC {msg}"
    print(line, flush=True)
    for f in _sink:
        f.write(line + "\n")
        f.flush()


def check_stop():
    if _stop_file[0] is not None and Path(_stop_file[0]).exists():
        raise Stopped("stopped")


# ----------------------------------------------------------------------------- what a channel moves

def owner_of(ch):
    """(the object keyed, the pose bone or None, the path from the object to it)."""
    obj = bpy.data.objects.get(ch["object"])
    if obj is None:
        raise KeyError(f"no object {ch['object']!r} in the scene")
    bone = ch.get("bone")
    if bone:
        pb = obj.pose.bones.get(bone) if obj.pose else None
        if pb is None:
            raise KeyError(f"no bone {bone!r} in {obj.name}")
        return obj, pb, f'pose.bones["{bone}"]'
    return obj, None, ""


def rest_of(obj, key, read):
    """The value ``key`` had before ARC moved anything, kept on ``obj`` from the first time."""
    store = json.loads(obj.get(REST_KEY, "{}"))
    if key not in store:
        store[key] = read()
        obj[REST_KEY] = json.dumps(store)
    return store[key]


def rotation_path(target):
    mode = target.rotation_mode
    if mode == "QUATERNION":
        return "rotation_quaternion", 4
    if mode == "AXIS_ANGLE":
        raise ValueError(f"{target.name}: axis-angle rotation is not supported, use quaternions or Euler")
    return "rotation_euler", 3


class Keys:
    """Every keyframe of one object, gathered and then written in one go per F-curve."""

    def __init__(self, obj):
        self.obj = obj
        self.curves = {}                       # (path, index) -> values, one a frame

    def put(self, path, index, values):
        self.curves[(path, index)] = [float(v) for v in values]

    def write(self, start):
        """The keys into an action of their own, played by the NLA track "ARC"."""
        obj = self.obj
        drop_track(obj)
        ad = obj.animation_data or obj.animation_data_create()
        action = bpy.data.actions.new(f"{TRACK} {obj.name}")
        own = ad.action                        # the person's own action, back on top after
        ad.action = action                     # Blender keys an action only while it is assigned
        try:
            for (path, index), values in sorted(self.curves.items()):
                fc = action.fcurve_ensure_for_datablock(obj, path, index=index)
                fc.keyframe_points.add(len(values))
                co = []
                for k, v in enumerate(values):
                    co += [float(start + k), v]
                fc.keyframe_points.foreach_set("co", co)
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
                fc.update()
        finally:
            ad.action = own
        track = ad.nla_tracks.new()
        track.name = TRACK
        strip = track.strips.new(TRACK, int(start), action)
        if hasattr(strip, "action_slot") and len(action.slots):
            strip.action_slot = action.slots[0]
        strip.blend_type = "REPLACE"
        strip.extrapolation = "HOLD"
        return action


def keys_for(store, obj):
    name = f"{type(obj).__name__}:{obj.name}"
    if name not in store:
        store[name] = Keys(obj)
    return store[name]


def put_value(ch, store):
    obj, pb, base = owner_of(ch)
    target = pb if pb is not None else obj
    prop, index = ch["path"], ch.get("index")
    path = f"{base}.{prop}" if base else prop
    values = list(ch["values"])
    if ch.get("add"):
        key = f"{path}[{index}]" if index is not None else path

        def read():
            v = getattr(target, prop)
            return float(v[index] if index is not None else v)
        rest = rest_of(obj, key, read)
        values = [rest + v for v in values]
    keys_for(store, obj).put(path, -1 if index is None else index, values)


FRAME_AXES = {"SIDE": (1.0, 0.0, 0.0), "FRONT": (0.0, -1.0, 0.0), "UP": (0.0, 0.0, 1.0)}
# the object's own way round: its left (+X), where it faces (-Y, as a Rigify rig does), up


def axis_of(pb, name):
    """(a unit vector in the part's own space, whether it is one of the part's own axes): X, Y
    and Z are the part's; side, front and up the object's (FRAME_AXES), as the part lies at
    rest. ``pb`` None: the object itself."""
    name = str(name).upper()
    if name in ("X", "Y", "Z"):
        return Vector([1.0 if "XYZ"[i] == name else 0.0 for i in range(3)]), True
    if name not in FRAME_AXES:
        raise ValueError(f"axis {name!r}: X, Y, Z (the part's own) or side, front, up (the object's)")
    v = Vector(FRAME_AXES[name])
    if pb is not None:
        v = pb.bone.matrix_local.to_3x3().inverted() @ v
    return v.normalized(), False


def put_rotate(ch, store):
    obj, pb, base = owner_of(ch)
    target = pb if pb is not None else obj
    prop, n = rotation_path(target)
    path = f"{base}.{prop}" if base else prop
    rest = rest_of(obj, path, lambda: [float(x) for x in getattr(target, prop)])
    unit, own = axis_of(pb, ch.get("axis", "X"))
    # a second rotate channel on the same part (a dip and a sway) turns it further. About the
    # part's own axes a turn comes after the pose it rests in (Euler: added to that angle);
    # about the object's, before it: a head resting turned aside still rolls about the way
    # the body faces
    turns = store.turns.setdefault((obj.name, path), [None] * len(ch["degrees"]))
    cols = [[] for _ in range(n)]
    for k, d in enumerate(ch["degrees"]):
        turn = Quaternion(unit, math.radians(d))
        add, pre, post = turns[k] or (Vector((0.0, 0.0, 0.0)), None, Quaternion())
        if not own:
            pre = turn if pre is None else turn @ pre
        elif prop == "rotation_quaternion":
            post = post @ turn
        else:
            add = add + unit * math.radians(d)
        turns[k] = (add, pre, post)
        if prop == "rotation_quaternion":
            vals = list((pre or Quaternion()) @ Quaternion(rest) @ post)
        else:
            euler = Euler([r + a for r, a in zip(rest, add)], target.rotation_mode)
            vals = list(euler) if pre is None else \
                list((pre @ euler.to_quaternion()).to_euler(target.rotation_mode, euler))
        for i in range(n):
            cols[i].append(vals[i])
    keys = keys_for(store, obj)
    for i in range(n):
        keys.put(path, i, cols[i])


def put_move(ch, store):
    """A part moved along the object's own way round (FRAME_AXES): ``side``, ``front`` and
    ``rise`` metres in the scene a frame (any left out: 0), on top of where it rests. Two move
    channels on one part add up."""
    obj, pb, base = owner_of(ch)
    target = pb if pb is not None else obj
    path = f"{base}.location" if base else "location"
    rest = rest_of(obj, path, lambda: [float(x) for x in target.location])
    if pb is not None:
        # a bone's location is in its own rest space (or, without Local Location, its parent's;
        # the armature's with none), in the armature's units (before the object's scale)
        b = pb.bone
        space = b.matrix_local if b.use_local_location else (b.parent.matrix_local if b.parent else Matrix())
        to_local = space.to_3x3().inverted() * (1.0 / obj.matrix_world.to_scale()[0])
    else:
        parent_scale = obj.parent.matrix_world.to_scale()[0] if obj.parent else 1.0
        to_local = obj.matrix_basis.to_3x3().normalized() * (1.0 / parent_scale)
    count = max(len(ch.get(k) or []) for k in ("side", "front", "rise"))
    cols = [ch.get(k) or [0.0] * count for k in ("side", "front", "rise")]
    shifts = store.shifts.setdefault((obj.name, path), [Vector((0.0, 0.0, 0.0)) for _ in range(count)])
    axes = [Vector(FRAME_AXES[k]) for k in ("SIDE", "FRONT", "UP")]
    out = [[], [], []]
    for k in range(count):
        shifts[k] = shifts[k] + to_local @ sum((a * float(c[k]) for a, c in zip(axes, cols)), Vector())
        for i in range(3):
            out[i].append(rest[i] + shifts[k][i])
    keys = keys_for(store, obj)
    for i in range(3):
        keys.put(path, i, out[i])


def put_shape(ch, store):
    """A shape key's value (``key``) on the meshes of ``object`` that have it: the object
    itself, its children (a face hanging from a bone) and the meshes its armature deforms."""
    obj = bpy.data.objects.get(ch["object"])
    if obj is None:
        raise KeyError(f"no object {ch['object']!r} in the scene")
    name = ch["key"]
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and o.data.shape_keys is not None and name in o.data.shape_keys.key_blocks
              and (o == obj or o.parent == obj or o.find_armature() == obj)]
    if not meshes:
        raise KeyError(f"no shape key {name!r} on the meshes of {obj.name}")
    path = f'key_blocks["{name}"].value'
    for o in meshes:
        key = o.data.shape_keys
        rest_of(key, path, lambda: float(key.key_blocks[name].value))
        keys_for(store, key).put(path, 0, ch["values"])


def tip_of(stick):
    """The far end of a stick (along its longest bounding-box axis, the end farther from
    its origin), in world space."""
    box = [Vector(c) for c in stick.bound_box]
    lo = Vector([min(c[i] for c in box) for i in range(3)])
    hi = Vector([max(c[i] for c in box) for i in range(3)])
    axis = max(range(3), key=lambda i: hi[i] - lo[i])
    end = (lo + hi) / 2
    end[axis] = hi[axis] if abs(hi[axis]) >= abs(lo[axis]) else lo[axis]
    return stick.matrix_world @ end


def wrist_at_rest(rig, ch, hand0):
    """Where the wrist is at rest (world): the forearm's end (``wrist.forearm``, or the last of
    ``aim.arm``), which a control at rest out of the arm's reach is not; the control without them."""
    bone = (ch.get("wrist") or {}).get("forearm") or ((ch.get("aim") or {}).get("arm") or [None])[-1]
    fb = rig.pose.bones.get(bone) if bone else None
    return rig.matrix_world @ fb.tail if fb is not None else hand0.translation.copy()


def stick_of(rig, pb, base, ch):
    """The hand's world matrix at rest and its stick (the rest tip less the rest wrist, world;
    zero with no ``tip``), kept on the rig the first time."""
    stick = None
    if ch.get("tip"):
        stick = bpy.data.objects.get(ch["tip"])
        if stick is None:
            raise KeyError(f"no object {ch['tip']!r} (the stick) in the scene")
    hand0 = Matrix(rest_of(rig, f"{base}.matrix", lambda: [list(r) for r in (rig.matrix_world @ pb.matrix)]))
    reach = Vector(rest_of(rig, f"{base}.stick:{ch.get('tip', '')}",
                           lambda: list(tip_of(stick) - wrist_at_rest(rig, ch, hand0)) if stick is not None
                           else [0, 0, 0]))
    return hand0, reach


def targets_of(ch):
    out = []
    for name in ch["targets"]:
        o = bpy.data.objects.get(name)
        if o is None:
            raise KeyError(f"no object {name!r} (a target) in the scene")
        out.append(o.matrix_world.translation.copy())
    return out


def contacts(ch):
    """Where the tip is when it is down, frame by frame: ``travel`` of the way between two targets."""
    targets = targets_of(ch)
    return [targets[int(f0)].lerp(targets[int(f1)], float(w))
            for f0, f1, w in zip(ch["from"], ch["to"], ch["travel"])]


def _around(np, ch, H, up):
    """The tips frame by frame (F, 3), travelling between two targets round ``H`` (F, 3) as
    seen from above, not straight across: a hand going from one side of the kit to the other
    sweeps round in front of the body instead of through it."""
    targets = np.array([list(t) for t in targets_of(ch)])
    p0 = targets[np.asarray(ch["from"], dtype=int)]
    p1 = targets[np.asarray(ch["to"], dtype=int)]
    w = np.asarray(ch["travel"], dtype=float)[:, None]
    a0, a1 = p0 - H, p1 - H
    z0, z1 = a0 @ up, a1 @ up
    h0, h1 = a0 - z0[:, None] * up, a1 - z1[:, None] * up
    r0, r1 = np.linalg.norm(h0, axis=1), np.linalg.norm(h1, axis=1)
    u0 = h0 / np.maximum(r0, 1e-9)[:, None]
    u1 = h1 / np.maximum(r1, 1e-9)[:, None]
    turn = np.arctan2(np.cross(u0, u1) @ up, (u0 * u1).sum(axis=1))[:, None] * w
    u = u0 * np.cos(turn) + np.cross(up, u0) * np.sin(turn)
    return H + u * ((1 - w[:, 0]) * r0 + w[:, 0] * r1)[:, None] + ((1 - w[:, 0]) * z0 + w[:, 0] * z1)[:, None] * up


def up_of(ch):
    if not ch.get("up"):
        return Vector((0.0, 0.0, 1.0))
    o = bpy.data.objects.get(ch["up"])
    if o is None:
        raise KeyError(f"no object {ch['up']!r} (up:) in the scene")
    return (o.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()


def facing(rig):
    """The way a rig faces (its -Y, as Rigify builds them) and its up, in the world."""
    m = rig.matrix_world.to_3x3()
    return (-(m @ Vector((0.0, 1.0, 0.0)))).normalized(), (m @ Vector((0.0, 0.0, 1.0))).normalized()


def arm_of(rig, aim):
    """The shoulder's pose bone (its head is the joint) and the arm's length (its ``arm`` bones
    end to end), in the world."""
    sb = rig.pose.bones.get(aim["shoulder"])
    if sb is None:
        raise KeyError(f"no bone {aim['shoulder']!r} (the shoulder) in {rig.name}")
    length = 0.0
    for name in aim["arm"]:
        b = rig.data.bones.get(name)
        if b is None:
            raise KeyError(f"no bone {name!r} (the arm) in {rig.name}")
        length += b.length
    s = rig.matrix_world.to_scale()
    return sb, length * (s[0] + s[1] + s[2]) / 3.0


# ----------------------------------------------------------------------------- holding a stick

def _toward(np, T, H, up, fwd):
    """From ``H`` toward the tips ``T`` as seen from above, unit (..., 3)."""
    v = T - H
    flat = v - (v @ up)[..., None] * up
    n = np.linalg.norm(flat, axis=-1, keepdims=True)
    return np.where(n > 1e-6, flat / np.maximum(n, 1e-9), fwd)


def _front(np, left, right, up, fallback):
    """The way a body faces, from its left and right shoulders (..., 3): unit (..., 3)."""
    f = np.cross(left - right, up)
    n = np.linalg.norm(f, axis=-1, keepdims=True)
    return np.where(n > 1e-6, f / np.maximum(n, 1e-9), fallback)


HOLD_PITCH_COST = 0.05          # a radian² of stick pitch away from the preferred one
HOLD_TURN_COST = 0.02           # and of turn about the up off the front point's way
HOLD_BEND_COST = 0.05           # a radian² the wrist bends past ``free`` off its rest (a
                                # preference: the arm's reach comes first)
HOLD_LIMIT_COST = 50.0          # a m² past a limit: the arm's reach, its fold, the body's front
HOLD_TURN_STEP = 10.0           # degrees between the turns a stick chooses from


def _forearm(np, S, W, P, a, b):
    """The forearm the IK puts for the shoulder ``S``, the wrist ``W`` and the pole ``P``
    (..., 3): two bones ``a`` and ``b`` long, the elbow toward the pole (as Rigify's IK with
    its pole does, to ~1 cm). Its frame, unit (..., 3) each: the elbow's hinge, the way from
    the elbow to the wrist, and the one across both."""
    v = W - S
    d = np.linalg.norm(v, axis=-1, keepdims=True)
    u = v / np.maximum(d, 1e-9)
    d = np.clip(d, abs(a - b) + 1e-6, a + b - 1e-6)          # the wrist the arm reaches
    x = (a * a - b * b + d * d) / (2 * d)
    p = P - S
    p = p - (p * u).sum(axis=-1, keepdims=True) * u
    p = p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-9)
    E = S + u * x + p * np.sqrt(np.maximum(0.0, a * a - x * x))
    along = S + u * d - E
    along = along / np.maximum(np.linalg.norm(along, axis=-1, keepdims=True), 1e-9)
    hinge = np.cross(E - S, along)
    hinge = hinge / np.maximum(np.linalg.norm(hinge, axis=-1, keepdims=True), 1e-9)
    return hinge, along, np.cross(hinge, along)


def _hold(np, T, S, M, front, up, pitches, length, arm, aim, turns=0.0, wrist=None):
    """How each way of holding a stick on the tip ``T`` sits: (cost, limits broken, sticks,
    the wrist's reach, its bend off the rest), the sticks (..., K, 3), the rest (..., K).

    The stick points at ``T`` from ``aim.front`` metres in front of the shoulders' middle ``M``
    and ``aim.side`` metres out to the hand's own side (``aim.hand``: L or R; a stick that comes
    in across the body, the elbow out, not straight ahead of its shoulder), as seen from
    above, turned about the up by ``turns`` and down by ``pitches`` (radians,
    broadcast to (..., K)); the wrist is the tip less the stick. Best: down by ``aim.prefer``
    degrees, not turned, the wrist ``aim.fold`` to ``aim.most`` of the arm from the hand's
    shoulder ``S`` and ``aim.clear`` metres in front of the shoulders (off the chest and the
    belly), and with ``wrist`` (_wrist_aim, its pole ``P`` (..., 3) put where the shoulders
    are) the paw bent less than ``wrist.free`` off the way it holds the stick at rest.
    ``front``: the way the body faces."""
    H = M + front * float(aim.get("front", 0.35))
    if aim.get("side"):
        out = np.cross(up, front) * (-1.0 if str(aim.get("hand", "L")).upper() == "R" else 1.0)
        H = H + out * float(aim["side"])
    toward = _toward(np, T, H, up, front)[..., None, :]
    turned = np.asarray(turns, dtype=float)[..., None]
    toward = np.cos(turned) * toward + np.sin(turned) * np.cross(up, toward)
    sticks = np.cos(pitches)[..., None] * toward - np.sin(pitches)[..., None] * up
    W = T[..., None, :] - length * sticks
    d = np.linalg.norm(W - S[..., None, :], axis=-1)
    ahead = ((W - M[..., None, :]) * front[..., None, :]).sum(axis=-1)
    broken = HOLD_LIMIT_COST * (np.maximum(0.0, d - float(aim.get("most", 0.96)) * arm) ** 2
                                + np.maximum(0.0, float(aim.get("fold", 0.45)) * arm - d) ** 2
                                + np.maximum(0.0, float(aim.get("clear", 0.35)) - ahead) ** 2)
    prefer = math.radians(float(aim.get("prefer", 15.0)))
    cost = HOLD_PITCH_COST * (pitches - prefer) ** 2 + HOLD_TURN_COST * np.asarray(turns) ** 2 + broken
    bend = np.zeros_like(d)
    if wrist is not None:
        hinge, along, across = _forearm(np, S[..., None, :], W, wrist["P"][..., None, :], wrist["a"], wrist["b"])
        held = wrist["stick"]
        rest_way = hinge * held[0] + along * held[1] + across * held[2]
        bend = np.arccos(np.clip((rest_way * sticks).sum(axis=-1), -1.0, 1.0))
        cost = cost + HOLD_BEND_COST * np.maximum(0.0, bend - wrist["free"]) ** 2
    return cost, broken, sticks, d, bend


def _wrist_aim(rig, ch, reach, hand0):
    """What _hold judges a wrist's bend by (a reach channel with ``aim`` and ``wrist``), from
    the arm at rest: the arm's bones (``aim.arm``) end to end, the pole bone, the way the paw
    holds the stick in the forearm's frame, and ``free`` (radians)."""
    import numpy as np
    w, aim = ch["wrist"], ch["aim"]
    pb = rig.pose.bones
    m = rig.matrix_world
    scale = sum(m.to_scale()) / 3.0
    bones = [rig.data.bones.get(n) for n in aim["arm"]]
    if None in bones or len(bones) != 2:
        raise KeyError(f"the arm's two bones {aim['arm']} in {rig.name}")
    pole, shoulder = pb.get(w["pole"]), pb.get(aim["shoulder"])
    if pole is None or shoulder is None:
        raise KeyError(f"no bone {w['pole'] if pole is None else aim['shoulder']!r} in {rig.name}")
    a, b = (bone.length * scale for bone in bones)
    hinge, along, across = _forearm(np, np.array(list(m @ shoulder.head)),
                                    np.array(list(wrist_at_rest(rig, ch, hand0))), np.array(list(m @ pole.head)), a, b)
    u = np.array(list(reach.normalized()))
    return {"a": a, "b": b, "pole": w["pole"], "stick": np.array([u @ hinge, u @ along, u @ across]),
            "free": math.radians(float(w.get("free", 10.0)))}


def _smooth(np, x, sigma):
    if sigma < 0.5 or len(x) < 2:
        return x
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return np.convolve(np.pad(x, r, mode="edge"), k / k.sum(), mode="valid")


def _running_max(np, x, r):
    if r < 1 or len(x) < 2:
        return x
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, r, mode="edge"), 2 * r + 1).max(axis=-1)


def shoulder_track(rig, bone, store, count):
    """Where a shoulder bone's head is, frame by frame: where a body put it, or at rest (F, 3)."""
    import numpy as np
    S = store.solved.get((rig.name, bone))
    if S is not None:
        return S
    pb = rig.pose.bones.get(bone)
    if pb is None:
        raise KeyError(f"no bone {bone!r} (a shoulder) in {rig.name}")
    return np.tile(np.array(list(rig.matrix_world @ pb.head)), (count, 1))


def aim_sticks(rig, ch, tips, length, up, store, wrist=None):
    """The stick's way at each contact (unit, world) and the contacts themselves, travelling
    round the front of the body (``_around``): held as ``_hold`` finds best, its pitch (and
    with ``wrist``, _wrist_aim, its turn) smoothed over ``aim.smooth`` seconds where that
    breaks no limit. The shoulders (``aim.shoulder``, this hand's, and ``aim.pair``, left and
    right) and the pole are where a body put them (a ``body`` channel) or where they rest."""
    import numpy as np
    aim = ch["aim"]
    _sb, arm = arm_of(rig, aim)
    fwd, _ = facing(rig)
    T = np.array([list(t) for t in tips])
    n = len(T)
    upn, fwdn = np.array(list(up)), np.array(list(fwd))
    S = shoulder_track(rig, aim["shoulder"], store, n)
    if aim.get("pair"):
        left, right = (shoulder_track(rig, b, store, n) for b in aim["pair"])
        M, front = (left + right) / 2, _front(np, left, right, upn, fwdn)
    else:
        M, front = S, np.tile(fwdn, (n, 1))
    T = _around(np, ch, M + front * float(aim.get("front", 0.35)), upn)
    if wrist is not None:
        wrist = dict(wrist, P=shoulder_track(rig, wrist["pole"], store, n))
    lo, hi = (float(v) for v in aim.get("pitch", (-20.0, 55.0)))
    most = float(aim.get("turn", 60.0)) if wrist is not None else 0.0
    th, tu = (g.ravel() for g in np.meshgrid(np.radians(np.arange(lo, hi + 1e-6, 1.0)),
                                             np.radians(np.arange(-most, most + 1e-6, HOLD_TURN_STEP)),
                                             indexing="ij"))
    best = _hold(np, T, S, M, front, upn, th, length, arm, aim, tu, wrist)[0].argmin(axis=1)
    raw, raw_turn = th[best], tu[best]
    sigma = float(aim.get("smooth", 0.06)) * float(aim.get("fps", 30.0))
    soft, soft_turn = _smooth(np, raw, sigma), _smooth(np, raw_turn, sigma)
    _c, broken_raw, sticks_raw, d_raw, bend_raw = _hold(np, T, S, M, front, upn, raw[:, None], length, arm,
                                                        aim, raw_turn[:, None], wrist)
    _c, broken_soft, sticks_soft, d_soft, bend_soft = _hold(np, T, S, M, front, upn, soft[:, None], length,
                                                            arm, aim, soft_turn[:, None], wrist)
    # smoothing must not break a limit the frame's own choice keeps: there that choice stands
    own = broken_soft[:, 0] > broken_raw[:, 0] + 1e-4
    sticks = np.where(own[:, None], sticks_raw[:, 0], sticks_soft[:, 0])
    pitch = np.degrees(np.where(own, raw, soft))
    reach = np.where(own, d_raw[:, 0], d_soft[:, 0]) / arm
    broken = np.where(own, broken_raw[:, 0], broken_soft[:, 0])
    said = (f"aim {rig.name}/{ch['bone']}: stick down {pitch.min():.0f}..{pitch.max():.0f} deg "
            f"(median {np.median(pitch):.0f}), wrist at {reach.min():.2f}..{reach.max():.2f} of the arm, "
            f"{int((broken > 1e-4).sum())} frames breaking a limit")
    if wrist is not None:
        turn = np.degrees(np.where(own, raw_turn, soft_turn))
        bend = np.degrees(np.where(own, bend_raw[:, 0], bend_soft[:, 0]))
        said += (f"; turned {turn.min():.0f}..{turn.max():.0f} deg, the paw bent {np.median(bend):.0f} "
                 f"(median) to {bend.max():.0f} deg off its rest")
    say(said)
    return [Vector(list(s)) for s in sticks], [Vector(list(t)) for t in T]


def put_reach(ch, store):
    rig, pb, base = owner_of(ch)
    if pb is None:
        raise ValueError("reach: needs the hand's control bone (bone:)")
    hand0, reach = stick_of(rig, pb, base, ch)
    tips = contacts(ch)
    up = up_of(ch)
    sticks = None
    if ch.get("aim") and reach.length > 1e-6:
        try:
            wrist = _wrist_aim(rig, ch, reach, hand0) if ch.get("wrist") else None
            sticks, tips = aim_sticks(rig, ch, tips, reach.length, up, store, wrist)
        except KeyError as e:                   # a rig without the arm's bones: held as at rest
            say(f"aim left out on {rig.name}/{ch['bone']}: {e.args[0]}")
    height, angle = float(ch.get("height", 0.05)), float(ch.get("angle", 50.0))
    inv_rig = rig.matrix_world.inverted()
    rot_prop, n = rotation_path(pb)
    rot0 = hand0.to_3x3().normalized()
    scale0 = Matrix.Diagonal(hand0.to_scale()).to_4x4()
    cols_loc = [[], [], []]
    cols_rot = [[] for _ in range(n)]
    ways, turns = [], []
    ahead, _up = facing(rig)
    way = [(Vector((0.0, 0.0, 1.0)).cross(ahead), ch.get("side")), (ahead, ch.get("front")),
           (Vector((0.0, 0.0, 1.0)), ch.get("rise"))]
    for k, lift in enumerate(ch["lift"]):
        lift = float(lift)
        if sticks is not None:                   # the hand turned so the stick points so
            stick = sticks[k] * reach.length
            hold = reach.rotation_difference(stick).to_matrix() @ rot0
        else:                                    # the hand holding it as it does at rest
            stick, hold = reach, rot0
        side = stick.cross(up)
        side = side.normalized() if side.length > 1e-6 else Vector((1.0, 0.0, 0.0))
        # the wrist's turn that raises the tip: of the two ways round ``side``, the one it goes up by
        probe = Matrix.Rotation(math.radians(10), 3, side) @ stick
        sign = 1.0 if probe.dot(up) >= stick.dot(up) else -1.0
        turn = Matrix.Rotation(sign * math.radians(angle * lift), 3, side)
        if ch.get("twist"):
            turn = Matrix.Rotation(math.radians(ch["twist"][k]), 3, up) @ turn
        ways.append(stick.normalized() if stick.length > 1e-9 else None)
        turns.append(turn)
        wrist = tips[k] - stick + up * (height * lift)
        for axis, metres in way:
            if metres:
                wrist = wrist + axis * float(metres[k])
        world = Matrix.Translation(wrist) @ (turn @ hold).to_4x4() @ scale0
        local = rig.convert_space(pose_bone=pb, matrix=inv_rig @ world, from_space="POSE", to_space="LOCAL")
        loc, rot, _scale = local.decompose()
        for i in range(3):
            cols_loc[i].append(loc[i])
        vals = list(rot) if rot_prop == "rotation_quaternion" else list(rot.to_euler(pb.rotation_mode))
        for i in range(n):
            cols_rot[i].append(vals[i])
    keys = keys_for(store, rig)
    for i in range(3):
        keys.put(f"{base}.location", i, cols_loc[i])
    for i in range(n):
        keys.put(f"{base}.{rot_prop}", i, cols_rot[i])
    if ch.get("wrist"):
        forearm = rig.pose.bones.get(ch["wrist"]["forearm"])
        if forearm is None:
            say(f"wrist left out on {rig.name}/{ch['bone']}: no bone {ch['wrist']['forearm']!r}")
            return
        held = rot0.inverted() @ reach
        store.wrists.append({"rig": rig, "pb": pb, "base": base, "forearm": forearm, "prop": rot_prop, "n": n,
                             "rest": (rig.matrix_world @ forearm.matrix).to_3x3().normalized().inverted() @ rot0,
                             "stick": held.normalized() if held.length > 1e-9 else None,
                             "ways": ways, "turns": turns, "scale": scale0})


# ----------------------------------------------------------------------------- the body

BODY_TABLE = (10.0, 6.0)        # degrees between the turns and leans the shoulders are measured at
BODY_STEP = (2.5, 2.0)          # and between those the body chooses from
BODY_TURN_COST = 0.02           # m² a radian² of turn away from where the hands are costs
BODY_LEAN_COST = 0.03           # and of lean


def _bilinear(np, table, ys, ps, y, p):
    """``table`` (..., len(ys), len(ps), 3) at the points (y, p) (N,): (..., N, 3)."""
    fy = np.clip((y - ys[0]) / max(ys[-1] - ys[0], 1e-9) * (len(ys) - 1), 0, len(ys) - 1 - 1e-9)
    fp = np.clip((p - ps[0]) / max(ps[-1] - ps[0], 1e-9) * (len(ps) - 1), 0, len(ps) - 1 - 1e-9)
    i, j = fy.astype(int), fp.astype(int)
    a, b = (fy - i)[:, None], (fp - j)[:, None]
    i1, j1 = np.minimum(i + 1, len(ys) - 1), np.minimum(j + 1, len(ps) - 1)
    return ((1 - a) * (1 - b) * table[..., i, j, :] + a * (1 - b) * table[..., i1, j, :]
            + (1 - a) * b * table[..., i, j1, :] + a * b * table[..., i1, j1, :])


def put_body(ch, store):
    """The chest (``bone``) turning toward what the hands play and leaning in to reach it.

    Every frame it takes the turn (about the rig's up, up to ``yaw`` degrees) and lean (about
    its X, within ``pitch``) where the ``hands`` (their reach channels, with ``aim``) hold
    their sticks best (``_hold``), turned ``share`` of the way toward where the hands are; then
    the turn is smoothed over ``smooth`` seconds and the lean too, after its peaks are held as
    long, so the body is already there for a far stroke. The shoulders are measured on the
    rig at a grid of turns and leans, not guessed (the hands' poles too, for the aim to work out
    their elbows; the body itself does not weigh the wrists). ``dip``: the torso's own dip (a rotate
    channel's bone, axis and degrees), which carries the shoulders too. ``loose``: the chest's
    own give on top of the turn and the lean (moved by ``side`` and ``rise``, tilted by ``roll``,
    bowed by ``lean`` about its pivot): the shoulders go with it, the hips stay."""
    import numpy as np
    rig, chest, base = owner_of(ch)
    hands = [c for c in store.channels if c.get("kind") == "reach" and c.get("object") == rig.name
             and c.get("bone") in ch.get("hands", ()) and c.get("aim") and c.get("tip")]
    if not hands:
        raise ValueError(f"body on {rig.name}: no aimed reach channel for {ch.get('hands')}")
    fps = float(ch.get("fps", 30.0))
    mw = rig.matrix_world
    fwd, up = facing(rig)
    upn, fwdn = np.array(list(up)), np.array(list(fwd))
    rot_prop, nrot = rotation_path(chest)
    rest_of(rig, f"{base}.{rot_prop}", lambda: [float(x) for x in getattr(chest, rot_prop)])
    M0, pivot = chest.matrix.copy(), chest.head.copy()      # at rest: ARC's moves were put back

    def chest_local(yaw, pitch, over=Matrix()):
        turn = Matrix.Rotation(math.radians(yaw), 4, "Z") @ Matrix.Rotation(math.radians(pitch), 4, "X")
        m = over @ Matrix.Translation(pivot) @ turn @ Matrix.Translation(-pivot) @ M0
        return rig.convert_space(pose_bone=chest, matrix=m, from_space="POSE", to_space="LOCAL")

    # every shoulder the hands aim from, measured with the chest at a grid of turns and leans
    names = []
    for h in hands:
        for b in [h["aim"]["shoulder"], *(h["aim"].get("pair") or []), *([h["wrist"]["pole"]] if h.get("wrist") else [])]:
            if b not in names:
                names.append(b)
    bones = []
    for b in names:
        pb = rig.pose.bones.get(b)
        if pb is None:
            raise KeyError(f"no bone {b!r} (a shoulder) in {rig.name}")
        bones.append(pb)
    yaw_max = float(ch.get("yaw", 30.0))
    p_lo, p_hi = (float(v) for v in ch.get("pitch", (-6.0, 24.0)))
    ys = np.linspace(-yaw_max, yaw_max, max(2, int(math.ceil(2 * yaw_max / BODY_TABLE[0])) + 1))
    ps = np.linspace(p_lo, p_hi, max(2, int(math.ceil((p_hi - p_lo) / BODY_TABLE[1])) + 1))
    table = np.zeros((len(names), len(ys), len(ps), 3))
    basis0 = chest.matrix_basis.copy()
    for i, y in enumerate(ys):
        for j, p in enumerate(ps):
            chest.matrix_basis = chest_local(float(y), float(p))
            bpy.context.view_layer.update()
            for b, pb in enumerate(bones):
                table[b, i, j] = list(mw @ pb.head)
    chest.matrix_basis = basis0
    bpy.context.view_layer.update()

    # the torso's dip on the beat turns the shoulders about the torso's head
    count = len(hands[0]["lift"])
    dips = [None] * count
    dip = ch.get("dip")
    if dip:
        torso = rig.pose.bones.get(dip["bone"])
        if torso is None:
            raise KeyError(f"no bone {dip['bone']!r} in {rig.name}")
        unit = Vector([1.0 if a == dip.get("axis", "X").upper() else 0.0 for a in "XYZ"])
        axis = (mw.to_3x3() @ (torso.matrix.to_3x3() @ unit)).normalized()
        hinge = np.array(list(mw @ torso.head))
        dips = [(np.array([list(r) for r in Matrix.Rotation(math.radians(d), 3, axis)]), hinge)
                for d in dip["degrees"]]

    # the chest's own give: about its pivot, over the turn and the lean, then moved
    give = [None] * count
    extra = [Matrix()] * count                                       # the same in the armature's space
    if ch.get("loose"):
        g = ch["loose"]
        way, upv, at = np.cross(upn, fwdn), upn, np.array(list(mw @ pivot))
        inv, size = mw.to_3x3().normalized().inverted(), mw.to_scale()[0]
        for k in range(count):
            turn = (Matrix.Rotation(math.radians(g["roll"][k]), 3, Vector(fwdn))
                    @ Matrix.Rotation(math.radians(g["lean"][k]), 3, Vector(way)))
            shift = way * g["side"][k] + upv * g["rise"][k]
            give[k] = (np.array([list(r) for r in turn]), at, shift)
            extra[k] = (Matrix.Translation(inv @ Vector(shift) / size + pivot)
                        @ (inv @ turn @ inv.inverted()).to_4x4() @ Matrix.Translation(-pivot))

    def dipped(S, k):
        if give[k] is not None:
            R, at, shift = give[k]
            S = (S - at) @ R.T + at + shift
        if dips[k] is None:
            return S
        R, hinge = dips[k]
        return (S - hinge) @ R.T + hinge

    gy = np.arange(-yaw_max, yaw_max + 1e-6, BODY_STEP[0])
    gp = np.arange(p_lo, p_hi + 1e-6, BODY_STEP[1])
    Y, P = (a.ravel() for a in np.meshgrid(gy, gp, indexing="ij"))
    S_grid = _bilinear(np, table, ys, ps, Y, P)                      # (shoulders, C, 3)
    held = []                                                         # what each hand holds by
    for h in hands:
        aim = h["aim"]
        lo, hi = (float(v) for v in aim.get("pitch", (-20.0, 55.0)))
        pair = [names.index(b) for b in aim["pair"]] if aim.get("pair") else None
        held.append((np.array([list(t) for t in contacts(h)]), names.index(aim["shoulder"]), pair,
                     stick_of(rig, rig.pose.bones[h["bone"]], f'pose.bones["{h["bone"]}"]', h)[1].length,
                     arm_of(rig, aim)[1], aim, np.radians(np.arange(lo, hi + 1e-6, 5.0))))
    # where the hands are, as a turn from the body's front about its pivot
    centre = np.array(list(mw @ pivot))
    side = np.cross(upn, fwdn)                    # a turn about up by +90 degrees takes the front here
    share = float(ch.get("share", 0.35))
    Yr, Pr = np.radians(Y), np.radians(P)
    raw_yaw, raw_pitch = np.zeros(count), np.zeros(count)
    for k in range(count):
        mean = sum(t[k] for t, *_ in held) / len(held) - centre
        prefer = share * math.atan2(float(mean @ side), float(mean @ fwdn))
        cost = BODY_TURN_COST * (Yr - prefer) ** 2 + BODY_LEAN_COST * Pr ** 2
        for tips, s, pair, length, arm, aim, pitches in held:
            S = dipped(S_grid[s], k)
            if pair:
                left, right = dipped(S_grid[pair[0]], k), dipped(S_grid[pair[1]], k)
                M, front = (left + right) / 2, _front(np, left, right, upn, fwdn)
            else:
                M, front = S, np.tile(fwdn, (len(S), 1))
            cost = cost + _hold(np, tips[k], S, M, front, upn, pitches, length, arm, aim)[0].min(axis=1)
        best = int(cost.argmin())
        raw_yaw[k], raw_pitch[k] = Y[best], P[best]
    sigma = float(ch.get("smooth", 0.15)) * fps
    yaw = _smooth(np, raw_yaw, sigma)
    pitch = _smooth(np, _running_max(np, raw_pitch, int(round(sigma))), sigma)
    S_final = _bilinear(np, table, ys, ps, yaw, pitch)                # (shoulders, F, 3)
    for b, name in enumerate(names):
        store.solved[(rig.name, name)] = np.array([dipped(S_final[b, k][None, :], k)[0] for k in range(count)])
    cols = [[] for _ in range(nrot)]
    places = [[], [], []]
    if ch.get("loose"):
        rest_of(rig, f"{base}.location", lambda: [float(x) for x in chest.location])
    for k in range(count):
        local = chest_local(float(yaw[k]), float(pitch[k]), extra[k])
        for i in range(3):
            places[i].append(local.translation[i])
        rot = local.to_quaternion()
        vals = list(rot) if rot_prop == "rotation_quaternion" else list(rot.to_euler(chest.rotation_mode))
        for i in range(nrot):
            cols[i].append(vals[i])
    keys = keys_for(store, rig)
    for i in range(nrot):
        keys.put(f"{base}.{rot_prop}", i, cols[i])
    if ch.get("loose"):
        for i in range(3):
            keys.put(f"{base}.location", i, places[i])
    if dip:
        put_rotate({"object": rig.name, "bone": dip["bone"], "axis": dip.get("axis", "X"),
                    "degrees": dip["degrees"]}, store)
    say(f"body {rig.name}: turn {yaw.min():.0f}..{yaw.max():.0f} deg, lean {pitch.min():.0f}..{pitch.max():.0f} deg")


PUT = {"value": put_value, "rotate": put_rotate, "move": put_move, "reach": put_reach, "body": put_body,
       "shape": put_shape}


class Store(dict):
    """The keys of each object a motion moves (by its name), and what a channel works out for
    another: ``turns``, each part's rotate channels so far; ``shifts``, its move channels;
    ``solved``, where a body put each hand's shoulder (and pole), frame by frame; ``wrists``,
    the hands settle_wrists turns with their forearms."""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.turns = {}
        self.shifts = {}
        self.solved = {}
        self.wrists = []


def drop_track(obj):
    """ARC's NLA track off the object, its action with it."""
    ad = obj.animation_data
    old = ad.nla_tracks.get(TRACK) if ad is not None else None
    if old is None:
        return
    for strip in old.strips:
        if strip.action is not None and strip.action.users <= 1:
            bpy.data.actions.remove(strip.action)
    ad.nla_tracks.remove(old)


def put_rest_back(obj):
    """Everything ARC moved on ``obj`` as it was before (``ARC_rest``). A part kept as where it
    was in the world (a hand's matrix) goes back last, once the parts it hangs from are back:
    its own values are worked out from where they are."""
    rest = [(k, v) for k, v in json.loads(obj.get(REST_KEY, "{}")).items()
            if ":" not in k]                    # with a colon: a measure (the stick's reach), not a property
    for last in (False, True):
        if last:
            bpy.context.view_layer.update()
        for key, value in rest:
            owner_path, _, prop = key.rpartition(".")
            if (prop == "matrix") != last:
                continue
            try:
                owner = obj.path_resolve(owner_path) if owner_path else obj
                if prop == "matrix":
                    owner.matrix = obj.matrix_world.inverted() @ Matrix(value)
                elif prop.endswith("]"):
                    name, _, index = prop[:-1].partition("[")
                    getattr(owner, name)[int(index)] = value
                else:
                    setattr(owner, prop, value)
            except (ValueError, AttributeError, TypeError) as e:
                say(f"rest of {obj.name} {key}: not put back ({e})")


def _frames_of(ch):
    if ch["kind"] == "body":
        return len(ch["dip"]["degrees"]) if ch.get("dip") else len(ch["loose"]["rise"]) if ch.get("loose") else None
    if ch["kind"] == "move":
        return max(len(ch.get(k) or []) for k in ("side", "front", "rise"))
    return len(ch.get("values") or ch.get("degrees") or ch.get("lift") or [])


def _rig_only(rigs):
    """The meshes the rigs do not need switched off for the viewport (the scene is played only
    to read their bones): a function that switches them back."""
    keep = set()
    for rig in rigs:
        o = rig
        while o is not None:
            keep.add(o.name)
            o = o.parent
        for pb in rig.pose.bones:
            for c in pb.constraints:
                t = getattr(c, "target", None)
                while t is not None:
                    keep.add(t.name)
                    t = t.parent
    off = [o for o in bpy.data.objects if o.type == "MESH" and o.name not in keep and not o.hide_viewport]
    for o in off:
        o.hide_viewport = True

    def back():
        for o in off:
            o.hide_viewport = False
    return back


def settle_wrists(store, start, count):
    """Each hand with a ``wrist`` turned with its forearm as the IK puts it, frame by frame (the
    rig played with every other key in), as it is turned against it at rest; its stick then
    pointed as its reach wants by the least further bend, and the stroke's turn on top. Its
    rotation keys are worked out again (the motion's keys are written again after)."""
    if not store.wrists:
        return
    scene = bpy.context.scene
    keep = scene.frame_current
    cols = [[[] for _ in range(w["n"])] for w in store.wrists]
    last = [None] * len(store.wrists)
    bends = []
    back = _rig_only({w["rig"] for w in store.wrists})
    try:
        for k in range(count):
            check_stop()
            scene.frame_set(start + k)
            for i, w in enumerate(store.wrists):
                rig, pb = w["rig"], w["pb"]
                hold = (rig.matrix_world @ w["forearm"].matrix).to_3x3().normalized() @ w["rest"]
                if w["stick"] is not None and w["ways"][k] is not None:
                    have = hold @ w["stick"]
                    bends.append(math.degrees(have.angle(w["ways"][k])))
                    hold = have.rotation_difference(w["ways"][k]).to_matrix() @ hold
                world = (Matrix.Translation((rig.matrix_world @ pb.matrix).translation)
                         @ (w["turns"][k] @ hold).to_4x4() @ w["scale"])
                local = rig.convert_space(pose_bone=pb, matrix=rig.matrix_world.inverted() @ world,
                                          from_space="POSE", to_space="LOCAL")
                rot = local.to_quaternion()
                if w["prop"] == "rotation_quaternion":
                    if last[i] is not None and rot.dot(last[i]) < 0:    # the same turn, the nearer sign
                        rot.negate()
                else:
                    rot = rot.to_euler(pb.rotation_mode, last[i]) if last[i] is not None else rot.to_euler(pb.rotation_mode)
                last[i] = rot
                for j in range(w["n"]):
                    cols[i][j].append(rot[j])
    finally:
        back()
        scene.frame_set(keep)
    for w, c in zip(store.wrists, cols):
        keys = keys_for(store, w["rig"])
        for j in range(w["n"]):
            keys.put(f"{w['base']}.{w['prop']}", j, c[j])
    if bends:
        bends.sort()
        say(f"wrists: the sticks bend the paws {bends[len(bends) // 2]:.0f} (median) to {bends[-1]:.0f} deg "
            f"off the way they hold them at rest, before the strokes")


def apply_motion(motion):
    """Every channel keyed on its object, in an NLA track of ARC's own."""
    start, count = int(motion["start"]), int(motion["count"])
    channels = motion.get("channels", [])
    # what ARC moved goes back to rest first: the body and the sticks are measured there, and
    # what this motion no longer moves stays there. With no track of ARC's on it, the pose a
    # thing has is its rest (someone posed it again, or rebuilt the rig): ARC forgets the old one
    for obj in [*bpy.data.objects, *bpy.data.shape_keys]:
        ad = obj.animation_data
        if ad is not None and ad.nla_tracks.get(TRACK) is not None:
            drop_track(obj)
            put_rest_back(obj)
        elif REST_KEY in obj:
            del obj[REST_KEY]
            say(f"{obj.name}: no ARC track, its pose now is its rest")
    bpy.context.view_layer.update()
    store = Store(channels)
    bodies = [c for c in channels if c["kind"] == "body"]   # a body moves the shoulders the hands reach from
    for ch in bodies + [c for c in channels if c["kind"] != "body"]:
        n = _frames_of(ch)
        if n is not None and n != count:
            raise ValueError(f"channel on {ch.get('object')}/{ch.get('bone', '')}: {n} values for {count} frames")
        try:
            PUT[ch["kind"]](ch, store)
        except KeyError as e:
            if not ch.get("optional"):
                raise
            say(f"left out (not in the scene): {e.args[0]}")
    for keys in store.values():
        keys.write(start)
    if store.wrists:                            # the forearms are where the IK puts them now
        settle_wrists(store, start, count)
        for rig in {w["rig"].name: w["rig"] for w in store.wrists}.values():
            keys_for(store, rig).write(start)
    say(f"motion: {len(channels)} channels on {len(store)} objects, frames {start}..{start + count - 1}")


def put_song(motion, scene):
    """The song in the sequencer (frame 0 = its start) and ARC's markers on the timeline."""
    audio = motion.get("audio")
    if audio:
        se = scene.sequence_editor or scene.sequence_editor_create()
        strips = getattr(se, "strips", None)
        if strips is None:
            strips = se.sequences
        for s in [s for s in strips if s.name.startswith(TRACK)]:
            strips.remove(s)
        strips.new_sound(f"{TRACK} song", str(audio), 1, 0)
        scene.sync_mode = "AUDIO_SYNC"
    old = json.loads(scene.get(MARKERS_KEY, "[]"))
    for m in list(scene.timeline_markers):
        if [m.frame, m.name] in old:
            scene.timeline_markers.remove(m)
    made = []
    for frame, name in motion.get("markers", []):
        scene.timeline_markers.new(str(name), frame=int(frame))
        made.append([int(frame), str(name)])
    scene[MARKERS_KEY] = json.dumps(made)
    if "start" in motion:
        start, count = int(motion["start"]), int(motion["count"])
        scene.frame_start, scene.frame_end = start, start + count - 1


# ----------------------------------------------------------------------------- the screens' map

def flat_materials(screens):
    """Every material's surface swapped for the map's flat colour (screens) or a cut-out
    (the rest); returns what puts them back."""
    undo = []
    holdout = bpy.data.materials.new("ARC_holdout")
    holdout_tree = holdout.node_tree
    for n in list(holdout_tree.nodes):
        holdout_tree.nodes.remove(n)
    out = holdout_tree.nodes.new("ShaderNodeOutputMaterial")
    hold = holdout_tree.nodes.new("ShaderNodeHoldout")
    holdout_tree.links.new(hold.outputs[0], out.inputs["Surface"])
    for mat in list(bpy.data.materials):
        if mat is holdout or mat.node_tree is None:
            continue
        tree = mat.node_tree
        outs = [n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"]
        if not outs:
            continue
        made = []
        name = mat.name[len(SCREEN):] if mat.name.startswith(SCREEN) else None
        if name is not None and name in screens:
            coord = tree.nodes.new("ShaderNodeTexCoord")
            sep = tree.nodes.new("ShaderNodeSeparateXYZ")
            comb = tree.nodes.new("ShaderNodeCombineXYZ")
            emit = tree.nodes.new("ShaderNodeEmission")
            tree.links.new(coord.outputs["UV"], sep.inputs[0])
            tree.links.new(sep.outputs[0], comb.inputs[0])
            tree.links.new(sep.outputs[1], comb.inputs[1])
            comb.inputs[2].default_value = (screens.index(name) + 1) / ID_STEPS
            tree.links.new(comb.outputs[0], emit.inputs["Color"])
            emit.inputs["Strength"].default_value = 1.0
            source = emit.outputs[0]
            made = [coord, sep, comb, emit]
        else:
            h = tree.nodes.new("ShaderNodeHoldout")
            source = h.outputs[0]
            made = [h]
        links = []
        for o in outs:
            surf = o.inputs["Surface"]
            links.append((o, [l.from_socket for l in surf.links]))
            tree.links.new(source, surf)
            vol = o.inputs.get("Volume")
            if vol is not None and vol.links:
                links.append((o, None))
        undo.append((mat, made, links))
    bare = []                                   # meshes with no material: cut out too
    for obj in bpy.data.objects:
        if obj.type == "MESH" and len(obj.data.materials) == 0:
            obj.data.materials.append(holdout)
            bare.append(obj.data)

    def restore():
        for mat, made, links in undo:
            tree = mat.node_tree
            for o, froms in links:
                if froms is None:
                    continue
                surf = o.inputs["Surface"]
                for l in list(surf.links):
                    tree.links.remove(l)
                for s in froms:
                    tree.links.new(s, surf)
            for n in made:
                tree.nodes.remove(n)
        for mesh in bare:
            mesh.materials.pop()
        bpy.data.materials.remove(holdout)
    return restore


def map_settings(scene):
    """The render as the map needs it (no colour transform, 16 bit, one sample, no blur);
    returns what puts it back."""
    r, vs = scene.render, scene.view_settings
    kept = {"vt": vs.view_transform, "look": vs.look, "exp": vs.exposure, "gamma": vs.gamma,
            "transparent": r.film_transparent, "mode": r.image_settings.color_mode,
            "depth": r.image_settings.color_depth, "filter": r.filter_size,
            "samples": scene.eevee.taa_render_samples if hasattr(scene, "eevee") else None}
    vs.view_transform = "Raw"
    vs.look = "None"
    vs.exposure, vs.gamma = 0.0, 1.0
    r.film_transparent = True
    r.image_settings.color_mode = "RGBA"
    r.image_settings.color_depth = "16"
    try:
        r.filter_size = 0.0
    except Exception:
        pass
    if kept["samples"] is not None:
        scene.eevee.taa_render_samples = 1

    def restore():
        vs.view_transform, vs.look, vs.exposure, vs.gamma = kept["vt"], kept["look"], kept["exp"], kept["gamma"]
        r.film_transparent = kept["transparent"]
        r.image_settings.color_mode, r.image_settings.color_depth = kept["mode"], kept["depth"]
        r.filter_size = kept["filter"]
        if kept["samples"] is not None:
            scene.eevee.taa_render_samples = kept["samples"]
    return restore


DEPTH = 32.0                    # metres the blue of ``out_data`` spans
SURFACE = "ARC_surface"         # the render pass the materials say their gloss, metal and kind on


THIN = "arc_thin"


def paint_thin(obj, keys):
    """How thin the skin is (0..1) at each vertex: how far the shape ``keys`` move it."""
    import numpy as np
    blocks = obj.data.shape_keys.key_blocks
    n = len(obj.data.vertices)
    thin = np.zeros(n)
    for name in keys:
        if name in blocks:
            far = np.linalg.norm((_coords(blocks[name], n) - _coords(blocks[name].relative_key, n)).reshape(-1, 3), axis=1)
            thin = np.maximum(thin, far / max(far.max(), 1e-9))
    obj.data.attributes.new(THIN, "FLOAT", "POINT").data.foreach_set("value", thin.astype(np.float32))


def _coords(block, n):
    import numpy as np
    out = np.zeros(3 * n, np.float32)
    block.data.foreach_get("co", out)
    return out


def surface_passes(layer, surfaces):
    """``layer`` also renders its normals, its places and what its surfaces are (``SURFACE``, a
    colour: gloss, metal, kind / 8); returns what puts it back."""
    kept = {k: getattr(layer, k) for k in ("use_pass_normal", "use_pass_position")}
    for k in kept:
        setattr(layer, k, True)
    aov = layer.aovs.add()
    aov.name, aov.type = SURFACE, "COLOR"
    made, painted = [], []
    for mat in bpy.data.materials:
        if mat.node_tree is None:
            continue
        tree, say_ = mat.node_tree, surfaces.get(mat.name)
        node = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if say_ is None and node is None:
            continue                                                    # flat colours: ink, a drawn eye
        say_ = say_ or {}
        new = lambda kind: made.append((tree, tree.nodes.new(kind))) or made[-1][1]      # noqa: E731
        comb, out = new("ShaderNodeCombineXYZ"), new("ShaderNodeOutputAOV")
        out.aov_name = SURFACE
        tree.links.new(comb.outputs[0], out.inputs["Color"])
        for i, (key, socket) in enumerate((("gloss", "Roughness"), ("metal", "Metallic"))):
            if key in say_ or node is None:
                comb.inputs[i].default_value = float(say_.get(key, 0.0))
                continue
            source = node.inputs[socket]
            turn = new("ShaderNodeMath")                                # gloss = 1 - roughness
            turn.operation, turn.use_clamp = "MULTIPLY_ADD", True
            turn.inputs[1].default_value, turn.inputs[2].default_value = (-1.0, 1.0) if key == "gloss" else (1.0, 0.0)
            if source.links:
                tree.links.new(source.links[0].from_socket, turn.inputs[0])
            else:
                turn.inputs[0].default_value = source.default_value
            tree.links.new(turn.outputs[0], comb.inputs[i])
        comb.inputs[2].default_value = (2.0 if say_.get("skin") else 1.0) / 8.0
        if say_.get("skin") and say_.get("thin"):
            for obj in bpy.data.objects:
                if obj.type == "MESH" and mat.name in obj.data.materials and obj.data.shape_keys \
                        and THIN not in obj.data.attributes:
                    paint_thin(obj, say_["thin"])
                    painted.append(obj.data)
            thin, turn = new("ShaderNodeAttribute"), new("ShaderNodeMath")
            thin.attribute_name = THIN
            turn.operation, turn.use_clamp = "MULTIPLY_ADD", True
            turn.inputs[1].default_value, turn.inputs[2].default_value = 5.0 / 8.0, 2.0 / 8.0
            tree.links.new(thin.outputs["Fac"], turn.inputs[0])
            tree.links.new(turn.outputs[0], comb.inputs[2])

    def restore():
        for mesh in painted:
            mesh.attributes.remove(mesh.attributes[THIN])
        for tree, n in made:
            tree.nodes.remove(n)
        layer.aovs.remove(aov)
        for k, v in kept.items():
            setattr(layer, k, v)
    return restore


def pack_surfaces(exr, png, layer, camera, flip=False):
    """The passes of a multilayer ``exr`` packed into the 16-bit ``png`` of ``out_data``."""
    import numpy as np
    import OpenImageIO as oiio
    src = oiio.ImageInput.open(exr)
    want, found, i = {}, {}, 0
    while src.seek_subimage(i, 0):
        spec = src.spec()
        names = list(spec.channelnames)
        for key, tails in (("n", ("Normal.X", "Normal.Y", "Normal.Z")), ("p", ("Position.X", "Position.Y", "Position.Z")),
                           ("s", (SURFACE + ".R", SURFACE + ".G", SURFACE + ".B"))):
            at = [next((j for j, c in enumerate(names) if c.endswith(t) and (layer + ".") in c), None) for t in tails]
            if key not in found and None not in at:
                data = src.read_image(i, 0, 0, spec.nchannels, "float")
                found[key] = data[..., at]
        want[i] = names
        i += 1
    src.close()
    if len(found) < 3:
        raise RuntimeError(f"no surfaces in the render: {want}")
    n, p, s = found["n"], found["p"], np.clip(found["s"], 0.0, 1.0)
    m = np.array(camera.matrix_world)
    depth = np.clip((p - m[:3, 3]) @ -m[:3, 2] / DEPTH, 0.0, 1.0)
    there = np.abs(n).sum(-1)
    o = n / np.maximum(there, 1e-6)[..., None]
    over = (1.0 - np.abs(o[..., 1::-1])) * np.where(o[..., :2] >= 0, 1.0, -1.0)
    o = np.where(o[..., 2:] < 0, over, o[..., :2]) * 0.5 + 0.5
    step = lambda a, top: np.rint(np.clip(a, 0.0, 1.0) * top).astype(np.uint16)          # noqa: E731
    kind = np.minimum(np.rint(s[..., 2] * 8.0), 7).astype(np.uint16)
    out = np.stack([step(o[..., 0], 1023) * 64 + step(s[..., 0], 63),
                    step(o[..., 1], 1023) * 64 + step(s[..., 1], 7) * 8 + kind, step(depth, 65535)], -1)
    out[(there < 1e-4) | (kind == 0)] = 0
    if flip:
        out = out[::-1]
    write_png(png, np.ascontiguousarray(out), "uint16")


def write_png(path, pixels, kind):
    import OpenImageIO as oiio
    h, w, c = pixels.shape
    spec = oiio.ImageSpec(w, h, c, kind)
    spec.attribute("oiio:UnassociatedAlpha", 1)
    spec.attribute("png:compressionLevel", 6)
    dst = oiio.ImageOutput.create(str(path))
    if dst is None or not dst.open(str(path), spec) or not dst.write_image(pixels):
        raise RuntimeError(f"cannot write {path}")
    dst.close()


def upright(png):
    """Turn a picture upside down in place (a mirrored camera's comes out so)."""
    import numpy as np
    import OpenImageIO as oiio
    src = oiio.ImageInput.open(png, oiio.ImageSpec())
    config = oiio.ImageSpec()
    config.attribute("oiio:UnassociatedAlpha", 1)
    src.close()
    src = oiio.ImageInput.open(png, config)
    data = src.read_image("uint8")
    src.close()
    write_png(png, np.ascontiguousarray(data[::-1]), "uint8")


def render_with_surfaces(scene, frames, out, out_data, label, layer, mirror=False):
    """Each frame's picture and its surfaces, both from one render."""
    import mathutils
    t0, r = time.perf_counter(), scene.render
    camera, below = scene.camera, None
    if mirror:                                                          # a camera of its own: nothing animates it
        below = bpy.data.objects.new("ARC_mirror_camera", camera.data)
        scene.collection.objects.link(below)
    passes = Path(tempfile.mkdtemp(prefix="arc_surfaces_"))
    # the other view layers off, rather than ``layer=``: that one keeps the last frame's passes
    # beside the new ones, and a multilayer file with two of a name is not written
    used = {v.name: v.use for v in scene.view_layers}
    for v in scene.view_layers:
        v.use = v.name == layer.name
    try:
        for i, f in enumerate(frames):
            check_stop()
            scene.camera = camera
            scene.frame_set(f)
            if mirror:
                m = camera.matrix_world
                below.matrix_world = (mathutils.Matrix.Diagonal((1.0, 1.0, -1.0, 1.0)) @ m
                                      @ mathutils.Matrix.Diagonal((1.0, -1.0, 1.0, 1.0)))
                scene.camera = below
            bpy.ops.render.render(write_still=False)
            result, png = bpy.data.images["Render Result"], out.format(frame=f)
            exr = str(passes / f"{f}.exr")
            result.save_render(png, scene=scene)
            kept = (r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth)
            if hasattr(r.image_settings, "media_type"):                 # Blender 5: asked for first
                r.image_settings.media_type = "MULTI_LAYER_IMAGE"
            r.image_settings.file_format = "OPEN_EXR_MULTILAYER"
            r.image_settings.color_depth = "32"
            try:
                result.save_render(exr, scene=scene)
            finally:
                if hasattr(r.image_settings, "media_type"):
                    r.image_settings.media_type = "IMAGE"
                r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = kept
            pack_surfaces(exr, out_data.format(frame=f), layer.name, scene.camera, flip=mirror)
            Path(exr).unlink(missing_ok=True)
            if mirror:
                upright(png)
            say(f"{label} {f} {i + 1}/{len(frames)} {time.perf_counter() - t0:.1f}s")
    finally:
        scene.camera = camera
        if below is not None:
            bpy.data.objects.remove(below)
        for v in scene.view_layers:
            v.use = used[v.name]
        shutil.rmtree(passes, ignore_errors=True)


# ----------------------------------------------------------------------------- modes

def set_rate(scene, fps):
    scene.render.fps, scene.render.fps_base = int(round(fps)), 1.0


def perform(job, scene):
    set_rate(scene, job["fps"])
    motion = job.get("motion") or {}
    if motion.get("channels"):
        apply_motion(motion)
    put_song(motion, scene)
    if job.get("save", True):
        bpy.ops.wm.save_mainfile()
        say(f"saved {bpy.data.filepath}")


def render_frames(scene, frames, pattern, label, layer):
    """Each frame of ``layer`` (one view layer: a scene with several renders only the one asked)."""
    t0 = time.perf_counter()
    for i, f in enumerate(frames):
        check_stop()
        scene.frame_set(f)
        scene.render.filepath = pattern.format(frame=f)
        bpy.ops.render.render(write_still=True, layer=layer)
        say(f"{label} {f} {i + 1}/{len(frames)} {time.perf_counter() - t0:.1f}s")


def layer_collections(top):
    """Every layer collection from ``top`` down."""
    yield top
    for c in top.children:
        yield from layer_collections(c)


def frame_as_asked(job, scene, layer):
    """The collections ``hide`` names out of ``layer``, the camera's ``lens`` and ``shift``;
    returns what puts them back."""
    undo = []
    found = {c.name: c for c in layer_collections(layer.layer_collection)}
    for name in job.get("hide") or []:
        if name not in found:
            raise KeyError(f"no collection {name!r} in the scene to hide")
        undo.append((found[name], "exclude", found[name].exclude))
        found[name].exclude = True
    cam = scene.camera.data
    if job.get("lens"):
        undo.append((cam, "lens", cam.lens))
        cam.lens = float(job["lens"])
    if job.get("shift"):
        undo += [(cam, "shift_x", cam.shift_x), (cam, "shift_y", cam.shift_y)]
        cam.shift_x, cam.shift_y = (float(v) for v in job["shift"])

    def restore():
        for thing, name, value in reversed(undo):
            setattr(thing, name, value)
    return restore


def render(job, scene):
    set_rate(scene, job["fps"])
    motion = job.get("motion") or {}
    if motion.get("channels"):
        apply_motion(motion)
    if job.get("camera"):
        cam = bpy.data.objects.get(job["camera"])
        if cam is None or cam.type != "CAMERA":
            raise KeyError(f"no camera {job['camera']!r} in the scene")
        scene.camera = cam
    vl = job.get("view_layer") or bpy.context.view_layer.name
    if vl not in scene.view_layers:
        raise KeyError(f"no view layer {vl!r} in the scene")
    r = scene.render
    r.resolution_x, r.resolution_y = (int(v) for v in job["resolution"])
    r.resolution_percentage = 100
    r.film_transparent = bool(job.get("transparent", False))
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA" if r.film_transparent else "RGB"
    r.image_settings.color_depth = "8"
    if job.get("samples") and hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = int(job["samples"])
    frames = [int(f) for f in job["frames"]]
    restore = frame_as_asked(job, scene, scene.view_layers[vl])
    try:
        render_pictures(job, scene, frames, vl)
    finally:
        restore()


def render_pictures(job, scene, frames, vl):
    if job.get("out_data"):
        layer, r, m = scene.view_layers[vl], scene.render, job.get("mirror")
        back = surface_passes(layer, job.get("surfaces") or {})
        size, lines = (r.resolution_x, r.resolution_y), []
        try:
            if m:                                                       # first: a frame is done when its picture is
                r.resolution_x, r.resolution_y = (max(2, int(round(v * float(m.get("scale", 0.5))))) for v in size)
                for o in scene.objects:                                 # its drawn lines would not be seen
                    if o.type == "GREASEPENCIL" and not o.hide_render:
                        o.hide_render = True
                        lines.append(o)
                render_with_surfaces(scene, frames, m["out"], m["out_data"], "mirror", layer, mirror=True)
                r.resolution_x, r.resolution_y = size
                while lines:
                    lines.pop().hide_render = False
            render_with_surfaces(scene, frames, job["out"], job["out_data"], "frame", layer)
        finally:
            r.resolution_x, r.resolution_y = size
            for o in lines:
                o.hide_render = False
            back()
    elif job.get("out"):
        render_frames(scene, frames, job["out"], "frame", vl)
    if job.get("out_uv"):
        screens = list(job.get("screens") or [])
        missing = [s for s in screens if SCREEN + s not in bpy.data.materials]
        if missing:
            raise KeyError(f"no material {', '.join(SCREEN + s for s in missing)} in the scene")
        back_mats, back_render = flat_materials(screens), map_settings(scene)
        try:
            render_frames(scene, frames, job["out_uv"], "map", vl)
        finally:
            back_render()
            back_mats()


def inspect(job, scene):
    out = {"file": bpy.data.filepath, "fps": scene.render.fps / scene.render.fps_base,
           "engine": scene.render.engine, "camera": scene.camera.name if scene.camera else None,
           "resolution": [scene.render.resolution_x, scene.render.resolution_y],
           "cameras": [o.name for o in bpy.data.objects if o.type == "CAMERA"],
           "view_layers": [v.name for v in scene.view_layers],
           "rigs": {o.name: [b.name for b in o.pose.bones if not b.name.startswith(("ORG-", "MCH-", "DEF-"))]
                    for o in bpy.data.objects if o.type == "ARMATURE"},
           "arc": {o.name: list(o.matrix_world.translation) for o in bpy.data.objects
                   if o.name.startswith("ARC_")},
           "screens": sorted(m.name[len(SCREEN):] for m in bpy.data.materials if m.name.startswith(SCREEN))}
    Path(job["report"]).write_text(json.dumps(out, indent=1), encoding="utf-8")
    say(f"inspected -> {job['report']}")


def script(job, scene):
    """Run a Python file on the scene (``script``), then save a copy (``save_as``) if asked:
    what tests use to build a scene."""
    code = Path(job["script"]).read_text(encoding="utf-8")
    exec(compile(code, job["script"], "exec"), {"bpy": bpy, "__name__": "arc_script", "job": job, "say": say})
    if job.get("save_as"):
        bpy.ops.wm.save_as_mainfile(filepath=str(job["save_as"]))
        if _open["path"] is not None:              # a worker: what is open now is the copy
            _open.update(path=str(job["save_as"]), mtime=_mtime(job["save_as"]), settings=settings_of(scene))
        say(f"saved -> {job['save_as']}")


MODES = {"render": render, "perform": perform, "inspect": inspect, "script": script}

# The file a worker has open, as it was on disk, and the scene's settings as it opened: opening
# a file costs here what starting Blender does (~3 min), so a worker keeps it open and puts the
# scene back the way it came between jobs, opening it again only when it changed on disk.
_open = _STATE.open


def _mtime(path):
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return None


def settings_of(scene):
    r = scene.render
    return {"fps": (r.fps, r.fps_base), "size": (r.resolution_x, r.resolution_y, r.resolution_percentage),
            "transparent": r.film_transparent, "format": (r.image_settings.file_format,
                                                          r.image_settings.color_mode,
                                                          r.image_settings.color_depth),
            "camera": scene.camera.name if scene.camera else None,
            "layers": {v.name: v.use for v in scene.view_layers},
            "samples": scene.eevee.taa_render_samples if hasattr(scene, "eevee") else None,
            "frames": (scene.frame_start, scene.frame_end, scene.frame_current), "filepath": r.filepath}


def put_settings_back(scene, s):
    r = scene.render
    r.fps, r.fps_base = s["fps"]
    r.resolution_x, r.resolution_y, r.resolution_percentage = s["size"]
    r.film_transparent = s["transparent"]
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = s["format"]
    scene.camera = bpy.data.objects.get(s["camera"]) if s["camera"] else None
    for v in scene.view_layers:
        v.use = s["layers"].get(v.name, v.use)
    if s["samples"] is not None:
        scene.eevee.taa_render_samples = s["samples"]
    scene.frame_start, scene.frame_end = s["frames"][:2]
    scene.frame_set(s["frames"][2])
    r.filepath = s.get("filepath", r.filepath)


def run(job, keep_open=False):
    path = job.get("file")
    scene = bpy.context.scene
    if path and keep_open:
        fresh = (_open["path"] is None or Path(_open["path"]) != Path(path)
                 or _open["mtime"] != _mtime(path)
                 or job["mode"] == "perform")     # what is saved starts from the file as it is on disk
        if fresh:
            say(f"opening {path} (a few minutes here)")
            bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
            scene = bpy.context.scene
            _open.update(path=path, mtime=_mtime(path), settings=settings_of(scene))
        else:
            put_settings_back(scene, _open["settings"])
    elif path and Path(bpy.data.filepath or "") != Path(path):
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
        scene = bpy.context.scene
    say(f"ready: {bpy.data.filepath} ({job['mode']})")
    MODES[job["mode"]](job, scene)
    if path and keep_open and job["mode"] == "perform" and job.get("save", True):
        _open.update(mtime=_mtime(path), settings=settings_of(scene))   # what is open is what is saved
    say("done")


# ----------------------------------------------------------------------------- the worker

def serve(folder, idle):
    """Take jobs from ``folder`` until none has come for ``idle`` seconds.

    ``<id>.json`` is a job (written whole, then renamed in); taken, it becomes ``<id>.run``,
    its lines go to ``<id>.log`` and ``<id>.done`` says how it went ("ok" or the error).
    ``<id>.stop`` stops it between frames. ``alive.json`` beats every second; a ``quit``
    file ends the worker after the job it is on."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    alive = folder / "alive.json"
    last = time.time()
    say(f"worker up: {folder}")
    while time.time() - last < idle and not (folder / "quit").exists():
        beat_now(alive)
        jobs = sorted(folder.glob("*.json"))
        jobs = [j for j in jobs if j.name != "alive.json"]
        if not jobs:
            time.sleep(0.5)
            continue
        path = jobs[0]
        jid = path.stem
        running = path.with_suffix(".run")
        path.replace(running)
        _stop_file[0] = folder / f"{jid}.stop"
        result = "ok"
        with open(folder / f"{jid}.log", "a", encoding="utf-8") as log:
            _sink.append(log)
            try:
                job = json.loads(running.read_text(encoding="utf-8"))
                beat = _Beat(alive)
                beat.start()
                try:
                    _fresh().run(job, keep_open=True)
                finally:
                    beat.stop()
            except Exception as e:
                import traceback
                log.write(traceback.format_exc())
                result = f"failed: {type(e).__name__}: {e}"
                say(result)
            finally:
                _sink.remove(log)
        (folder / f"{jid}.done").write_text(result, encoding="utf-8")
        _stop_file[0] = None
        last = time.time()
    alive.unlink(missing_ok=True)
    say("worker down (idle)")


def beat_now(alive):
    """``alive.json`` with the time now, written whole (ARC never reads half of it)."""
    tmp = alive.with_name(f"alive.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"pid": os.getpid(), "beat": time.time()}), encoding="utf-8")
    os.replace(tmp, alive)


def _fresh():
    """This file loaded again: the job runs the bridge as it is on disk now."""
    import importlib.util
    path = globals().get("__file__") or sys.argv[sys.argv.index("--python") + 1]
    spec = importlib.util.spec_from_file_location(f"arc_bridge_{time.time_ns()}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Beat:
    """Keeps ``alive.json`` beating while a job runs (a render can take minutes)."""

    def __init__(self, alive):
        import threading
        self.alive, self._stop = alive, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(1.0):
            try:
                beat_now(self.alive)
            except OSError:
                pass

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not argv:
        raise SystemExit("arc_bridge: give the job file (or --serve <folder>) after --")
    if argv[0] == "--serve":
        idle = float(argv[argv.index("--idle") + 1]) if "--idle" in argv else 1800.0
        serve(argv[1], idle)
        return
    run(json.loads(Path(argv[0]).read_text(encoding="utf-8")))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:                    # a failed job exits non-zero for ARC to see it
        import traceback
        traceback.print_exc()
        say(f"failed: {e}")
        sys.stdout.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
