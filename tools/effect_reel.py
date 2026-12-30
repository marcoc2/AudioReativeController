"""A video that goes from effect to effect, a cut every few bars: each block a scene of its own, flown by its own camera.

    python tools/effect_reel.py scenes/uni_reel_test.yaml --size 1080x1920 --fps 60 --output render_output/uni/reel.mp4

The reel (YAML):

    song: input/uni/uni_mix.wav
    midi: input/uni/uni_arc.mid
    midi_offset: 0.019
    blocks:                                     # one after the other, no bar left out
      - bars: [55, 57]                          # the song's, inclusive
        scene: examples/uni_vocal_cathedral.yaml    # its generator is the effect; its meters are left out
        # layer: {source: ...}                  # or the effect itself, instead of a scene:
        name: ink embers                        # what its label calls it (without one: the scene's name)
        lead: 1                                 # bars it runs unseen before (what remembers the song needs them)
        set: {uniforms: {u_play: 0.5}}          # changes to the layer, merged in
        camera: {keys: [...]}                   # core/flight.py; from: is the block's first bar
        flat: {relief: 0.1}                     # a flat picture: the camera flies over it (core/video/flight.py)

Three more, for the whole reel (a block's ``plain: true`` leaves them out):

    follow: {lead: input/song/solo.wav}         # every camera is moved by a solo too (core/flight.py)
    conduct:                                    # who plays what: in every scene, a knob or a trigger with all of from:
      - {from: {track: drums (arc), notes: [36]}, to: {track: solo}}        # is this one instead
    over: [{source: shadertoy, file: ...}]      # layers over every effect (a block may have its own)

Every block is rendered into a piece of its own (``--work``), each by a process of its own, ``--jobs`` at a time; a piece already
there and made of the same block is kept, so changing one block renders one block. The pieces are joined as they are,
over the song. Every frame has its place on one clock that starts at the reel's first bar, so a cut falls on the
first frame of its bar. ``--labels`` writes on every block its number, name and bars, to talk about a draft
(``number_from: 31`` in the reel: its first block's number, so that two reels never share one). ``--stills N`` makes no video: N pictures of each block, a row a block, in one image.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def merged(base, change):
    """``change`` over ``base``, block by block; a null takes a key away."""
    if not isinstance(base, dict) or not isinstance(change, dict):
        return change
    out = dict(base)
    for k, v in change.items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = merged(out.get(k), v)
    return out


def conducted(spec, rules: list):
    """``spec`` with everything that has all of a rule's ``from`` in it replaced by its ``to`` (the first rule that fits)."""
    if isinstance(spec, dict):
        for rule in rules:
            if all(k in spec and spec[k] == v for k, v in rule["from"].items()):
                return rule["to"]
        return {k: conducted(v, rules) for k, v in spec.items()}
    return [conducted(v, rules) for v in spec] if isinstance(spec, list) else spec


def scene_of(block: dict, reel: dict = None) -> dict:
    whole = {} if block.get("plain") else reel or {}
    if "layer" in block:
        scene = {"video": {"layers": [dict(block["layer"])]}}
    else:
        scene = yaml.safe_load((ROOT / block["scene"]).read_text(encoding="utf-8"))
    layers = [l for l in scene["video"]["layers"] if l.get("source") != "meters"]
    layers = conducted(layers, whole.get("conduct") or [])
    k = next(i for i, l in enumerate(layers) if l.get("source") not in ("footage", "clips", "blender"))     # the effect, not what it shows
    layers[k] = merged(layers[k], block.get("set") or {})
    if block.get("below"):                      # changes to what it shows
        layers[k - 1] = merged(layers[k - 1], block["below"])
    if block.get("camera"):
        camera = {"from": block["bars"][0], **({"follow": whole["follow"]} if whole.get("follow") else {}), **block["camera"]}
        if "flat" in block:
            layers[k] = {"source": "flight", "layer": layers[k], "camera": camera, **(block["flat"] or {})}
        else:
            layers[k]["camera"] = camera
    scene["video"]["layers"] = layers + list(block.get("over", whole.get("over")) or [])
    return scene


def name_of(block: dict) -> str:
    layer = block.get("layer") or {}
    return Path(block.get("scene") or layer.get("file") or layer.get("source", "layer")).stem


def labels_of(reel: dict, places: list) -> list:
    """(number, "name", "bars a-b", first frame, last frame) of every block, as ``--labels`` writes them."""
    song = Path(reel["song"]).parent.name
    out = []
    for i, (block, (first, count)) in enumerate(zip(reel["blocks"], places)):
        name = block.get("name") or name_of(block).removeprefix(song + "_").removeprefix("reel_").removesuffix("_arc").replace("_", " ")
        out.append((int(reel.get("number_from", 1)) + i, name, "bars %d-%d" % tuple(block["bars"]), first, first + count - 1))
    return out


def label_filter(labels: list, height: int) -> str:
    """The ffmpeg filters that write them: a big number at the top left, the name and the bars beside it."""
    font = "fontfile='C\\:/Windows/Fonts/arialbd.ttf'" if sys.platform == "win32" else "font=Sans"
    big, small = round(height / 13), round(height / 38)
    box = f"fontcolor=white:box=1:boxcolor=black@0.65:boxborderw={round(height / 110)}"
    out = []
    for number, name, bars, a, b in labels:
        when, x = f"enable='between(n,{a},{b})'", round(height * (0.055 + 0.043 * len(str(number))))
        out += [f"drawtext={font}:text='{number}':fontsize={big}:x={round(height / 48)}:y={round(height / 32)}:{box}:{when}",
                f"drawtext={font}:text='{name}':fontsize={small}:x={x}:y={round(height / 32)}:{box}:{when}",
                f"drawtext={font}:text='{bars}':fontsize={small}:x={x}:y={round(height * 0.073)}:{box}:{when}"]
    return ",\n".join(out)


def check(reel: dict) -> list:
    blocks = reel.get("blocks") or []
    if not blocks:
        raise SystemExit("the reel has no blocks:")
    for a, b in zip(blocks, blocks[1:]):
        if b["bars"][0] != a["bars"][1] + 1:
            raise SystemExit(f"bars {a['bars']} are followed by {b['bars']}: a block starts on the bar after the last one")
    return blocks


def frames_of(blocks: list, grid, fps: float) -> tuple:
    """(the reel's first second, [(first frame, how many)] of the blocks) on the reel's own clock."""
    start = grid.bar_start(blocks[0]["bars"][0] - 1)
    edge = lambda bar: math.ceil((grid.bar_start(bar) - start) * fps - 1e-6)                    # noqa: E731
    return start, [(edge(b["bars"][0] - 1), edge(b["bars"][1]) - edge(b["bars"][0] - 1)) for b in blocks]


def grid_of(reel: dict, fps: float):
    from clip_generator import build_parser, read_song_midi
    args = build_parser().parse_args(["--file", reel["song"], "--midi", reel["midi"], "--midi-offset", str(reel.get("midi_offset", 0.0)), "--fps", str(fps)])
    return read_song_midi(args, fps)[0]


def one(reel: dict, i: int, size: str, fps: int, out: Path, stills: int) -> None:
    """Render block ``i`` (in a process of its own)."""
    import numpy as np
    from clip_generator import build_parser, prepare
    blocks = check(reel)
    grid = grid_of(reel, fps)
    start, places = frames_of(blocks, grid, fps)
    (first, count), block = places[i], blocks[i]
    lead = int(round(float(block.get("lead", 0.25)) * grid.bar_duration * fps))
    lead = min(lead, int((start + first / fps) * fps) - 1)
    scene = out.with_suffix(".yaml")
    scene.write_text(yaml.safe_dump(scene_of(block, reel), allow_unicode=True), encoding="utf-8")
    t0 = start + (first - lead) / fps
    r = prepare(build_parser().parse_args(["--file", reel["song"], "--midi", reel["midi"], "--midi-offset", str(reel.get("midi_offset", 0.0)),
                                           "--scene", str(scene), "--start-time", repr(t0), "--resolution", size, "--fps", str(fps),
                                           "--bars", str(math.ceil(lead / fps / grid.bar_duration) + block["bars"][1] - block["bars"][0] + 1)]))
    wanted = {lead + round(k * (count - 1) / max(stills - 1, 1)) for k in range(stills)}
    enc = None if stills else subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out.with_suffix(".part.mp4"))], stdin=subprocess.PIPE)
    shown = []
    for n in range(lead + count):
        if stills and n not in wanted and n % 5:             # the song goes by in steps: enough for what remembers it
            continue
        frame = r.stack.frame_at(t0 + n / fps)
        if n < lead or (stills and n not in wanted):
            continue
        if stills:
            shown.append(np.array(frame))
        else:
            enc.stdin.write(frame.tobytes())
    if stills:
        np.save(out.with_suffix(".npy"), np.hstack(shown))
        return
    enc.stdin.close()
    if enc.wait():
        raise SystemExit(f"block {i + 1}: the encoder failed")
    out.with_suffix(".part.mp4").replace(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reel")
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--output", required=True)
    ap.add_argument("--work", default=None, help="where the pieces go (default: beside the output, .reel_<name>)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--stills", type=int, default=0)
    ap.add_argument("--only", default=None, help="blocks, from 1, commas between them (the others must be there already; stills: only these)")
    ap.add_argument("--labels", action="store_true", help="write each block's number, name and bars on it")
    ap.add_argument("--block", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--piece", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    reel = yaml.safe_load(Path(a.reel).read_text(encoding="utf-8"))
    if a.block is not None:
        return one(reel, a.block, a.size, a.fps, Path(a.piece), a.stills)
    blocks, out = check(reel), Path(a.output)
    work = Path(a.work) if a.work else out.parent / f".reel_{out.stem}"
    work.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    only = {int(x) - 1 for x in a.only.split(",")} if a.only else set(range(len(blocks)))

    def piece(i: int) -> Path:
        made_of = json.dumps([scene_of(blocks[i], reel), blocks[0]["bars"][0], blocks[i]["bars"], blocks[i].get("lead"), reel["song"], reel["midi"],
                              reel.get("midi_offset"), a.size, a.fps, a.stills], sort_keys=True, default=str)
        return work / f"{i + 1:02d}_{name_of(blocks[i])}_{hashlib.sha1(made_of.encode()).hexdigest()[:8]}.mp4"

    def render(i: int) -> str:
        p = piece(i)
        if i not in only or (not a.stills and p.exists()):
            return f"{p.name}: kept"
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), a.reel, "--size", a.size, "--fps", str(a.fps), "--output", a.output,
                               "--stills", str(a.stills), "--block", str(i), "--piece", str(p)], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
        if done.returncode:
            raise SystemExit(f"block {i + 1} ({name_of(blocks[i])}) failed:\n{done.stderr[-3000:]}")
        return f"{p.name}: made"

    with ThreadPoolExecutor(max(1, a.jobs)) as pool:
        for line in pool.map(render, range(len(blocks))):
            print(line, flush=True)
    if a.stills:
        import numpy as np
        from PIL import Image
        rows = [np.load(piece(i).with_suffix(".npy")) for i in sorted(only)]
        Image.fromarray(np.vstack(rows)).save(out)
        return
    start, places = frames_of(blocks, grid_of(reel, a.fps), a.fps)
    missing = [piece(i).name for i in range(len(blocks)) if not piece(i).exists()]
    if missing:
        raise SystemExit(f"not made yet: {missing}")
    listed = work / f"{out.stem}_pieces.txt"
    listed.write_text("".join(f"file '{piece(i).resolve().as_posix()}'\n" for i in range(len(blocks))), encoding="utf-8")
    seconds = (places[-1][0] + places[-1][1]) / a.fps
    video = ["-c:v", "copy"]
    if a.labels:
        script = work / f"{out.stem}_labels.txt"
        script.write_text(label_filter(labels_of(reel, places), int(a.size.split("x")[1])), encoding="utf-8")
        video = ["-filter_script:v", str(script), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"]
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listed), "-ss", repr(start), "-t", repr(seconds), "-i", reel["song"],
                    "-map", "0:v", "-map", "1:a", *video, "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(out)], check=True)
    print(f"{out}: {len(blocks)} blocks, {places[-1][0] + places[-1][1]} frames, {seconds:.2f} s from {start:.3f} s")


if __name__ == "__main__":
    main()
