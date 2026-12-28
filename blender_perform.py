#!/usr/bin/env python3
"""Write a scene's Blender performance into its .blend: open it in Blender and see it play.

Takes clip_generator.py's arguments: the song, the MIDI, the scene, ``--fps``, and
``--start-time`` / ``--bars`` for the stretch (``--bars 0``, the default here: the whole
song). Every ``source: blender`` layer of the scene (in its lanes too) gets, in its .blend:

- the motion, in an NLA track "ARC" on each thing it moves (the animation made by hand stays
  on top of it, and a second run replaces only ARC's track);
- the song in the sequencer, Blender frame 0 at its start (Blender frame k = song second k / fps);
- the bars, and with ``markers: {score: ...}`` the sections and chords, as timeline markers.

Close the .blend in Blender first (or File > Revert after): Blender saving over it would
lose the performance.

  python blender_perform.py --file input/me_diz/me_diz_01_10_2026.wav \\
      --midi input/me_diz/me_diz_ep.mid --midi-offset -4.007 \\
      --scene examples/me_diz_capivaras.yaml --fps 30 --start-time 35.993 --bars 8
"""
import subprocess

import yaml

from clip_generator import build_parser, read_song_midi, span_of_bars


def blender_layers(layers):
    for spec in layers or []:
        if not isinstance(spec, dict):
            continue
        if spec.get("source") == "blender" and spec.get("enabled", True) is not False:
            yield spec
        if spec.get("source") == "group":
            yield from blender_layers(spec.get("layers"))


def main():
    ap = build_parser()
    ap.description = "Write a scene's Blender performance into its .blend"
    ap.set_defaults(bars=0)
    ap.add_argument("--own-blender", action="store_true",
                    help="Run Blender for this alone instead of the worker that stays up")
    args = ap.parse_args()
    fps = args.fps
    grid, notes = read_song_midi(args, fps)
    with open(args.scene, "r", encoding="utf-8") as f:
        scene = yaml.safe_load(f) or {}
    specs = list(blender_layers((scene.get("video") or {}).get("layers")))
    if not specs:
        raise SystemExit(f"{args.scene}: no source: blender layer")

    start_sec = args.start_time if args.start_time > 0 else max(0.0, float(grid.start_offset or 0.0))
    if args.bars > 0:
        total = span_of_bars(grid, start_sec, args.bars, fps)
    else:
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", str(args.file)], capture_output=True, text=True, check=True)
        total = float(probe.stdout.strip()) - start_sec
    start, count = int(round(start_sec * fps)), int(round(total * fps))

    features_at = None
    if any(s.get("drive") for s in specs):
        from core.feature_extractor import AudioFeatureExtractor
        extractor = AudioFeatureExtractor(args.file, fps=fps, skip_separation=not args.stems)
        features_at = lambda t: extractor.get_features_at_time(t, apply_gate=False)

    from core.video.blender_layer import perform
    for spec in specs:
        print(f"performing {spec['file']}: frames {start}..{start + count - 1} ({total:.1f} s)")
        for line in perform(spec, notes, fps, start, count, grid, features_at=features_at,
                            audio=str(args.file), worker=not args.own_blender):
            print(" ", line)


if __name__ == "__main__":
    main()
