"""ARC drives a Blender scene: the music moves it, Blender renders it, ARC composes it.

- ``run``: runs jobs in Blender (a worker that stays up, or one process a job), with what
  tools/blender/arc_bridge.py does inside it;
- ``motion``: what moves, frame by frame, from the music (any knob, the performers, the
  song's markers), as the bridge takes it;
- ``drummer`` / ``guitarist``: the performers: MIDI notes or audio hits as strokes of the
  limbs that play them;
- core/video/blender_layer.py: the ``source: blender`` layer that shows the renders.

The plan and the names a scene has to carry for ARC to find its parts: docs/BLENDER_PLAN.md.
"""
