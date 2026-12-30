"""A generator's flat picture as a wall the camera flies over.

    - source: flight
      layer: {source: shadertoy, file: shaders/shadertoy/comb_marbling_arc, uniforms: {...}}
      camera: {from: 107, keys: [...]}     # core/flight.py: the picture lies in the plane z = 0, its middle at 0, 0
                                           # and its edges at -1 and 1 (the short way); z is the height over it
      shape: frame       # the picture's: as the video's, or square
      size: 1.25         # how finely it is drawn: its short side, in the video's
      relief: 0.12       # how far what is bright stands out of the wall
      blur: 0.10         # how far out of focus it goes away from where the camera looks

Past its edges the picture goes on mirrored, darker with the distance.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from core.flight import Flight


class FlightLayer:
    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float = 30,
                 features_at=None, onset_loader=None, grid=None):
        from core.video.layers import build_compositor
        if not isinstance(spec.get("layer"), dict):
            raise ValueError("flight: needs a layer: (the generator whose picture it flies over)")
        if not spec.get("camera"):
            raise ValueError("flight: needs a camera: (core/flight.py)")
        shape = spec.get("shape", "frame")
        if shape not in ("square", "frame"):
            raise ValueError(f"flight: shape {shape!r} (use square, frame)")
        self.flight = Flight(spec["camera"], grid)
        self.relief, self.blur = max(0.0, float(spec.get("relief", 0.12))), max(0.0, float(spec.get("blur", 0.10)))
        short, size = min(width, height), max(0.25, float(spec.get("size", 1.25)))
        even = lambda x: max(2, int(round(x * size / 2.0)) * 2)                          # noqa: E731
        self.w, self.h = (even(short), even(short)) if shape == "square" else (even(width), even(height))
        self.W, self.H = int(width), int(height)
        self.inner = build_compositor(None, {"layers": [spec["layer"]]}, notes, self.w, self.h, onset_loader=onset_loader,
                                      fps=fps, features_at=features_at, grid=grid)
        import moderngl
        from core.gpu import context
        from core.mural import MURAL_FS
        self._mgl, self.ctx = moderngl, context()
        with self.ctx:
            quad = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
            self._prog = self.ctx.program(vertex_shader="#version 330\nin vec2 in_pos; out vec2 v_uv;\nvoid main() { v_uv = in_pos * 0.5 + 0.5; gl_Position = vec4(in_pos, 0.0, 1.0); }",
                                          fragment_shader=MURAL_FS)
            self._vao = self.ctx.vertex_array(self._prog, [(quad, "2f", "in_pos")])
            self._pic = self.ctx.texture((self.w, self.h), 3, alignment=1)
            self._pic.repeat_x = self._pic.repeat_y = False
            self._pic.filter, self._pic.anisotropy = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR), 16.0
            self._low = max(8, self.w // 4), max(8, self.h // 4)
            self._high = self.ctx.texture(self._low, 1, dtype="f4")
            self._high.repeat_x = self._high.repeat_y = False
            tall = self.ctx.texture((self.W * 2, self.H * 2), 3)
            tall.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._big, self._big_fbo = tall, self.ctx.framebuffer([tall])

    def frame_at(self, t: float) -> np.ndarray:
        import cv2
        picture = np.ascontiguousarray(self.inner.frame_at(t)[::-1])
        bright = cv2.resize(picture, self._low, interpolation=cv2.INTER_AREA).max(axis=2).astype(np.float32) / 255.0
        high = self.relief * cv2.GaussianBlur(bright, (0, 0), max(self._low) / 160.0)
        view = self.flight(t)
        view = view._replace(eye=(view.eye[0], view.eye[1], max(view.eye[2], self.relief + 0.05)))
        right, up, ahead = view.axes()
        short = min(self.w, self.h)
        with self.ctx:
            self._pic.write(picture.tobytes())
            self._pic.build_mipmaps()
            self._high.write(np.ascontiguousarray(high).tobytes())
            self._pic.use(1)
            self._high.use(2)
            for name, v in dict(u_pic=1, u_relief=2, u_eye=tuple(view.eye), u_right=tuple(right), u_up=tuple(up), u_ahead=tuple(ahead),
                                u_lens=view.lens, u_mid=(0.0, 0.0), u_span=(2.0 * self.w / short, 2.0 * self.h / short), u_tall=self.relief,
                                u_deep=-0.01, u_blur=self.blur, u_frame=self.W / self.H, u_mirror=1.0).items():
                self._prog[name].value = v
            self._big_fbo.use()
            self._vao.render(self._mgl.TRIANGLE_STRIP)
            data = self._big_fbo.read(components=3, alignment=1)
        big = np.frombuffer(data, np.uint8).reshape(self.H * 2, self.W * 2, 3)
        return np.ascontiguousarray(cv2.resize(big, (self.W, self.H), interpolation=cv2.INTER_AREA)[::-1])
