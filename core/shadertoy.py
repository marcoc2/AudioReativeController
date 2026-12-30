"""Shadertoy — run a shader written for shadertoy.com on the GPU, as it is. GPU.

A Shadertoy shader is a ``mainImage(out vec4 fragColor, in vec2 fragCoord)`` that
reads Shadertoy's inputs; this wraps it in a full-screen pass (``core/shader_pass``)
and feeds them:

    iResolution     the size rendered (supersampled), z = 1
    iTime           the shader's clock: the layer can run it faster or slower with the
                    music (it need not be the song's time)
    iTimeDelta, iFrame, iFrameRate, iDate (a fixed date: same film every render),
    iSampleRate, iMouse (never pressed)
    iChannel0..3    2D textures, each one of:
                        "frame"      the picture given to ``render`` (the clip below)
                        "previous"   this shader's own last output
                        "buffer_a".."buffer_d"   a buffer pass (see below)
                        "sound"      the music, as Shadertoy's sound input: a 512 x 2 texture, row 0
                                     the spectrum (0 .. 11 kHz, 0..1), row 1 the waveform (0.5 = silence);
                                     ``sound_texture`` builds it from the audio features
                        an image     (uint8 H x W x 3), fixed
                    uploaded bottom row first as Shadertoy does; iChannelResolution their sizes

plus any ``float`` uniforms of one's own (``extra``), declared for the shader when it
does not declare them itself, so music can drive knobs the shader exposes.

Passes: as on Shadertoy, ``Buffer A..D`` run first, in that order, each into a float
texture as big as the picture (RGBA 32-bit, all four channels kept, negative values
too), then ``Image``. A buffer read as ``"buffer_a mipmap"`` (Shadertoy's mipmap filter
on that channel) gets its mipmaps built after each frame, for ``textureLod`` blurs. A pass reading a buffer that has already run this frame gets
this frame's; reading itself, or one that runs later, it gets the last frame's (so a
buffer can feed back into itself). ``Common`` code is put above every pass. Cube maps,
video and keyboard inputs are not supported.

Files live in ``shaders/shadertoy/`` (see its README): one ``.glsl`` for a one-pass
shader, or a folder with ``image.glsl``, ``buffer_a.glsl`` .. and ``common.glsl``. Each
file starts with ``// key: value`` lines (url, author, license, and ``iChannel0: ...``
for what its channels read); ``load(path)`` reads a file or a folder.

Code several of our shaders share lives in ``shaders/lib/``: a line ``#include "opart.glsl"``
is replaced by that file (each file once a pass).
"""
from __future__ import annotations

import re
import time as _time
from pathlib import Path

import numpy as np

from core.shader_pass import ShaderPass

BUFFERS = ("a", "b", "c", "d")
LIB = Path(__file__).resolve().parents[1] / "shaders" / "lib"
CHANNELS = 4

_HEADER = """#version 330
in vec2 v_uv; out vec4 f_color;
uniform vec3 iResolution;
uniform float iTime, iTimeDelta, iFrameRate, iSampleRate;
uniform int iFrame;
uniform vec4 iMouse, iDate;
uniform vec3 iChannelResolution[4];
uniform float iChannelTime[4];
uniform sampler2D iChannel0, iChannel1, iChannel2, iChannel3;
"""

_IMAGE_MAIN = """
void main(){
    vec4 c = vec4(0.0, 0.0, 0.0, 1.0);
    mainImage(c, gl_FragCoord.xy);
    f_color = vec4(c.rgb, 1.0);
}
"""

_BUFFER_MAIN = """
void main(){
    vec4 c = vec4(0.0);
    mainImage(c, gl_FragCoord.xy);
    f_color = c;
}
"""

_META = re.compile(r"^\s*//\s*([A-Za-z_][A-Za-z0-9_-]*)\s*:\s*(.+?)\s*$")


def _header(text: str) -> dict:
    meta = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        m = _META.match(line)
        if not m:
            break
        meta[m.group(1).lower()] = m.group(2)
    return meta


def _channels_of(meta: dict) -> dict:
    """{0: "buffer_a", ...} from ``// iChannel0: buffer_a`` header lines (a second word, ``mipmap``,
    is kept: ``"buffer_a mipmap"``)."""
    out = {}
    for i in range(CHANNELS):
        v = meta.get(f"ichannel{i}")
        if v:
            words = v.lower().split()
            out[i] = " ".join(words[:2]) if len(words) > 1 and words[1] == "mipmap" else words[0]
    return out


_INCLUDE = re.compile(r'^[ \t]*#include[ \t]+"([^"\n]+)"[^\n]*$', re.M)


def _included(text: str, seen: set | None = None) -> str:
    """``text`` with its ``#include "name"`` lines replaced by ``shaders/lib/name``, each once."""
    seen = set() if seen is None else seen

    def put(m):
        name = m.group(1)
        if name in seen:
            return ""
        seen.add(name)
        f = LIB / name
        if not f.is_file():
            raise ValueError(f"shadertoy: #include {name!r}: no such file in {LIB}")
        return _included(f.read_text(encoding="utf-8"), seen)
    return _INCLUDE.sub(put, text)


def load(path) -> dict:
    """A shader file or folder: {"image": code, "a".."d": code, "common": code, "meta": header of
    the image, "channels": {pass: {i: source}} from the headers}."""
    path = Path(path)
    if path.is_dir():
        files = {"image": path / "image.glsl", "common": path / "common.glsl",
                 **{b: path / f"buffer_{b}.glsl" for b in BUFFERS}}
        if not files["image"].exists():
            raise ValueError(f"shadertoy: {path} has no image.glsl")
    else:
        files = {"image": path}
    out = {"channels": {}}
    for name, f in files.items():
        if not f.exists():
            continue
        text = _included(f.read_text(encoding="utf-8"))
        out[name] = text
        if name != "common":
            out["channels"][name] = _channels_of(_header(text))
    out["meta"] = _header(out["image"])
    return out


_UNIFORM = re.compile(r"^\s*uniform\s+float\s+([^;]+);", re.M)
_ABOUT = re.compile(r"^\s*//(\s+)(u_\w+(?:\s*,\s*u_\w+)*)\s{2,}(\S.*)$")


def uniforms_of(path) -> list:
    """The knobs a shader offers a scene: one ``{name, default, about}`` per ``uniform float u_*``
    (the image pass, its common code and buffers), in the order declared. ``about`` comes from the
    header's notes: an indented ``u_x   what it does`` line (and the lines under it indented
    deeper), else the notes sentence that names it. A camera's own (a shader with ``u_flown``) are left out, unless the
    header tells what they do: the layer's ``camera:`` block sets them."""
    from core.flight import UNIFORMS
    src = load(path)
    code = "\n".join(src[k] for k in ("common", "image", *BUFFERS) if k in src)
    out, seen, camera = [], set(), {"u_flown", *UNIFORMS} if "u_flown" in code else set()
    for m in _UNIFORM.finditer(code):
        for part in m.group(1).split(","):
            name, _, default = part.partition("=")
            name = name.strip()
            if not name.startswith("u_") or name in seen:
                continue
            seen.add(name)
            try:
                value = float(default) if default.strip() else 0.0
            except ValueError:
                value = 0.0
            out.append({"name": name, "default": value, "about": ""})
    lines = src["image"].splitlines()
    head = []
    for line in lines:
        if not line.strip() or not line.lstrip().startswith("//"):
            if head:
                break
            continue
        head.append(line)
    about: dict = {}
    for i, line in enumerate(head):
        m = _ABOUT.match(line)
        if not m:
            continue
        text = [m.group(3).strip()]
        col = len(line) - len(m.group(3))            # where the description starts
        for nxt in head[i + 1:]:                     # lines indented as deep go on with it
            body = nxt.split("//", 1)[1]
            if _ABOUT.match(nxt) or not body.strip() or len(nxt) - len(body.lstrip()) < col:
                break
            text.append(body.strip())
        for name in re.split(r"\s*,\s*", m.group(2)):
            about.setdefault(name, " ".join(text))
    notes = " ".join(l.lstrip()[2:].strip() for l in head)
    notes = re.sub(r"^.*?notes:\s*", "", notes)
    for u in out:
        if u["name"] in about:
            u["about"] = about[u["name"]]
        else:
            hit = re.search(rf"[^.;·]*\b{re.escape(u['name'])}\b[^.;·]*", notes)
            u["about"] = hit.group(0).strip() if hit else ""
    return [u for u in out if u["name"] not in camera or u["about"]]


def wrap(code: str, extra=(), common: str = "", buffer: bool = False) -> str:
    """The fragment shader for one pass: Shadertoy's inputs declared above it, a ``main`` below."""
    if "mainImage" not in code:
        raise ValueError("shadertoy: no mainImage() in the shader")
    strip = lambda s: "\n".join(line for line in s.splitlines() if not line.lstrip().startswith("#version"))
    body = strip(common) + "\n" + strip(code) if common else strip(code)
    own = "".join(f"uniform float {name};\n" for name in extra
                  if not re.search(rf"\buniform\s+\w+\s+[^;]*\b{re.escape(name)}\b", body))   # also in a, b, c lists
    return _HEADER + own + "#line 1\n" + body + (_BUFFER_MAIN if buffer else _IMAGE_MAIN)


SOUND_BINS = 512
SOUND_TOP_HZ = 11025.0          # Shadertoy's sound input: 512 bins of a 2048-point FFT at 44.1 kHz


def sound_texture(spectrum, nyquist: float, wave=None) -> np.ndarray:
    """Shadertoy's sound input from a spectrum (0..1, bins spread 0 .. ``nyquist`` Hz) and a
    waveform (-1..1): uint8, 2 x 512, the waveform on top (row 1 once uploaded) and the spectrum
    below it (row 0, where ``texture(iChannel0, vec2(x, 0.0))`` reads it)."""
    out = np.full((2, SOUND_BINS), 128, np.uint8)
    spec = np.asarray(spectrum if spectrum is not None else [], dtype=np.float32).ravel()
    if len(spec) > 1 and nyquist > 0:
        hz = (np.arange(SOUND_BINS) + 0.5) * SOUND_TOP_HZ / SOUND_BINS
        out[1] = (np.clip(np.interp(hz / nyquist * (len(spec) - 1), np.arange(len(spec)), spec), 0, 1)
                  * 255).astype(np.uint8)
    else:
        out[1] = 0
    w = np.asarray(wave if wave is not None else [], dtype=np.float32).ravel()[:SOUND_BINS]
    if len(w):
        out[0, :len(w)] = (np.clip(w * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)
    return out


def _set(prog, values: dict) -> None:
    for name, value in values.items():
        if name in prog:
            prog[name].value = value


class Shadertoy:
    CHANNELS = CHANNELS

    def __init__(self, image: str, width: int, height: int, supersample: int = 1, extra=(),
                 buffers=None, common: str = "", channels=None):
        """``image`` the Image pass; ``buffers`` {"a": code, ...}; ``channels`` {"image" | "a".. :
        {0..3: "frame" | "previous" | "buffer_a".. | uint8 image}}."""
        self.W, self.H = int(width), int(height)
        self.extra = tuple(extra)
        self.buffers = {b: code for b, code in (buffers or {}).items() if code}
        for b in self.buffers:
            if b not in BUFFERS:
                raise ValueError(f"shadertoy: unknown buffer {b!r} (use one of {BUFFERS})")
        self.channels = {k: dict(v) for k, v in (channels or {}).items()}
        self._mip = set()                    # buffers some pass reads with the mipmap filter
        for chans in self.channels.values():
            for i, src in list(chans.items()):
                if isinstance(src, str) and src.endswith(" mipmap"):
                    chans[i] = src[:-7]
                    if chans[i].startswith("buffer_"):
                        self._mip.add(chans[i][7:])
        for pass_, chans in self.channels.items():
            for i, src in chans.items():
                if isinstance(src, str) and src.startswith("buffer_") and src[7:] not in self.buffers:
                    raise ValueError(f"shadertoy: {pass_} reads {src} but there is no such buffer")
        self._pass = ShaderPass(wrap(image, self.extra, common), width, height, supersample=supersample)
        ss = self._pass.ss
        self.RW, self.RH = self.W * ss, self.H * ss
        ctx, mgl = self._pass.ctx, self._pass._mgl
        self._progs, self._tex_buf, self._fbo_buf, self._cur = {}, {}, {}, {}
        with ctx:
            for b, code in self.buffers.items():
                self._progs[b] = self._pass.quad_program(wrap(code, self.extra, common, buffer=True))
                zero = np.zeros((self.RH, self.RW, 4), np.float32).tobytes()
                texs = [ctx.texture((self.RW, self.RH), 4, data=zero, dtype="f4") for _ in range(2)]
                for t in texs:
                    t.filter = (mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR) if b in self._mip else (mgl.LINEAR, mgl.LINEAR)
                    t.repeat_x = t.repeat_y = False
                    if b in self._mip:
                        t.build_mipmaps()
                self._tex_buf[b] = texs
                self._fbo_buf[b] = [ctx.framebuffer([t]) for t in texs]
                self._cur[b] = 0
        self._tex: dict = {}
        self._previous = np.zeros((self.H, self.W, 3), np.uint8)
        self._frame = 0

    def reads(self, source: str) -> bool:
        """Whether any pass reads ``source`` ("frame", "previous", ...)."""
        return any(isinstance(s, str) and s == source for chans in self.channels.values() for s in chans.values())

    def _upload(self, key, img: np.ndarray, sound: bool = False):
        # the sound input is clamped and has no mipmaps (a level down would mix its two rows)
        img = np.ascontiguousarray(np.asarray(img, dtype=np.uint8)[::-1])     # bottom row first
        h, w = img.shape[:2]
        comps = img.shape[2] if img.ndim == 3 else 1
        ctx, mgl = self._pass.ctx, self._pass._mgl
        tex = self._tex.get(key)
        if tex is None or tex.size != (w, h) or tex.components != comps:
            if tex is not None:
                tex.release()
            tex = ctx.texture((w, h), comps)
            tex.filter = (mgl.LINEAR, mgl.LINEAR) if sound else (mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR)
            tex.repeat_x = tex.repeat_y = not sound
            self._tex[key] = tex
        tex.write(img.tobytes())
        if not sound:
            tex.build_mipmaps()
        return tex

    def _frame_texture(self, key, src):
        """A "frame" channel from a compositor texture (numpy row order): flipped to GL's and
        mipmapped on the GPU, as ``_upload`` does on the CPU."""
        ctx, mgl = self._pass.ctx, self._pass._mgl
        tex = self._tex.get(key)
        if tex is None or tex.size != src.size or tex.components != 3:
            if tex is not None:
                tex.release()
            with ctx:
                tex = ctx.texture(src.size, 3)
            tex.filter = (mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR)
            tex.repeat_x = tex.repeat_y = True
            self._tex[key] = tex
        self._pass.flip_copy(src, tex)
        with ctx:
            tex.build_mipmaps()
        return tex

    def _inputs(self, pass_: str, frame, sound=None, mask=None):
        """The textures a pass reads, bound to units 1..4, and their sizes."""
        textures, res = {}, [(0.0, 0.0, 1.0)] * CHANNELS
        for i, src in self.channels.get(pass_, {}).items():
            if isinstance(src, np.ndarray):                  # a fixed image: uploaded once
                tex = self._tex.get((pass_, i)) or self._upload((pass_, i), src)
                size = (src.shape[1], src.shape[0])
            elif isinstance(src, str) and src.startswith("buffer_"):
                b = src[7:]
                tex = self._tex_buf[b][self._cur[b]]     # this frame's if it has run, else the last one
                size = (self.RW, self.RH)
            elif src == "sound":
                img = sound if sound is not None else np.zeros((2, SOUND_BINS), np.uint8)
                tex = self._upload((pass_, i), img, sound=True)
                size = (img.shape[1], img.shape[0])
            elif src in ("mask", "mask_distance"):
                img = mask if mask is not None else np.zeros((self.H, self.W), np.uint8)
                tex = self._upload((pass_, i), img)
                size = (img.shape[1], img.shape[0])
            elif src == "frame" and frame is not None and not isinstance(frame, np.ndarray):
                tex = self._frame_texture((pass_, i), frame)       # already on the GPU
                size = frame.size
            else:
                img = frame if src == "frame" else self._previous if src == "previous" else src
                if img is None or isinstance(img, str):
                    continue
                tex = self._upload((pass_, i), img)
                size = (img.shape[1], img.shape[0])
            textures[i + 1] = tex
            res[i] = (float(size[0]), float(size[1]), 1.0)
        return textures, res

    def render(self, time: float, dt: float = 1.0 / 30, frame=None, sound=None, target=None,
               mask=None, **uniforms):
        """Draw at shader time ``time``; ``frame`` the picture for "frame" channels (numpy, or a
        compositor texture), ``sound`` the texture for "sound" ones (``sound_texture``);
        ``mask`` the one-channel picture for "mask" / "mask_distance" ones; ``uniforms`` the extra knobs. With ``target`` (a compositor texture) the picture is
        drawn into it and stays on the GPU — not for shaders that read "previous"."""
        if target is not None and self.reads("previous"):
            raise ValueError("shadertoy: a shader that reads its previous output renders on the CPU")
        now = _time.localtime(0)
        values = dict(iResolution=(float(self.RW), float(self.RH), 1.0), iTime=float(time),
                      iTimeDelta=float(dt), iFrameRate=1.0 / max(1e-6, float(dt)), iFrame=int(self._frame),
                      iSampleRate=44100.0, iMouse=(0.0, 0.0, 0.0, 0.0),
                      iDate=(float(now.tm_year), float(now.tm_mon - 1), float(now.tm_mday), float(time)),
                      iChannelTime=[float(time)] * CHANNELS,
                      **{f"iChannel{i}": i + 1 for i in range(CHANNELS)},
                      **{name: float(v) for name, v in uniforms.items()})
        with self._pass.ctx:
            for b in BUFFERS:
                if b not in self.buffers:
                    continue
                prog, vao = self._progs[b]
                textures, res = self._inputs(b, frame, sound, mask)
                _set(prog, {**values, "iChannelResolution": res})
                for unit, tex in textures.items():
                    tex.use(unit)
                nxt = 1 - self._cur[b]
                self._fbo_buf[b][nxt].use()
                vao.render(self._pass._mgl.TRIANGLE_STRIP)
                if b in self._mip:
                    self._tex_buf[b][nxt].build_mipmaps()
                self._cur[b] = nxt
            textures, res = self._inputs("image", frame, sound, mask)
        if target is not None:
            self._pass.draw_into(target, textures=textures, **values, iChannelResolution=res)
            self._frame += 1
            return target
        out = self._pass.draw(textures=textures, **values, iChannelResolution=res)
        self._previous = out
        self._frame += 1
        return out
