"""Skin: the wall of flesh ``eyes`` and ``mouths`` are made of. GPU (moderngl), three passes.

Random seeds tile the frame into cells (``rows`` down the height); every cell is a patch of
somebody's skin that presses against its neighbours in deep folds. A generator writes the first
pass, its ``form``; the other two are the same for all of them:

    form        how high every point stands, what it is made of, its colour (linear light)
    light       a window up on the left, a dim cold one on the right, the room. The window casts
                real shadows over the form, hollows get less of the room, the skin's grain
                catches the light from the side, and shines where it is oily or wet
    picture     what enters the skin comes out a little further on, red the furthest: the glow
                that makes it flesh. Then a film's curve

``SKIN_GLSL`` is what a form pass builds with: noise, ``cellAt`` (which patch, how far its fold
is), ``grain`` (pores and creases), ``skinTone``, ``hair``, ``mirrored`` (what a wet surface
reflects). It writes four outputs:

    o_form      height (cell units); what (0 skin, 1 wet flesh with a normal of its own, 2 the
                same but light does not wander in it); how wet; the size the glow is measured in
    o_normal    for 1 and 2 the normal; w: how thin the skin is
    o_colour    colour; w: how much of a hair covers it
    o_gloss     for 1 and 2 what is mirrored; for skin its pits, its oil, a wet coat that
                mirrors the window; w: the hairs' shadow
"""
from __future__ import annotations

from core.mural import MURAL_FS, window
from core.shader_pass import ShaderPass

TALL, DEEP = 0.45, -0.30                          # between these the relief lies, in cells

COMMON = """
#version 330
in vec2 v_uv;
uniform float u_aspect, u_rows, u_seed;
uniform vec2 u_at;                                // the cell in the middle of the picture
#define PI 3.14159265
const vec3 KEY = vec3(-0.485, 0.590, 0.645);      // the window, up on the left
float sq(float x){ return x * x; }
"""

_ROOM = """
// ---- what a wet surface mirrors: the window with its bar, the cold one, a dim room
vec3 room(vec3 r, float soft){
    vec3 b1 = normalize(cross(vec3(0.0, 1.0, 0.0), KEY)), b2 = cross(KEY, b1);
    float d = dot(r, KEY);
    vec3 acc = mix(vec3(0.05, 0.040, 0.035), vec3(0.62, 0.66, 0.74), smoothstep(-0.5, 0.95, r.y)) * 0.9;
    if (d > 0.0){
        vec2 q = vec2(dot(r, b1), dot(r, b2)) / d;
        vec2 e = abs(q) - vec2(0.27, 0.36);
        float pane = smoothstep(soft, -soft, length(max(e + 0.06, 0.0)) - 0.06 + min(max(e.x, e.y), 0.0));
        float bars = smoothstep(0.012 + soft * 0.6, 0.030 + soft * 0.6, abs(q.x)) * smoothstep(0.012 + soft * 0.6, 0.030 + soft * 0.6, abs(q.y + 0.03));
        acc += pane * mix(bars, 1.0, smoothstep(0.03, 0.12, soft)) * vec3(1.0, 0.985, 0.95) * (46.0 + 14.0 * q.y) / (1.0 + 9.0 * soft);
    }
    vec3 f = normalize(vec3(0.80, -0.10, 0.55));
    acc += vec3(0.62, 0.78, 1.0) * 1.7 * smoothstep(0.95 - soft * 0.8, 0.985, dot(r, f)) / (1.0 + 4.0 * soft);
    return acc;
}
vec3 mirrored(vec3 n, float soft){
    float f = 0.024 + 0.976 * pow(1.0 - clamp(n.z, 0.0, 1.0), 5.0);
    return room(reflect(vec3(0.0, 0.0, -1.0), n), soft) * f;
}
"""

FORM_OUT = """
layout(location = 0) out vec4 o_form;
layout(location = 1) out vec4 o_normal;
layout(location = 2) out vec4 o_colour;
layout(location = 3) out vec4 o_gloss;
uniform float u_time, u_px, u_pores, u_variety;
"""

SKIN_GLSL = """
float hash1(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
vec2  hash2(vec2 p){ float h = hash1(p); return vec2(h, hash1(p + h + 7.13)); }
// noise wants a better hash than the seeds' (that one shows its grid)
uint pcg(uint v){ uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
float rnd(ivec2 p){ return float(pcg(uint(p.x) + pcg(uint(p.y)))) / 4294967295.0; }
vec2 rnd2(ivec2 p){ uint h = pcg(uint(p.x) + pcg(uint(p.y))); return vec2(float(h & 65535u), float(h >> 16u)) / 65535.0; }
vec2 grad(ivec2 p){ float a = 6.2831853 * rnd(p); return vec2(cos(a), sin(a)); }
float gn(vec2 p){                          // gradient noise, 0..1 about 0.5
    vec2 i = floor(p), f = p - i, w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); ivec2 c = ivec2(i);
    float a = dot(grad(c), f), b = dot(grad(c + ivec2(1, 0)), f - vec2(1, 0));
    float d = dot(grad(c + ivec2(0, 1)), f - vec2(0, 1)), e = dot(grad(c + ivec2(1, 1)), f - vec2(1, 1));
    return clamp(0.5 + 0.72 * mix(mix(a, b, w.x), mix(d, e, w.x), w.y), 0.0, 1.0);
}
float fbm(vec2 p){ float a = 0.5, s = 0.0; for (int i = 0; i < 4; i++){ s += a * gn(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p + 17.1; a *= 0.5; } return s / 0.9375; }
float pn(vec2 p, float per){               // value noise that closes after ``per`` steps of x (round the iris)
    vec2 i = floor(p), f = p - i; f = f * f * (3.0 - 2.0 * f);
    int n = int(per), x0 = int(mod(i.x, per)), x1 = (x0 + 1) % n, y = int(i.y) + n * 131;
    return mix(mix(rnd(ivec2(x0, y)), rnd(ivec2(x1, y)), f.x), mix(rnd(ivec2(x0, y + 1)), rnd(ivec2(x1, y + 1)), f.x), f.y);
}
float ridge(float n){ return 1.0 - abs(2.0 * n - 1.0); }
vec2 cells(vec2 p){                        // distance to the nearest point, and to the crease with the next
    ivec2 c = ivec2(floor(p)); vec2 f = fract(p); float a = 9.0, b = 9.0;
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++){
        float d = length(vec2(i, j) + rnd2(c + ivec2(i, j)) - f);
        if (d < a){ b = a; a = d; } else b = min(b, d);
    }
    return vec2(a, b - a);
}
float pits(vec2 p){                        // pores: every one its own size, depth and stretch, some missing
    ivec2 c = ivec2(floor(p)); vec2 f = fract(p); float m = 0.0;
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++){
        ivec2 k = c + ivec2(i, j); vec2 r = rnd2(k + 811), o = vec2(i, j) + rnd2(k) - f; float an = 6.2831853 * r.x;
        o = vec2(cos(an) * o.x + sin(an) * o.y, 1.5 * (cos(an) * o.y - sin(an) * o.x));
        float R0 = mix(0.16, 0.36, r.y); m = max(m, smoothstep(1.0, 0.0, length(o) / R0) * mix(0.15, 1.0, r.x * r.x));
    }
    return m;
}
float smax(float a, float b, float k){ float h = clamp(0.5 + 0.5 * (a - b) / k, 0.0, 1.0); return mix(b, a, h) + k * h * (1.0 - h); }
vec3 hsv(float h, float s, float v){ vec3 k = fract(h + vec3(0, 2.0/3.0, 1.0/3.0)) * 6.0; return v * mix(vec3(1.0), clamp(abs(k - 3.0) - 1.0, 0.0, 1.0), s); }
// detail of ``f`` waves a unit, gone before it is finer than the pixels
float fine(float f, float px){ return smoothstep(0.55, 0.18, f * px); }

vec2 seedOf(vec2 cell){ return cell + 0.5 + (hash2(cell + u_seed) - 0.5) * 0.50; }
struct Cell { vec2 q, best, cell; float dn, e; };   // the point, the seed and its number; the nearest other seed; how far the fold is
Cell cellAt(){
    vec2 q = vec2((v_uv.x - 0.5) * 2.0 * u_aspect, (v_uv.y - 0.5) * 2.0) * u_rows * 0.5 + u_at;      // in cells
    // which cell: the borders wander a little, as skin does
    vec2 qw = q + 0.085 * vec2(gn(q * 1.5 + 3.0) - 0.5, gn(q * 1.5 + 41.0) - 0.5) + 0.016 * vec2(gn(q * 7.0 + 5.0) - 0.5, gn(q * 7.0 + 77.0) - 0.5);
    vec2 c0 = floor(qw), best = vec2(0.0), cell = vec2(0.0); float d1 = 1e9;
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++){
        vec2 cc = c0 + vec2(i, j), s = seedOf(cc); float d = distance(qw, s);
        if (d < d1){ d1 = d; best = s; cell = cc; }
    }
    float ws = 0.0, dn = 1e9;
    for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++){
        if (i == 0 && j == 0) continue;
        vec2 sj = seedOf(cell + vec2(i, j));
        ws += exp(-dot((best + sj) * 0.5 - qw, normalize(sj - best)) / 0.035);
        dn = min(dn, distance(best, sj));
    }
    float e = max(0.0, -0.035 * log(ws));
    return Cell(q, best, cell, dn, e);
}
vec3 skinTone(float tone){                  // 0 the lightest .. 1 the darkest, in linear light
    vec3 light_ = vec3(0.56, 0.305, 0.225), tan_ = vec3(0.37, 0.190, 0.120), dark_ = vec3(0.135, 0.066, 0.040);
    return tone < 0.55 ? mix(light_, tan_, tone / 0.55) : mix(tan_, dark_, (tone - 0.55) / 0.45);
}
float seg(vec2 p, vec2 a, vec2 b){ vec2 d = b - a; return length(p - a - d * clamp(dot(p - a, d) / max(dot(d, d), 1e-9), 0.0, 1.0)); }
// ---- the skin's own grain: a net of tiny creases (``net_`` a unit, drawn out along the folds) and pores, more of
// them as ``far`` grows; ``pit``: how deep in one the point is (0..1), where neither light nor shine gets to
float grain(vec2 w, vec2 net_, float id, float far, float px, out float pit){
    vec2 gp = w * net_ + 1.6 * vec2(gn(w * 5.0), gn(w * 5.0 + 9.0)) + id * 40.0;
    float net = (1.0 - smoothstep(0.0, 0.30, cells(gp).y)) * mix(1.0, 0.55, far) * fine(19.0, px);
    float net2 = (1.0 - smoothstep(0.0, 0.34, cells(gp * 2.1 + 5.0).y)) * fine(40.0, px);
    vec2 pw = w + 0.02 * vec2(gn(w * 9.0 + 3.0), gn(w * 9.0 + 71.0));
    float pore = pits(pw * 19.0 + id * 70.0) * mix(0.25, 1.0, far) * fine(30.0, px);
    float pore2 = pits(pw * 37.0 + id * 33.0) * mix(0.5, 1.0, far) * fine(48.0, px);
    float rough_ = 0.65 + 0.7 * gn(w * 2.3 + id * 13.0);                          // coarser here, finer there
    float h = -u_pores * rough_ * (0.0105 * mix(1.0, 0.70, far) * net + 0.0042 * net2 + 0.0330 * pore + 0.0120 * pore2);
    h += u_pores * (0.0085 * (gn(w * 44.0 + id * 11.0) - 0.5) * fine(44.0, px) + 0.014 * (gn(w * 20.0 + id * 29.0) - 0.5)) + 0.010 * (gn(w * 7.5 + id * 3.0) - 0.5);
    pit = clamp(u_pores * rough_ * (0.40 * net + 0.18 * net2 + 0.95 * pore + 0.35 * pore2), 0.0, 1.0);
    return h;
}
float hair(vec2 p, vec2 a, vec2 b, vec2 c, float w, float px){
    float m = 9.0, at = 0.0; vec2 u = a;
    for (int i = 1; i <= 5; i++){
        float t = float(i) / 5.0; vec2 v = mix(mix(a, b, t), mix(b, c, t), t);
        vec2 d = v - u; float k = clamp(dot(p - u, d) / max(dot(d, d), 1e-9), 0.0, 1.0), q = length(p - u - d * k);
        if (q < m){ m = q; at = (float(i) - 1.0 + k) / 5.0; }
        u = v;
    }
    float ww = w * (1.0 - 0.88 * at * at), wide = max(ww, 0.75 * px);
    return smoothstep(wide + 0.6 * px, wide - 0.6 * px, m) * min(1.0, ww / wide * 1.3);
}
"""

# ---------------------------------------------------------------- light on it
_LIGHT_FS = COMMON + _ROOM + """
layout(location = 0) out vec4 o_light;    // the light each point takes in; what it is
layout(location = 1) out vec4 o_shine;    // the skin's own reflection; the shadow
uniform sampler2D u_form, u_normal, u_gloss;
uniform float u_px, u_scatter;
float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
float H(vec2 uv){ return textureLod(u_form, uv, 0.0).x; }
float lobe(float nh, float r){ float a2 = r * r * r * r, d = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * d * d); }
vec3 spec(vec3 n, vec3 l, float r, float f0){
    vec3 h = normalize(l + vec3(0.0, 0.0, 1.0)); float nl = max(dot(n, l), 0.0), nv = max(n.z, 0.05), k = r * r * 0.5;
    float f = f0 + (1.0 - f0) * pow(1.0 - h.z, 5.0);
    return vec3(lobe(max(dot(n, h), 0.0), r) * f * nl / (4.0 * (nl * (1.0 - k) + k) * (nv * (1.0 - k) + k)));
}
void main(){
    ivec2 at = ivec2(gl_FragCoord.xy), top = textureSize(u_form, 0) - 1; vec2 tx = 1.0 / vec2(top + 1);
    vec4 F = texelFetch(u_form, at, 0), Nn = texelFetch(u_normal, at, 0);
    float a = F.w; vec3 n = Nn.xyz, ns = n;                                          // ns: the relief as the shine sees it
    vec2 cellUv = vec2(1.0 / (u_aspect * u_rows), 1.0 / u_rows);                    // a cell's width in uv
    if (F.y < 0.5){                                                                  // skin: the slope of the form, not across its edges
        vec4 r = texelFetch(u_form, min(at + ivec2(1, 0), top), 0), l = texelFetch(u_form, max(at - ivec2(1, 0), ivec2(0)), 0);
        vec4 u = texelFetch(u_form, min(at + ivec2(0, 1), top), 0), d = texelFetch(u_form, max(at - ivec2(0, 1), ivec2(0)), 0);
        float gx = 0.0, gy = 0.0, kx = 0.0, ky = 0.0;
        if (r.y < 0.5){ gx += r.x - F.x; kx += 1.0; } if (l.y < 0.5){ gx += F.x - l.x; kx += 1.0; }
        if (u.y < 0.5){ gy += u.x - F.x; ky += 1.0; } if (d.y < 0.5){ gy += F.x - d.x; ky += 1.0; }
        vec2 s = vec2(gx / max(kx, 1.0), gy / max(ky, 1.0)) / u_px;
        s *= 4.0 / max(4.0, length(s));
        n = normalize(vec3(-s, 1.0)); ns = normalize(vec3(-s * 1.25, 1.0));
    }
    // the window's shadow: walk towards it over the form; the further what hides it, the softer
    float j = ign(gl_FragCoord.xy), sun = 1.0, len = length(KEY.xy), slope = KEY.z / len; vec2 way = KEY.xy / len;
    for (int i = 0; i < 26; i++){
        float t = (float(i) + j) / 26.0, s = 0.004 * a + 0.95 * a * t * t;
        float above = F.x + s * slope + 0.004 * a - H(v_uv + way * s * cellUv);
        sun = min(sun, clamp(0.5 + above / (0.20 * s + 0.008 * a), 0.0, 1.0));
    }
    sun = sun * sun * (3.0 - 2.0 * sun);
    // the room: how much of it the point sees over what stands round it
    float hid = 0.0; float turn = j * 6.2831853 / 9.0;
    for (int k = 0; k < 9; k++){
        float an = turn + 6.2831853 * float(k) / 9.0; vec2 d = vec2(cos(an), sin(an)); float up = 0.0;
        for (int i = 0; i < 4; i++){
            float s = a * (0.022 + 0.62 * sq((float(i) + fract(j * 7.0 + float(k) * 0.37)) / 4.0));
            up = max(up, (H(v_uv + d * s * cellUv) - F.x) / s * (1.0 - 0.55 * float(i) / 4.0));
        }
        hid += up / sqrt(1.0 + up * up);
    }
    float ao = clamp(1.0 - 1.12 * hid / 9.0, 0.0, 1.0);
    float lash = texelFetch(u_gloss, at, 0).w; sun *= 1.0 - 0.75 * lash;
    vec3 fill = normalize(vec3(0.80, -0.05, 0.60));
    vec3 lit = vec3(1.0, 0.965, 0.915) * 2.55 * max(dot(n, KEY), 0.0) * sun;
    lit += vec3(0.52, 0.68, 1.0) * 0.36 * max(dot(n, fill), 0.0) * ao;
    vec3 amb = mix(vec3(0.17, 0.135, 0.12), vec3(0.40, 0.43, 0.49), 0.5 + 0.5 * n.y) * (0.6 + 0.4 * n.z);
    lit += amb * vec3(pow(ao, 1.0), pow(ao, 1.2), pow(ao, 1.25)) * (1.0 - 0.3 * lash);              // in a hollow the light turns red
    vec3 sh = vec3(0.0);
    if (F.y < 0.5){
        // thin skin (the lids) lets the window through: on the side away from it what arrives is red
        float back = clamp(0.62 + 0.55 * dot(n, KEY), 0.0, 1.0) * (1.0 - 0.8 * sun * max(dot(n, KEY), 0.0));
        lit += u_scatter * vec3(0.66, 0.095, 0.035) * back * (0.10 + 0.75 * Nn.w) * ao * sqrt(ao);
        vec2 skin = texelFetch(u_gloss, at, 0).xy;                                       // pits, oil
        float r = mix(mix(0.46, 0.33, skin.y), 0.20, F.z), oily = (0.75 + 0.85 * skin.y) * (1.0 - 0.80 * skin.x);
        sh = (spec(ns, KEY, r, 0.034) * 1.25 + spec(ns, KEY, r * 0.58, 0.034) * 0.65) * sun * vec3(1.0, 0.97, 0.92) * 2.55 * oily;
        sh += spec(ns, fill, r, 0.030) * vec3(0.52, 0.68, 1.0) * 1.3 * ao * oily;
        float coat = texelFetch(u_gloss, at, 0).z;
        if (coat > 0.01){                                                                // the wet lies over the creases: it shines as the broad form does
            vec2 w = 0.030 * a * cellUv; vec4 r4 = textureLod(u_form, v_uv + vec2(w.x, 0.0), 0.0), l4 = textureLod(u_form, v_uv - vec2(w.x, 0.0), 0.0);
            vec4 u4 = textureLod(u_form, v_uv + vec2(0.0, w.y), 0.0), d4 = textureLod(u_form, v_uv - vec2(0.0, w.y), 0.0);
            vec2 g = vec2((r4.y < 0.5 ? r4.x : F.x) - (l4.y < 0.5 ? l4.x : F.x), (u4.y < 0.5 ? u4.x : F.x) - (d4.y < 0.5 ? d4.x : F.x)) / (0.060 * a);
            vec3 nc = normalize(vec3(mix(-g, ns.xy / ns.z, 0.22), 1.0));
            sh += mirrored(nc, 0.10) * 1.5 * coat * (0.15 + 0.85 * sun) * ao;
        }
        sh += vec3(0.42, 0.45, 0.50) * ao * ao * (0.02 + 0.20 * pow(1.0 - max(n.z, 0.0), 4.0)) * (0.5 + F.z);
    }
    o_light = vec4(lit, F.y < 0.5 ? 0.4 * ao : F.y);         // under 0.5 it is skin, and how open the place is
    o_shine = vec4(sh, mix(0.25, 1.0, sun) * mix(0.4, 1.0, ao));
}
"""

# ---------------------------------------------------------------- the glow under the skin, and the picture
_PICTURE_FS = COMMON + """
out vec4 f_color;
uniform sampler2D u_form, u_colour, u_gloss, u_lit, u_shine, u_normal;
uniform float u_light, u_scatter;
float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
void main(){
    ivec2 at = ivec2(gl_FragCoord.xy);
    vec4 F = texelFetch(u_form, at, 0), C = texelFetch(u_colour, at, 0), G = texelFetch(u_gloss, at, 0), E = texelFetch(u_lit, at, 0), S = texelFetch(u_shine, at, 0);
    vec3 lit = E.rgb;
    if (F.y < 1.5){                       // light goes in here and comes out there: red far, green and blue near
        vec3 reach = F.w * (F.y < 0.5 ? max(vec3(0.100, 0.024, 0.010) * u_scatter, vec3(0.002)) : vec3(0.030, 0.018, 0.013));
        float most = 3.2 * reach.x, spin = 6.2831853 * ign(gl_FragCoord.xy); vec2 cellUv = vec2(1.0 / (u_aspect * u_rows), 1.0 / u_rows);
        vec3 sum = lit * 0.02, w = vec3(0.02);
        for (int i = 0; i < 48; i++){
            float t = (float(i) + 0.5) / 48.0, r = most * t * t, an = spin + 2.3999632 * float(i); vec2 uv = v_uv + r * vec2(cos(an), sin(an)) * cellUv;
            vec4 o = textureLod(u_lit, uv, 0.0);
            if ((o.w < 0.5) != (F.y < 0.5)) continue;
            float dh = abs(textureLod(u_form, uv, 0.0).x - F.x); vec3 rr = vec3(sqrt(r * r + 5.0 * dh * dh));             // (a fold's two banks are far apart through the flesh)
            vec3 k = (exp(-rr / reach) + exp(-rr / (3.0 * reach))) * t;
            sum += o.rgb * k; w += k;
        }
        lit = sum / w;
        // not all of it wanders: a part comes straight back out where it went in, and shows the relief
        if (F.y < 0.5) lit = mix(lit, E.rgb, vec3(0.32, 0.52, 0.60));
    }
    if (F.y < 0.5) lit *= (1.0 - G.r * vec3(0.26, 0.38, 0.42)) * mix(vec3(0.42, 0.62, 0.70), vec3(1.0), smoothstep(0.15, 0.52, E.w / 0.4));              // the bottom of a pit is a little redder
    vec3 col = C.rgb * lit + S.rgb;
    if (F.y > 0.5) col += G.rgb * S.w;
    float hairs = C.w;
    vec3 dark = vec3(0.007, 0.0045, 0.0035) + 0.016 * E.rgb * vec3(1.0, 0.72, 0.52);
    col = mix(col, dark, hairs * 0.96);
    col *= u_light * 0.66;
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);        // a film's curve
    f_color = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
"""


class SkinWall(ShaderPass):
    """``form``: the GLSL of the first pass (its uniforms, functions and ``main``). ``draw`` and ``draw_into`` as any ShaderPass."""

    def __init__(self, form: str, width: int, height: int, rows: float = 5.0, seed: int = 0, supersample: int = 2):
        super().__init__(_PICTURE_FS, width, height, supersample)
        self.rows, self.seed, self.blur = float(rows), float(seed), 0.10
        size = (self.W * self.ss, self.H * self.ss)
        with self.ctx:
            near = (self._mgl.NEAREST, self._mgl.NEAREST)

            def tex(dtype):
                t = self.ctx.texture(size, 4, dtype=dtype)
                t.filter, t.repeat_x, t.repeat_y = near, False, False
                return t
            self._form = [tex("f4"), tex("f2"), tex("f2"), tex("f2")]      # form, normal, colour, gloss
            self._lit = [tex("f2"), tex("f2")]                             # light, shine
            self._form_fbo = self.ctx.framebuffer(self._form)
            self._lit_fbo = self.ctx.framebuffer(self._lit)
        self._form_pass = self.quad_program(COMMON + FORM_OUT + _ROOM + SKIN_GLSL + form)
        self._light_pass = self.quad_program(_LIGHT_FS)
        self.view = None                                                    # a camera over the wall (core/flight.py)
        self._flat, self._seen = (self._tex, self._fbo), None               # the picture; what the camera sees of it

    def _look(self, middle, rows) -> None:
        """The picture just drawn, a piece of the wall ``rows`` cells high, as ``view`` sees it."""
        if self._seen is None:
            tex = self.ctx.texture((self.W * self.ss, self.H * self.ss), 3)
            self._seen, self._mural = (tex, self.ctx.framebuffer([tex])), self.quad_program(MURAL_FS)
            flat = self._flat[0]
            flat.repeat_x = flat.repeat_y = False
            flat.filter, flat.anisotropy = (self._mgl.LINEAR_MIPMAP_LINEAR, self._mgl.LINEAR), 8.0
        self._flat[0].build_mipmaps()
        right, up, ahead = self.view.axes()
        self._pass(self._mural, self._seen[1], dict(
            u_eye=tuple(self.view.eye), u_right=tuple(right), u_up=tuple(up), u_ahead=tuple(ahead), u_lens=self.view.lens, u_mid=tuple(middle),
            u_span=(rows * self.W / self.H, rows), u_tall=TALL, u_deep=DEEP, u_blur=self.blur, u_frame=self.W / self.H, u_mirror=0.0),
            [("u_pic", self._flat[0]), ("u_relief", self._form[0])])

    def _pass(self, program, target, uniforms, samplers=()):
        prog, vao = program
        for name, value in uniforms.items():
            if name in prog:
                prog[name].value = value
        for unit, (name, tex) in enumerate(samplers, start=1):
            if name in prog:
                tex.use(unit)
                prog[name].value = unit
        target.use()
        vao.render(self._mgl.TRIANGLE_STRIP)

    def _render(self, textures, uniforms) -> None:
        middle, rows = window(self.view, self.W / self.H, TALL) if self.view is not None else ((0.0, 0.0), self.rows)
        self._tex, self._fbo = self._flat
        uniforms = {**uniforms, "u_aspect": self.W / self.H, "u_rows": rows, "u_seed": self.seed, "u_at": tuple(map(float, middle)),
                    "u_unit": 2.0 / self.rows, "u_px": rows / (self.H * self.ss)}
        form, normal, colour, gloss = self._form
        self._pass(self._form_pass, self._form_fbo, uniforms)
        self._pass(self._light_pass, self._lit_fbo, uniforms, [("u_form", form), ("u_normal", normal), ("u_gloss", gloss)])
        inputs = {"u_form": form, "u_colour": colour, "u_gloss": gloss, "u_lit": self._lit[0], "u_shine": self._lit[1]}
        for unit, name in enumerate(inputs, start=1):
            uniforms[name] = unit
        super()._render(dict(enumerate(inputs.values(), start=1)), uniforms)
        if self.view is not None:
            self._look(middle, rows)
            self._tex, self._fbo = self._seen
