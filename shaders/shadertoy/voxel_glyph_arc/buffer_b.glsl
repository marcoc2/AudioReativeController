// title: Voxel glyph, the picture
// iChannel0: buffer_a
// notes: The picture in linear light: rays through the cubes of buffer A, before a wall of big pixels.

#include "opart.glsl"

uniform float u_note1 = 61.0;
uniform float u_level1 = 0.0;
uniform float u_note2 = 37.0;
uniform float u_level2 = 0.0;
uniform float u_guitar = 0.3;
uniform float u_organ = 0.3;
uniform float u_hat_t = 9.0;
uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_high = 0.0;

const float WALL = -24.0;               // how far behind the word the wall is
const float PIXEL = 3.6;                // the side of its pixels
const int KEPT = 14;                    // cubes tried at each pixel

vec3 hue3(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0); }
vec3 colour(float note) {               // a note's colour: its place on the circle of fifths from the key
    vec3 c = hue3(u_hue + mod(7.0 * (note - u_key), 12.0) / 12.0);
    return pow(c, vec3(1.5)) * 0.95 / (0.35 + dot(c, vec3(0.3, 0.55, 0.15)));
}
vec3 noteHue(int k) { int n = noteOf(u_chord, k); return colour(float(n < 0 ? max(noteOf(u_chord, 0), 0) : n)); }

const int MOTIF[8] = int[8](5, 7, 5, 6, 5, 8, 0, 4);        // nested squares above all, QR codes, keys

vec3 wall(vec2 p, float w) {
    vec2 q = p / PIXEL + vec2(0.5, 0.0), c = floor(q), d = abs(fract(q) - 0.5);
    float bar = floor(u_bar), lit = step(0.52, oaHash(c + bar * 7.0)), was = step(0.52, oaHash(c + (bar - 1.0) * 7.0));
    float swap = smoothstep(0.0, 0.05, fract(u_bar) - 0.12 * oaHash(c + 3.0));             // a new code each bar
    lit = mix(was, lit, swap);
    vec2 eye = abs(vec2(mod(c.x + 3.0, 7.0), mod(c.y + 1.0, 9.0)) - 1.0);                      // the eyes of a code
    float ring = max(abs(q.x - (floor((c.x + 3.0) / 7.0) * 7.0 - 1.5)), abs(q.y - (floor((c.y + 1.0) / 9.0) * 9.0 + 0.5)));
    if (max(eye.x, eye.y) <= 1.0) lit = max(clamp(0.5 + (0.5 - ring) * PIXEL / w, 0.0, 1.0), clamp(0.5 + (ring - 1.0) * PIXEL / w, 0.0, 1.0));
    float gap = clamp(0.5 + (0.485 - max(d.x, d.y)) * PIXEL / w, 0.0, 1.0);
    float up = p.y / 34.0 + 0.5;
    vec3 low = colour(u_note2) * u_level2 * smoothstep(0.10, -0.12, up - 0.62 * u_level2);         // the bass climbs it
    vec3 high = mix(noteHue(2), noteHue(1), smoothstep(-12.0, 12.0, p.x)) * u_organ * smoothstep(-0.10, 0.12, up - 1.0 + 0.6 * u_organ);
    vec3 col = lit * gap * (0.030 * noteHue(0) + 0.30 * low + 0.28 * high);
    // a kick sends a square frame out over it
    float r = max(abs(p.x), abs(p.y) * 0.8), front = 5.0 + 62.0 * u_kick_t, b = 0.0;
    for (int k = 0; k < 3; k++) b += clamp(0.5 + (0.32 - abs(r - front + 2.6 * float(k))) / w, 0.0, 1.0) * (1.0 - 0.3 * float(k));
    return col + b * 0.85 * exp(-u_kick_t * 5.0) * step(0.0, front - 5.2);
}

mat3 cam_;
vec3 seenBy(vec4 view, vec3 v) { return flying() ? cam_ * v : turned(view, v); }

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y), px = 2.0 * (flying() ? FAR / u_focal : HALF) / side;                       // a pixel, at the word
    float yaw = 0.46 * sin(TAU * u_bar / 4.0 + 0.6), pitch = -0.16 + 0.10 * sin(TAU * u_bar / 8.0);
    vec4 view = both(turn(vec3(0.0, 1.0, 0.0), yaw), turn(vec3(1.0, 0.0, 0.0), pitch));
    vec3 ro = turned(view, vec3(0.0, 0.0, FAR));
    vec2 mid = 0.5 * iResolution.xy + vec2(0.0, 0.5 * (flying() ? 0.0 : u_high) * side);
    if (flying()) {
        ro = flyEye(); vec3 f = normalize(flyTo() - ro), r = normalize(cross(f, vec3(0.0, 1.0, 0.0))), u = cross(r, f);
        cam_ = mat3(cos(u_roll) * r - sin(u_roll) * u, sin(u_roll) * r + cos(u_roll) * u, -f);
    }
    vec3 rc = normalize(seenBy(view, vec3((fragCoord - mid) * px, -FAR)));
    // the cubes this pixel may see, nearest first is not needed: the samples sort it out
    int kept[KEPT], n = 0;
    float shade = 0.0;
    for (int i = 0; i < CUBES && n < KEPT; i++) {
        vec4 c = texelFetch(iChannel0, cell(i, 0), 0);
        vec3 v = c.xyz - ro;
        float along = dot(v, rc), r = c.w * 0.8661 + px * 1.5 * along / FAR;
        if (along > 1.0 && dot(v, v) - along * along < r * r) kept[n++] = i;
    }
    vec3 sum = vec3(0.0);
    for (int s = 0; s < 4; s++) {
        vec2 off = (vec2(s & 1, s >> 1) - 0.5) * 0.5;
        off = vec2(off.x - off.y * 0.5, off.y + off.x * 0.5);
        vec3 rd = normalize(seenBy(view, vec3((fragCoord + off - mid) * px, -FAR)));
        float best = 1e9; int hit = -1; vec3 at = vec3(0.0), nrm = vec3(0.0), ln = vec3(0.0);
        for (int j = 0; j < n; j++) {
            vec4 c = texelFetch(iChannel0, cell(kept[j], 0), 0), q = texelFetch(iChannel0, cell(kept[j], 1), 0), back = vec4(-q.xyz, q.w);
            vec3 o = turned(back, ro - c.xyz), d = turned(back, rd), m = 1.0 / (d + vec3(equal(d, vec3(0.0))) * 1e-6);
            vec3 near = -m * o - abs(m) * c.w * 0.485;
            vec3 far = -m * o + abs(m) * c.w * 0.485;
            float t = max(near.x, max(near.y, near.z));
            if (t > 0.0 && t < min(far.x, min(far.y, far.z)) && t < best) {
                best = t; hit = kept[j];
                ln = -sign(d) * step(near.yzx, near) * step(near.zxy, near);
                at = (o + d * t) / c.w; nrm = turned(q, ln);
            }
        }
        if (hit < 0) {
            float t = (WALL - ro.z) / rd.z;
            if (t < 0.0) continue;                                                              // over the wall's top
            vec3 p = ro + rd * t;
            sum += wall(p.xy, px * t / FAR);
            continue;
        }
        vec4 c = texelFetch(iChannel0, cell(hit, 0), 0), info = texelFetch(iChannel0, cell(hit, 2), 0), more = texelFetch(iChannel0, cell(hit, 3), 0);
        vec3 a = abs(ln);
        vec2 uv = a.x > 0.5 ? at.zy : a.y > 0.5 ? at.xz : at.xy;
        float facing = max(abs(dot(nrm, rd)), 0.08), w = px * best / FAR / (c.w * 0.97);
        int face = int(dot(ln, vec3(1.0, 2.0, 3.0)) + 3.0), id = MOTIF[int(8.0 * hash1(float(hit) * 3.7 + float(face) * 11.3))];
        vec2 e = uv / 0.97;                                                                         // -0.5..0.5 over the face
        float edge = max(abs(e.x), abs(e.y)), span = id == 0 ? 3.0 : 1.0;
        float v = opart(id, (e * 1.16) * span + (id == 0 ? 0.0 : 0.5), 0.0, vec2(w / sqrt(facing)) * span);
        v = mix(v, 1.0, smoothstep(0.455 - w, 0.455 + w, edge));                                    // a white rim: the letter's outline
        // the front of the word is black and white, its sides wear the chord's colours
        float front = nrm.z * nrm.z, word = info.x;
        vec3 tint = noteHue(int(info.y + 0.5)), ink = mix(tint, vec3(1.0), smoothstep(0.35, 0.8, front) * word);
        float light = 0.30 + 0.75 * max(nrm.z, 0.0) + 0.45 * max(nrm.y, 0.0) + 0.12 * abs(nrm.x);
        float bright = mix(0.10 + 0.95 * u_guitar + 0.5 * exp(-u_hat_t * 14.0) * step(0.6, hash1(float(hit) + 91.0)), 0.92, word);
        bright *= mix(clamp(1.0 + (c.z - 2.0) * 0.035, 0.25, 1.0), 1.0, word);
        // the voice: a band of its note's colour across the word, as high as the note
        float high = clamp((u_note1 - 45.0) / 36.0, 0.0, 1.0) * 15.0 - 7.5, band = word * u_level1 * exp(-pow((c.y - high) / 1.5, 2.0));
        ink = mix(ink, 1.5 * colour(u_note1), clamp(1.3 * band, 0.0, 1.0));
        vec3 col = ink * (v * 0.97 + 0.03 + 0.35 * band) * light * bright;
        col += (0.25 + 0.75 * v) * (0.9 * info.z * tint + 0.55 * more.x * word * mix(tint, vec3(1.0), 0.4));
        sum += min(col, 2.5);
    }
    fragColor = vec4(sum / 4.0, 1.0);
}
