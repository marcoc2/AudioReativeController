// title: Hive (a honeycomb where a chord is three cells that touch)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_a
// notes: a camera travels over a honeycomb of wax, with larvae in its cells, some closed with a lid, some full of honey, and
//        bees that walk on it. The comb is a map of the notes: one cell to the right is a fifth up, one up to the right a
//        major third, so the three notes of a major or minor chord are always three cells round one corner; they light up
//        from inside, each in its note's colour (its place on the circle of fifths from the key).
//          u_chord      the chord now, packed ({struck: .., part: notes}): its three cells light up, all over the comb
//          u_keys       how bright they are, 0..1: the instrument that holds the chord
//          u_bass       the bass's level, 0..1: the larvae in the cells of its note swell
//          u_bass_note  the note it plays (MIDI pitch)
//          u_guitar     how much every larva wriggles, 0..1
//          u_bees       how many bees there are, 0..1
//          u_smoke      the beekeeper's smoke, 0..1
//          u_kick_t     seconds since the last kick: the comb heaves and a warm light runs out through the wax
//          u_snare_t    seconds since the last snare: lids tear open and what is inside lunges out, a cold light on the rims
//          u_tick_t     seconds since the last hat or ride: a glint on the honey and the wet skins, further right as the bar goes
//          u_tom1_t     seconds since the last high tom: a knock from below on the left
//          u_tom2_t     seconds since the last middle tom: the same in the middle
//          u_tom3_t     seconds since the last low tom: the same on the right
//          u_bar        the song's place in bars ({bar: {steady: true}}): the camera travels with it
//          u_cut        bars a camera lasts (0: always the first)
//          u_from       the bar the phrases are counted from
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_high       how far up the frame the middle of the picture sits, in half its short side
//          u_fine       samples a pixel's side, 1 or 2

#include "fly.glsl"
uniform float u_chord = 12848.0;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_tick_t = 9.0;
uniform float u_tom1_t = 9.0;
uniform float u_tom2_t = 9.0;
uniform float u_tom3_t = 9.0;
uniform float u_bar = 0.2;
uniform float u_cut = 4.0;
uniform float u_from = 0.0;
uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_high = 0.0;
uniform float u_fine = 2.0;

const float DEEP = 0.95;
vec4 lv;                                     // keys, guitar, bees, smoke
vec2 look;                                   // the camera's place over the comb
float time_, minor_;

vec3 hueOf(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0) * 0.94 + 0.06; }
vec3 noteColour(int pc) { return hueOf(u_hue + mod(7.0 * (float(pc) - floor(u_key + 0.5)), 12.0) / 12.0); }
float noise(vec3 p) {
    vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    vec4 a = vec4(0.0, 57.0, 21.0, 78.0) + dot(i, vec3(1.0, 57.0, 21.0));
    vec4 l = mix(fract(sin(a) * 43758.5453), fract(sin(a + 1.0) * 43758.5453), f.x);
    return mix(mix(l.x, l.y, f.y), mix(l.z, l.w, f.y), f.z);
}
float fbm(vec3 p) { return 0.55 * noise(p) + 0.28 * noise(p * 2.1 + 7.0) + 0.17 * noise(p * 4.3 + 3.0); }
float smin(float a, float b, float k) { float h = max(k - abs(a - b), 0.0) / k; return min(a, b) - h * h * k * 0.25; }

vec4 stateOf(ivec2 c) { return texelFetch(iChannel0, ((c % WRAP) + WRAP) % WRAP, 0); }                       // its lid's life, the chord's light, the bass

float after(float t, float fade) { return t < 0.0 ? 0.0 : exp(-t * fade); }
// how far the whole comb is pushed out here
float heave(vec2 p) {
    vec2 d = p - look - vec2(0.0, 1.8);
    float r = length(d), w = 0.0;
    w += 0.26 * after(u_kick_t, 5.0) * exp(-pow((r - u_kick_t * 9.0) * 0.55, 2.0));
    w += 0.34 * after(u_tom1_t, 7.0) * exp(-dot(d + vec2(2.0, 0.0), d + vec2(2.0, 0.0)) * 0.45);
    w += 0.34 * after(u_tom2_t, 7.0) * exp(-dot(d, d) * 0.45);
    w += 0.34 * after(u_tom3_t, 7.0) * exp(-dot(d - vec2(2.0, 0.0), d - vec2(2.0, 0.0)) * 0.45);
    return w;
}

// 0 wax, 1 larva, 2 its head, 3 honey, 4 lid
float what; float lengthwise;
float larva(vec3 q, ivec2 c, vec4 s) {
    float h = hash2(c, 5.0), pulse = s.z, wriggle = 0.12 + 0.88 * lv.y;
    float rush = lidded(c) * step(0.05, s.x) * step(s.x, 1.4) * after(u_snare_t, 3.2);
    q.z -= -0.50 + 0.10 * pulse + 0.42 * rush + 0.03 * sin(time_ * 2.0 + h * 40.0) * wriggle;
    float a0 = h * OA_TAU + 0.55 * wriggle * sin(time_ * (2.1 + h) + h * 30.0) + 1.2 * rush;
    q.xy = mat2(cos(a0), -sin(a0), sin(a0), cos(a0)) * q.xy;
    q.yz = mat2(0.94, -0.34, 0.34, 0.94) * q.yz;
    float R = 0.200 + 0.012 * sin(time_ * 3.1 + h * 9.0) * wriggle, a = atan(q.y, q.x), reach_ = 2.55;
    float u = clamp(a, -reach_, reach_);                                       // a body bent into a C
    vec3 on = vec3(R * cos(u), R * sin(u), 0.07 * sin(u * 1.0));
    float s01 = u / reach_ * 0.5 + 0.5, fat = 0.125 * (0.60 + 0.40 * sin(clamp(s01 * 1.05 + 0.02, 0.0, 1.0) * 3.14159)) * (1.0 + 0.34 * pulse);
    fat *= 1.0 + 0.07 * wriggle * sin(u * 3.0 - time_ * 7.0 + h * 20.0);       // it creeps along itself
    float rings = pow(abs(sin(u * 5.2)), 0.6);
    float d = length(q - on) - fat * (0.90 + 0.10 * rings);
    vec3 hd = q - vec3(R * cos(reach_), R * sin(reach_), 0.09);
    float head = length(hd) - 0.066;
    lengthwise = s01;
    what = head < d ? 2.0 : 1.0;
    return smin(d, head, 0.03);
}

float kind;
float map(vec3 p) {
    p.z -= heave(p.xy);
    ivec2 c = cellAt(p.xy);
    vec2 o = p.xy - centre(c);
    float hd = hexD(o), rim = 0.012 * sin(p.x * 9.0 + p.y * 4.0) + 0.010 * sin(p.y * 13.0);
    float thick = 0.045 + 0.035 * exp(-pow((p.z - rim + 0.03) * 13.0, 2.0)) + 0.012 * sin(p.z * 23.0 + hash2(c, 1.0) * 6.0) * smoothstep(0.0, -0.3, p.z);
    float round_ = mix(hd, length(o) * 0.955, 0.35);                           // corners filled with wax
    float wall = 0.5 - thick - round_, top = p.z - rim;
    if (top > 0.45) return (top - 0.34) * 0.85;                                // over the highest lid and the longest lunge
    float d = max(wall, top) ;
    if (wall > 0.0 && top > 0.0) d = length(vec2(wall, top)) ;
    kind = 0.0;
    float bottom = p.z + DEEP - 0.25 * dot(o, o);
    d = min(d, bottom);
    if (hd > 0.5 - thick * 0.5) return d * 0.8;
    vec4 s = stateOf(c);
    if (honeyed(c) > 0.5) {
        float e = p.z + 0.20 - 0.10 * smoothstep(0.30, 0.48, hd) - 0.006 * sin(length(o) * 24.0 - u_kick_t * 30.0) * after(u_kick_t, 4.0) - 0.05 * s.z * (1.0 - 4.0 * dot(o, o));
        if (e < d) { d = e; kind = 3.0; }
    } else {
        float e = larva(vec3(o, p.z), c, s);
        if (e < d) { d = e; kind = what; }
    }
    float gone = openOf(s.x);
    if (gone < 0.999) {                                                         // its lid, and the hole torn in it
        float r = length(o), dome = 0.015 + 0.13 * max(1.0 - 4.2 * r * r, 0.0) + (0.05 * s.z + 0.05 * s.y) * smoothstep(0.5, 0.2, r), lid = abs(p.z - dome) * 0.86 - 0.020 - 0.022 * smoothstep(0.36, 0.48, hd);
        lid += 0.012 * noise(vec3(p.xy * 17.0, 1.0));
        float jag = 0.62 * gone * (0.80 + 0.35 * sin(atan(o.y, o.x) * 5.0 + hash2(c, 8.0) * 20.0) * 0.5 + 0.25 * noise(vec3(o * 14.0, 4.0)));
        if (gone > 0.0) lid = max(lid, jag - r);
        if (lid < d) { d = lid; kind = 4.0; }
    }
    return d * 0.72;
}

vec3 normalAt(vec3 p, float e) {
    vec2 k = vec2(1.0, -1.0) * e;
    return normalize(k.xyy * map(p + k.xyy) + k.yyx * map(p + k.yyx) + k.yxy * map(p + k.yxy) + k.xxx * map(p + k.xxx));
}

// the light that comes through the wax: the lit cells round here, the kick from below, the keys
vec3 through(vec3 p, ivec2 c) {
    vec3 sum = vec3(0.0);
    ivec2 ring[7] = ivec2[7](ivec2(0), ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1), ivec2(1, -1), ivec2(-1, 1));
    for (int i = 0; i < 7; i++) {
        ivec2 n = c + ring[i]; vec4 s = stateOf(n);
        vec3 d = p - vec3(centre(n), -0.42);
        sum += noteColour(noteOfCell(n)) * (s.y * (0.18 + 0.95 * lv.x) + 0.85 * s.z) * exp(-dot(d, d) * (i == 0 ? 2.0 : 3.4)) * (i == 0 ? 1.0 : 0.55);
    }
    float r = length(p.xy - look - vec2(0.0, 1.8));
    sum += vec3(1.0, 0.42, 0.08) * (0.05 + 0.10 * lv.x + 1.15 * after(u_kick_t, 4.2) * exp(-pow((r - u_kick_t * 9.0) * 0.38, 2.0))) * exp(-max(p.z + 0.55, 0.0) * 1.1);
    return sum;
}

// --- the bees
const int BEES = 14;
struct Bee { vec3 at; vec2 way; float here; float air; };
Bee beeAt(int i) {
    Bee b; float f = float(i), h = hash2(ivec2(i, 77), 1.0), g = hash2(ivec2(i, 31), 2.0), T = time_ * (0.30 + 0.25 * h);
    b.here = smoothstep(f / float(BEES) * 0.72, f / float(BEES) * 0.72 + 0.16, lv.z);
    vec2 home = vec2((fract(f * 0.618 + 0.65) - 0.5) * 6.0, mod(float((i * 5) % BEES) * 11.0 / float(BEES) + 0.4 * g - look.y, 11.0) - 3.2);
    vec2 walk = vec2(sin(T + f * 2.4) + 0.4 * sin(T * 2.7 + f), cos(T * 0.83 + f * 1.7) + 0.4 * cos(T * 2.3 + f * 3.0)) * 0.55;
    vec2 v = vec2(cos(T + f * 2.4) + 1.08 * cos(T * 2.7 + f), -0.83 * sin(T * 0.83 + f * 1.7) - 0.92 * sin(T * 2.3 + f * 3.0));
    float flies = step(0.62, h);
    b.air = max(flies, 1.0 - b.here);
    b.at = vec3(look + home + walk * (1.0 + 0.9 * flies), 0.0);
    b.at.z = heave(b.at.xy) + 0.27 + flies * (0.9 + 0.35 * sin(time_ * 3.0 + f)) + pow(1.0 - b.here, 1.5) * 6.0;
    b.at.xy += normalize(home + 0.01) * (1.0 - b.here) * 5.0;
    b.way = normalize(v + 1e-3);
    return b;
}
float beeKind, beeAlong;
float ell(vec3 p, vec3 r) { float k = length(p / r); return k * (k - 1.0) / max(length(p / (r * r)), 1e-4); }
float seg(vec3 p, vec3 a, vec3 b, float r) { vec3 l = b - a; return length(p - a - l * clamp(dot(p - a, l) / dot(l, l), 0.0, 1.0)) - r; }
float beeMap(vec3 q, float f, float air) {
    float ab = ell(q - vec3(-0.36, 0.0, 0.015 - 0.02 * sin(time_ * 5.0 + f)), vec3(0.33, 0.155, 0.145));
    ab += 0.006 * sin(q.x * 62.0);
    float th = length(q - vec3(0.07, 0.0, 0.03)) - 0.155 - 0.012 * noise(q * 60.0), hd = ell(q - vec3(0.28, 0.0, -0.015), vec3(0.085, 0.115, 0.095));
    vec3 m = vec3(q.x, abs(q.y), q.z);
    float eye = ell(m - vec3(0.295, 0.085, 0.01), vec3(0.055, 0.035, 0.07)), legs = 9.0, side = sign(q.y);
    for (int i = 0; i < 3; i++) {
        float k = float(i) - 1.0, st = 0.07 * sin(time_ * 16.0 + float(i) * 2.1 + side * 1.6 + f) * (1.0 - air);
        vec3 a = vec3(0.09 - 0.07 * k, 0.08, -0.05), kn = vec3(0.10 - 0.20 * k + st, 0.27, 0.05 - 0.10 * air), ft = vec3(0.13 - 0.33 * k + st, 0.38 - 0.14 * air, -0.24);
        legs = min(legs, min(seg(m, a, kn, 0.020), seg(m, kn, ft, 0.014)));
    }
    float ant = min(seg(m, vec3(0.34, 0.03, 0.03), vec3(0.44, 0.06, 0.10), 0.010), seg(m, vec3(0.44, 0.06, 0.10), vec3(0.53, 0.09, 0.02), 0.009));
    float d = min(min(ab, th), min(min(hd, eye), min(legs, ant)));
    beeKind = d == ab ? 0.0 : (d == th ? 1.0 : (d == hd ? 2.0 : (d == eye ? 3.0 : 4.0))); beeAlong = q.x;
    return d * 0.8;
}

vec3 sun, sunC;
float spec(vec3 n, vec3 rd, float k) { return pow(max(dot(reflect(rd, n), sun), 0.0), k); }

vec3 bees(vec3 ro, vec3 rd, float far, vec3 col) {
    // the nearest one that is hit, and the wings of all, thin
    float best = far; vec3 body = col; vec3 veil = vec3(0.0); float dim = 1.0;
    for (int i = 0; i < BEES; i++) {
        Bee b = beeAt(i);
        if (b.here < 0.02) continue;
        vec3 o = ro - b.at; float bb = dot(o, rd), cc = dot(o, o) - 0.62, disc = bb * bb - cc;
        if (disc < 0.0) continue;
        float t0 = max(-bb - sqrt(disc), 0.0), t1 = -bb + sqrt(disc);
        if (t0 > best) continue;
        mat2 turn = mat2(b.way.x, -b.way.y, b.way.y, b.way.x);
        vec3 lo = o, ld = rd; lo.xy = turn * lo.xy; ld.xy = turn * ld.xy;
        float f = float(i) * 1.7, t = t0; bool hit = false;
        for (int j = 0; j < 40; j++) { float d = beeMap(lo + ld * t, f, b.air); if (d < 0.003) { hit = true; break; } t += d; if (t > min(t1, best)) break; }
        if (hit && t < best) {
            vec3 q = lo + ld * t; vec2 k = vec2(1.0, -1.0) * 0.003;
            vec3 n = normalize(k.xyy * beeMap(q + k.xyy, f, b.air) + k.yyx * beeMap(q + k.yyx, f, b.air) + k.yxy * beeMap(q + k.yxy, f, b.air) + k.xxx * beeMap(q + k.xxx, f, b.air));
            beeMap(q, f, b.air); float kd = beeKind;
            n.xy = n.xy * turn;
            vec3 al = vec3(0.035, 0.022, 0.015);
            if (kd == 0.0) al = mix(vec3(0.030, 0.016, 0.008), vec3(0.95, 0.46, 0.05), smoothstep(-0.25, 0.35, sin(beeAlong * 41.0 + 1.0)) * smoothstep(-0.66, -0.50, beeAlong));
            if (kd == 1.0) al = vec3(0.60, 0.36, 0.12) * (0.55 + 0.75 * noise(q * vec3(70.0)));
            float df = max(dot(n, sun), 0.0), rimL = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
            body = al * (sunC * (0.10 + 1.25 * df) + vec3(0.10, 0.09, 0.12)) + rimL * (kd == 1.0 ? vec3(0.55, 0.36, 0.14) : vec3(0.18, 0.16, 0.16)) + (kd == 1.0 ? 0.0 : 0.55) * spec(n, rd, 38.0) * sunC;
            vec3 w = ro + rd * t; body += al * 1.4 * through(vec3(w.xy, -0.2), cellAt(w.xy)) * max(-n.z, 0.15);
            best = t; veil = vec3(0.0); dim = 1.0;
        }
        // wings: two thin sheets; still when it walks, a blur when it flies
        for (int s = -1; s <= 1; s += 2) {
            float tw = (0.15 - lo.z) / ld.z;
            if (tw < 0.0 || tw > best) continue;
            vec2 q = (lo + ld * tw).xy - vec2(0.05, 0.05 * float(s));
            float a = float(s) * mix(2.72 - 0.10 * sin(time_ * 9.0 + f) * step(0.8, sin(time_ * 0.9 + f * 3.0)), 1.75, b.air);
            q = mat2(cos(a), -sin(a), sin(a), cos(a)) * q;
            float wide = mix(0.115, 0.23, b.air), e = length((q - vec2(0.34, 0.0)) / vec2(0.34, wide)), in_ = smoothstep(1.0, 0.94, e);
            float vein = smoothstep(0.75, 1.0, abs(sin(q.x * 16.0 + q.y * 30.0))) * 0.20 + smoothstep(0.86, 0.97, e) * 0.5;
            veil += in_ * (vec3(0.16, 0.17, 0.20) + vein * vec3(0.45, 0.38, 0.28)) * mix(0.75, 0.42, b.air) * sunC; dim *= 1.0 - 0.22 * in_;
        }
    }
    return body * dim + veil;
}

vec3 scene(vec2 uv, float cam) {
    // four cameras, that travel along with the song
    float w = mod(cam, 4.0), slow = u_bar * 0.7854;
    float high = w == 0.0 ? 5.6 : (w == 1.0 ? 3.7 : (w == 2.0 ? 7.6 : 4.4)), lean = w == 0.0 ? 0.62 : (w == 1.0 ? 0.92 : (w == 2.0 ? 0.30 : 0.75)), roll = w == 0.0 ? 0.0 : (w == 1.0 ? 0.32 : (w == 2.0 ? -0.20 : -0.42));
    lean += 0.05 * sin(slow * 0.5); roll += 0.07 * sin(slow * 0.6 + 1.0); high -= 0.18 * after(u_kick_t, 6.0);
    vec3 at = vec3(look + vec2(0.0, 1.8), -0.2), ro = at + vec3(high * sin(lean) * sin(roll), -high * sin(lean) * cos(roll), high * cos(lean));
    vec3 fw = normalize(at - ro), rt = normalize(cross(fw, vec3(-sin(roll), cos(roll), 0.35))), up = cross(rt, fw), rd = normalize(fw * 1.75 + uv.x * rt + uv.y * up);
    if (flying()) {                                     // from the point of the comb the song has come to
        ro = vec3(look, 0.0) + flyEye(); fw = normalize(vec3(look, 0.0) + flyTo() - ro); rt = normalize(cross(fw, vec3(0.0, 0.0, 1.0))); up = cross(rt, fw);
        vec2 at_ = flyUv(uv, 1.75); rd = normalize(fw * 1.75 + at_.x * rt + at_.y * up);
    }
    if (rd.z > -0.02) return vec3(0.0);

    float t = max((0.62 - ro.z) / rd.z, 0.0), d = 0.0; bool hit = false; vec3 p;
    for (int i = 0; i < 96; i++) { p = ro + rd * t; d = map(p); if (d < 0.0012 * t) { hit = true; break; } t += d; if (t > 34.0) break; }
    p = ro + rd * t; map(p); float kd = kind, len_ = lengthwise;
    vec3 n = normalAt(p, 0.0016 * max(t * 0.4, 1.0)), v = -rd;
    ivec2 c = cellAt(p.xy); vec4 s = stateOf(c); vec2 o = p.xy - centre(c);
    float z = p.z - heave(p.xy), open_ = mix(smoothstep(-1.05, -0.02, z), 1.0, step(3.5, kd)), hole = kd == 1.0 || kd == 2.0 ? mix(0.35, 1.0, openOf(s.x)) : 1.0;
    // the sun and the shadow of the walls
    float sh = 1.0, q = 0.03;
    for (int i = 0; i < 12; i++) { float h = map(p + n * 0.012 + sun * q); sh = min(sh, 7.0 * h / q); q += clamp(h, 0.03, 0.14); if (sh < 0.02 || q > 1.1) break; }
    sh = clamp(sh, 0.0, 1.0);
    float under = 1.0;                                                         // the bees' shadows
    for (int i = 0; i < BEES; i++) { Bee b = beeAt(i); if (b.here < 0.02) continue; vec2 e = p.xy + sun.xy / sun.z * (b.at.z - p.z) - b.at.xy; under *= 1.0 - 0.75 * b.here * exp(-dot(e, e) * (9.0 / (1.0 + 2.0 * b.air))); }
    sh *= under;
    float df = max(dot(n, sun), 0.0) * sh, wrap = max(dot(n, sun) * 0.6 + 0.4, 0.0) * mix(sh, 1.0, 0.35), fres = pow(1.0 - max(dot(n, v), 0.0), 4.0);
    vec3 glow = through(p, c), sky = mix(vec3(0.05, 0.035, 0.05), vec3(0.16, 0.14, 0.17), n.z * 0.5 + 0.5) * open_ * mix(0.4, 1.0, under);
    vec3 own = noteColour(noteOfCell(c)); float inside = s.y * (0.18 + 0.95 * lv.x) + 0.85 * s.z;
    float grain = fbm(p * vec3(7.0, 7.0, 5.0));
    vec3 wax = mix(vec3(0.92, 0.50, 0.10), vec3(0.46, 0.20, 0.055), minor_) * (0.62 + 0.62 * grain) * mix(1.0, 0.45, smoothstep(0.55, 0.85, fbm(p * 1.3 + 9.0)));      // older wax is darker
    float bar_ = fract(u_bar), gx = (dot(p.xy - look, vec2(1.0, 0.0)) / 3.2) - (bar_ * 2.0 - 1.0), glint = after(u_tick_t, 8.0) * exp(-gx * gx * 5.0);
    float cold = after(u_snare_t, 6.0);
    vec3 col;
    if (kd < 0.5) {
        col = wax * (sunC * (1.15 * df + 0.16 * wrap * open_) + sky) + wax * glow * 1.9 + glow * 0.10;
        col += 0.22 * spec(n, rd, 26.0) * sh * sunC;
        col += cold * smoothstep(-0.10, 0.0, z) * vec3(0.55, 0.72, 0.95) * (0.14 + 0.9 * fres + 0.42 * max(n.z, 0.0));
    } else if (kd < 2.5) {
        vec3 skin = kd > 1.5 ? vec3(0.62, 0.34, 0.14) : mix(vec3(0.93, 0.86, 0.70), vec3(0.98, 0.93, 0.84), sin(len_ * 26.0) * 0.5 + 0.5);
        float gut = exp(-pow(fract(len_ * 8.0) - 0.5, 2.0) * 30.0);
        col = skin * (sunC * (0.55 * df + 0.42 * wrap) * open_ * hole + sky * 1.2) + skin * glow * 1.15;
        col += own * inside * (0.30 + 0.55 * fres + 0.12 * gut);
        col += (0.35 + 2.6 * glint) * spec(n, rd, 46.0) * (0.35 + 0.65 * sh) * sunC + 0.10 * fres + glint * fres * 0.5;
    } else if (kd < 3.5) {
        float deep = 0.6 + 0.4 * fbm(vec3(p.xy * 5.0 + n.xy * 2.0, 2.0));
        col = vec3(0.85, 0.34, 0.025) * deep * (sunC * (0.35 * df + 0.30 * wrap) + sky) + vec3(1.0, 0.45, 0.06) * glow * 0.9 + own * inside * 0.75 * deep;
        col += (0.9 + 3.5 * glint) * spec(n, rd, 160.0) * sunC * (0.3 + 0.7 * sh) + fres * vec3(0.32, 0.25, 0.20) + glint * vec3(0.55, 0.36, 0.12) * (0.25 + smoothstep(0.35, 0.47, hexD(o)));
    } else {
        // the lid lets the light of its cell out, and the shadow of who is in it
        float a0 = hash2(c, 5.0) * OA_TAU + 0.55 * lv.y * sin(time_ * 2.6 + hash2(c, 5.0) * 30.0), r = length(o), a = atan(o.y, o.x) - a0;
        float body_ = smoothstep(0.13, 0.06, abs(r - 0.21)) * smoothstep(-0.86, -0.55, cos(a - 0.3));
        vec3 lid = mix(vec3(0.80, 0.52, 0.22), vec3(0.42, 0.22, 0.09), minor_) * (0.65 + 0.55 * grain);
        col = lid * (sunC * (1.05 * df + 0.18 * wrap) + sky) + lid * glow * 0.9 + own * inside * 1.25 * (1.0 - 0.72 * body_) * (0.5 + 0.7 * max(n.z, 0.0));
        col += cold * vec3(0.55, 0.72, 0.95) * (0.10 + 0.6 * fres);
        float torn = s.x > 0.0 ? smoothstep(0.10, 0.0, r - 0.62 * openOf(s.x) * 0.95) : 0.0; col += torn * vec3(1.0, 0.75, 0.40) * cold * 0.7;
    }
    vec2 far = p.xy - look - vec2(0.0, 1.8);
    col *= 1.10 * exp(-max(length(far) - 3.4, 0.0) * 0.20);
    col = mix(col, vec3(0.050, 0.028, 0.030), 1.0 - exp(-max(t - high - 1.5, 0.0) * 0.10));
    if (lv.z > 0.01) col = bees(ro, rd, t, col);
    if (lv.w > 0.01) {                                                         // smoke, between us and the comb
        vec3 m = ro + rd * (t * 0.62); float f = fbm(vec3(m.xy * 0.55 - vec2(u_bar * 0.55, u_bar * 0.2), u_bar * 0.25)), g = fbm(vec3(m.xy * 1.2 + f * 1.8, u_bar * 0.4));
        float a = smoothstep(0.38, 0.85, 0.55 * f + 0.5 * g) * lv.w * 0.72;
        col = mix(col, vec3(0.40, 0.37, 0.40) * (0.6 + 0.6 * g) + 0.10 * through(vec3(p.xy, 0.0), c), a);
    }
    return col;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    lv = texelFetch(iChannel0, ivec2(1, WRAP), 0);
    look = travel(u_bar); time_ = u_bar * 4.0;                                 // everything alive moves in beats
    int v = int(u_chord + 0.5); minor_ = v > 0 && (v / 128) % 32 == 3 ? 1.0 : 0.0;
    sun = normalize(vec3(-0.55, 0.50, 0.95)); sunC = mix(vec3(1.25, 1.02, 0.78), vec3(0.88, 0.80, 0.80), minor_) * 0.80;
    float cam = u_cut > 0.0 ? floor((u_bar - u_from) / u_cut + 1e-4) : 0.0;
    int aa = int(clamp(u_fine, 1.0, 3.0) + 0.5);
    vec3 col = vec3(0.0); float short_ = min(iResolution.x, iResolution.y);
    for (int j = 0; j < aa; j++) for (int i = 0; i < aa; i++) {
        vec2 q = fragCoord + (vec2(float(i), float(j)) + 0.5) / float(aa) - 0.5;
        vec3 one = scene((2.0 * q - iResolution.xy) / short_ - vec2(0.0, flying() ? 0.0 : u_high), cam);
        col += one / (1.0 + 0.25 * max(one.r, max(one.g, one.b)));
    }
    col /= float(aa * aa);
    col = col * (2.35 * col + 0.05) / (col * (2.15 * col + 0.58) + 0.12);     // a film's curve
    col = pow(clamp(col, 0.0, 1.0), vec3(0.4545 * 1.62));
    vec2 vg = fragCoord / iResolution.xy - 0.5;
    col *= 1.0 - 0.75 * dot(vg, vg);
    fragColor = vec4(clamp(col, 0.0, 1.0) + (oaHash(fragCoord) - 0.5) / 255.0, 1.0);
}
