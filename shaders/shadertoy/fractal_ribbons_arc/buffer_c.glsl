// title: Fractal ribbons: the folded space
// iChannel0: buffer_a
// iChannel1: buffer_b

uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_high = 0.0;

const int AA = 2;
const int FOLDS = 6;
const float RUN = 1.90;           // how far the sound runs along a ribbon in a bar
const float THICK = 0.011;
const vec2 HOME = vec2(0.50, 0.62);   // where the ribbons start, from the middle

vec3 mirror[FOLDS];               // where each fold is: the newest last
float far_[FOLDS];
mat2 lie[RIBBONS];

vec3 hueOf(float h) {
    vec3 c = clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return 0.02 + 0.98 * pow(c, vec3(1.4));
}
vec3 noteHue(float note) { return hueOf(u_hue + mod(7.0 * (floor(note + 0.5) - floor(u_key + 0.5)) + 1200.0, 12.0) / 12.0); }
mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }

// each beat a new mirror slides in and folds everything once more; four beats later the oldest slides out
void setFolds() {
    float beat = max(u_bar, 0.0) * floor(u_steps + 0.5) / 4.0, i0 = floor(beat), f = fract(beat);
    float kick = exp(-7.0 * max(u_kick_t, 0.0)) * smoothstep(0.0, 0.03, u_kick_t);
    for (int i = 0; i < FOLDS; i++) {
        float age = float(FOLDS - 1 - i) + f, id = i0 - float(FOLDS - 1 - i), a = id * 2.3999632 + 0.4;
        mirror[i] = normalize(vec3(cos(a), sin(a), 0.26 * sin(id * 1.9)));
        float in_ = 1.0 - pow(1.0 - clamp(age / 0.55, 0.0, 1.0), 3.0), out_ = smoothstep(4.0, 6.0, age);
        far_[i] = mix(3.4, 0.50 + 0.10 * age, in_) + 3.2 * out_ * out_ + 0.10 * kick;
    }
    for (int k = 0; k < RIBBONS; k++) lie[k] = rot(float(k) * 0.6283 + 0.5 * sin(u_bar * TAU / 16.0 + float(k)));
}

vec3 fold(vec3 p) {
    p.xy = abs(p.xy) - HOME;      // everything is mirrored round the middle
    for (int i = 0; i < FOLDS; i++) p -= 2.0 * max(dot(p, mirror[i]) - far_[i], 0.0) * mirror[i];
    return p;
}

float ageAt(float u) { return abs(u) / RUN * PER_BAR; }
vec4 strip(int k, float u) { return texture(iChannel1, vec2(clamp(ageAt(u) - fract(moment()), 0.0, float(AGES) - 1.0) + 0.5, float(k) + 0.5) / iResolution.xy); }

// ribbon k: where p is on it (along, across, through)
vec3 on(int k, vec3 q, out vec4 s) {
    q.xy = lie[k] * q.xy;
    s = strip(k, q.x);
    float w = float(k), ph = u_bar * TAU / 4.0;
    q.y -= 0.24 * sin(q.x * 1.7 + w * 1.7 + ph);
    q.z -= (w - 2.0) * 0.17 + 0.20 * cos(q.x * 1.3 + w * 2.3 - ph);
    q.yz = rot(s.y) * q.yz;
    return q;
}
float ribbon(vec3 l, vec4 s) {
    float thick = THICK + 0.016 * s.w * s.z;
    vec2 d = abs(l.yz) - vec2(s.x, 0.0);
    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - thick;
}
float map(vec3 p, out int which) {
    p = fold(p);
    float best = 1e3; which = 0;
    for (int k = 0; k < RIBBONS; k++) {
        vec4 s;
        vec3 l = on(k, p, s);
        float d = ribbon(l, s);
        if (d < best) { best = d; which = k; }
    }
    return best;
}
float map(vec3 p) { int w; return map(p, w); }

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
vec3 sky(vec3 d) {                // the lamps the glass mirrors: long soft tubes
    float a = smoothstep(0.10, 0.0, abs(d.y - 0.55)) * smoothstep(0.9, 0.2, abs(d.x)), b = smoothstep(0.05, 0.0, abs(d.x + 0.6)) * smoothstep(0.9, 0.1, abs(d.y));
    return vec3(1.0, 0.98, 0.95) * (a + 0.7 * b) + 0.04 * max(d.y, 0.0);
}

// the colour of ribbon k at l
vec3 skin(int k, vec3 l, vec4 s, float px) {
    float v = clamp(l.y / max(s.x + THICK, 1e-3), -1.0, 1.0), age = clamp(ageAt(l.x) - fract(moment()), 0.0, float(AGES) - 1.0), m = floor(moment()) - floor(age + 0.5);
    vec4 notes = texelFetch(iChannel0, cell(m, 0), 0), chord = texelFetch(iChannel0, cell(m, 1), 0);
    vec4 before = texelFetch(iChannel0, cell(m - 4.0, 0), 0), next = texelFetch(iChannel0, cell(min(m + 4.0, floor(moment())), 0), 0);
    if (floor(before.x + 0.5) == floor(next.x + 0.5)) notes.x = next.x;           // a slip shorter than a thirty-second isn't a note
    if (floor(before.z + 0.5) == floor(next.z + 0.5)) notes.z = next.z;
    float run = (l.x < 0.0 ? 1.0 : 0.0) * 17.0 + ageAt(l.x) - moment();      // printed on the sound: it runs with it
    // fine threads of light along it
    float fine = smoothstep(0.030, 0.006, px / max(s.x, 0.02));
    float broad = noise(vec2(v * 5.0 + float(k) * 7.0, run * 0.040)), thin = noise(vec2(v * 30.0 + float(k) * 13.0, run * 0.055));
    float silk = 0.16 + 1.7 * pow(broad, 2.6) + fine * 1.9 * pow(thin, 5.0), spark = fine * pow(thin, 9.0) * 2.2 + 0.5 * pow(broad, 8.0);
    vec3 c0 = noteHue(noteOf(chord.x, 0)), c1 = noteHue(noteOf(chord.x, 1)), c2 = noteHue(noteOf(chord.x, 2)), col, white = vec3(1.0, 0.98, 0.95);
    float f = clamp(px / max(s.x, 0.02), 0.02, 0.5), edge = smoothstep(0.80, 0.98, abs(v));
    if (k == 0) col = noteHue(notes.x) * silk + white * s.z * smoothstep(0.24, 0.0, abs(v)) * 1.1;                                       // the voice: a white-hot middle
    else if (k == 1) col = noteHue(notes.z) * silk * (0.75 + 0.5 * smoothstep(-f, f, abs(abs(v) - 0.5) - 0.14));                       // the bass: two rails
    else if (k == 2) {                                                                                                               // the guitar: its three notes side by side
        float x = (v + 1.0) * 1.5, i = clamp(floor(x), 0.0, 2.0), gap = smoothstep(0.02, 0.05 + f, min(x - i, i + 1.0 - x));
        col = (i < 0.5 ? c0 : i < 1.5 ? c1 : c2) * silk * gap;
    } else if (k == 3) {                                                                                                             // the organ: slats across, note after note
        float x = run / 6.0, i = mod(floor(x), 3.0), gap = smoothstep(0.0, 0.10, abs(fract(x) - 0.5) * -1.0 + 0.42);
        col = (i < 0.5 ? c0 : i < 1.5 ? c1 : c2) * (0.30 + 0.75 * gap) * silk;
    } else {                                                                                                                         // the drums: black and white
        float checks = smoothstep(-0.12, 0.12, sin(run * TAU / 4.0) * sin((v + 1.0) * TAU * 0.75));
        col = white * mix(0.16 + 0.84 * checks, 1.0, s.w) * (0.10 + 1.3 * s.z);
    }
    float light = k == 4 ? 1.0 : 0.20 + 1.9 * s.z;
    if (k < 4) col += (0.5 * white + 0.5 * col) * spark;
    col = col * light * (1.0 - 0.55 * edge) + (0.8 * col + 0.35 * white * step(float(k), 3.5) * dot(col, vec3(0.4))) * edge * 1.5 * light;
    return col + (k == 4 ? white : 0.55 * white + 0.45 * col) * s.w * (k == 4 ? 1.1 : 1.5) * (0.35 + s.z);                              // the kick runs along all of them
}

vec3 look(vec2 uv, float px) {
    float a = u_bar * TAU / 16.0;
    vec3 eye = vec3(0.42 * sin(a), 0.26 * sin(a * 2.0), -3.3), fwd = normalize(-eye), side = normalize(cross(vec3(0.12 * sin(a), 1.0, 0.0), fwd)), up = cross(fwd, side);
    vec3 dir = normalize(fwd * 1.9 + side * uv.x + up * uv.y), col = vec3(0.0);
    float t = 0.9, d = 0.0, through = 1.0;
    int which = 0;
    for (int bounce = 0; bounce < 2; bounce++) {
        bool hit = false;
        float near = 1e3, nearT = 0.0; int nearK = 0;
        int steps_ = bounce == 0 ? 150 : 40;
        for (int i = 0; i < steps_; i++) {
            d = map(eye + dir * t, which);
            if (d < near) { near = d; nearT = t; nearK = which; }
            if (d < 0.0006 * t + 0.0004) { hit = true; break; }
            t += d * 0.5;
            if (t > 7.5) break;
        }
        float fog = exp(-0.30 * max(bounce == 0 ? t - 2.2 : t, 0.0));
        if (!hit) {
            if (bounce == 0 && near < 0.25) {                                  // light that spills past a ribbon's edge
                vec4 s; vec3 l = on(nearK, fold(eye + dir * nearT), s);
                l.y = 0.3 * s.x;
                col += skin(nearK, l, s, 1.0) * (exp(-near * 85.0) * 0.45 + exp(-near * 22.0) * 0.06) * (nearK == 4 ? 0.3 : 1.0) * exp(-0.30 * max(nearT - 2.2, 0.0));
            }
            col += through * (bounce == 0 ? vec3(0.0) : sky(dir) * 0.8);
            break;
        }
        vec3 p = eye + dir * t, q = fold(p);
        vec2 e = vec2(1.0, -1.0) * 0.0012;
        vec3 n = normalize(e.xyy * map(p + e.xyy) + e.yyx * map(p + e.yyx) + e.yxy * map(p + e.yxy) + e.xxx * map(p + e.xxx));
        vec4 s;
        map(p, which);
        vec3 l = on(which, q, s);
        float face = max(dot(n, -dir), 0.0), fres = 0.06 + 0.94 * pow(1.0 - face, 5.0), open = clamp(map(p + n * 0.12) / 0.12, 0.0, 1.0);
        vec3 body = skin(which, l, s, px * t / 1.9 / max(face, 0.15));
        body *= (0.35 + 0.65 * face) * (0.35 + 0.65 * open);
        col += through * fog * (body + sky(reflect(dir, n)) * (0.10 + 0.6 * fres) * open);
        through *= fog * fres * 0.7;
        if (through < 0.03) break;
        eye = p + n * 0.004; dir = reflect(dir, n); t = 0.02;
    }
    return col;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    setFolds();
    float half_ = 0.5 * min(iResolution.x, iResolution.y);
    vec3 col = vec3(0.0);
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        col += min(look((fragCoord + o - 0.5 * iResolution.xy) / half_ - vec2(0.0, u_high), 1.0 / half_), 3.0);
    }
    fragColor = vec4(col / float(AA * AA), 1.0);
}
