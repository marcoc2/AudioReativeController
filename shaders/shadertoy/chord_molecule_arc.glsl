// title: Chord molecule (a note is an atom, an interval is a bond)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: the chord being played as a molecule (motif from Pai Lactobacillus's Visual Therapy
//        14.2: op-art spheres joined by rainbow rods; written from scratch, patterns in
//        shaders/lib/opart.glsl). Every sounding note is an atom, with its pitch class's own
//        black and white pattern, bigger the lower it is. Every pair is joined by a rod, the
//        interval between them: its colour is the kind of interval (octave white, fifth
//        and fourth blue-green, major third yellow, minor third violet, major second orange,
//        minor second pink, tritone red) and its length the square root of its semitones, which
//        is what lets four notes stand in space with all six lengths true and each atom's height
//        in proportion to its pitch. A minor and a major triad are mirror images. When a new
//        chord is struck the old one's bonds snap and it drifts off to hang behind the new one,
//        the last three always in sight.
//          u_now        the chord struck last, packed ({struck: <notes>, part: notes})
//          u_was1       the chord before it ({struck: .., part: notes, ago: 1})
//          u_was2       two before (ago: 2)
//          u_was3       three before (ago: 3)
//          u_was4       four before (ago: 4): seen leaving
//          u_since      seconds since the chord was struck ({struck: .., part: since}): it springs
//                       out and the others move back
//          u_count      chords struck so far ({struck: .., part: count}): where each one drifts to
//          u_level      1 while the chord is held, 0 once let go ({struck: .., part: level}): the
//                       bonds part and the atoms go dim
//          u_root       the chord's root, 0..11 (chord: part: root): the atom the kick's light
//                       leaves from; -1 the lowest note
//          u_tension    0..1: how hard the bonds shake (chord: part: tension); a dissonant
//                       interval's own bond shakes a little anyway
//          u_kick       pulse 1 -> 0: a light runs from the root along every bond, the atoms swell
//          u_snare      pulse 1 -> 0: black for white, spreading outward through the atoms
//          u_hat        pulse 1 -> 0: the dots all round swell
//          u_orbit      the camera round the molecule, in bars ({bar: {steady: true}})
//          u_lap        bars the camera takes to go once round
//          u_high       how far up the frame the molecule sits, in half its short side
//          u_spin       the atoms' own turning, in turns
//          u_hue        the colour round the atoms' edges and between the panels behind, 0..1
//                       round the wheel (harmony:)
//          u_back       0..1: how bright the op-art all round is (some panels in the colour of u_hue)

#include "opart.glsl"
#include "fly.glsl"

uniform float u_now = 410036.0;
uniform float u_was1 = 12855.0;
uniform float u_was2 = 537136.0;
uniform float u_was3 = 406066.0;
uniform float u_was4 = 16825.0;
uniform float u_since = 10.0;
uniform float u_count = 5.0;
uniform float u_level = 1.0;
uniform float u_root = -1.0;
uniform float u_tension = 0.0;
uniform float u_kick = 0.0;
uniform float u_snare = 0.0;
uniform float u_hat = 0.0;
uniform float u_orbit = 0.0;
uniform float u_lap = 4.0;
uniform float u_high = 0.0;
uniform float u_spin = 0.0;
uniform float u_hue = 0.6;
uniform float u_back = 0.42;

const int MOLS = 5;           // the chord now and the four before it
const float ROD = 0.085;
const float LENS = 1.7;       // focal length, in half the frame's short side
const float FAR = 24.0;
const int AA = 2;             // samples a pixel, each way

// the molecules, set once a frame in build(): atoms m * 4 .. m * 4 + 3
int num[MOLS], rootAt;
int pitchOf[MOLS * 4];
vec4 atom[MOLS * 4];          // place, radius
vec3 heart[MOLS];
float bound[MOLS], bond[MOLS], slot[MOLS];
float dist;                   // the camera's, from the molecule
vec3 ro, eyeR, eyeU, eyeF;    // the camera: place, right, up, forward

float hash1(float n) { return fract(sin(n * 12.9898) * 43758.5453); }

// the interval between two notes, folded into 0..6: 0 octave .. 5 fourth and fifth, 6 tritone
int kindOf(int semitones) { int k = semitones % 12; return k > 6 ? 12 - k : k; }

float harsh(int k) { return k == 1 ? 1.0 : k == 6 ? 0.8 : k == 2 ? 0.45 : 0.0; }

vec3 hueOf(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0); }

float intervalHue(int k) {
    return k == 1 ? 0.90 : k == 2 ? 0.07 : k == 3 ? 0.76 : k == 4 ? 0.15 : k == 5 ? 0.48 : 0.0;
}

void place(int m, float packed_) {
    int v = int(packed_ + 0.5), p[4], n = 0;
    float s = m == 0 ? 0.0 : float(m) - 1.0 + (1.0 - exp(-5.0 * max(u_since, 0.0)) );
    slot[m] = s;
    num[m] = 0;
    heart[m] = vec3(0.0);
    bound[m] = 0.0;
    bond[m] = m == 0 ? u_level : smoothstep(0.1, 0.9, s);
    if (v <= 0 || s > 3.98) return;
    int step1 = (v / 128) % 32, step2 = (v / 4096) % 32, step3 = (v / 131072) % 32;
    p[0] = v % 128; n = 1;
    if (step1 > 0) { p[1] = p[0] + step1; n = 2; }
    if (n == 2 && step2 > 0) { p[2] = p[1] + step2; n = 3; }
    if (n == 3 && step3 > 0) { p[3] = p[2] + step3; n = 4; }
    // each note a step of sqrt(semitones) along an axis of its own from the one below, so any two
    // are sqrt(their interval) apart; then the bass-to-top line is stood upright, and every
    // atom's height is its pitch
    vec3 at[4], top = vec3(0.0);
    at[0] = vec3(0.0);
    if (n > 1) at[1] = vec3(sqrt(float(step1)), 0.0, 0.0);
    if (n > 2) at[2] = at[1] + vec3(0.0, sqrt(float(step2)), 0.0);
    if (n > 3) at[3] = at[2] + vec3(0.0, 0.0, sqrt(float(step3)));
    top = at[n - 1];
    vec3 y = n > 1 ? normalize(top) : vec3(0.0, 1.0, 0.0);
    vec3 x = abs(y.z) < 0.9 ? normalize(vec3(0.0, 0.0, 1.0) - y * y.z) : normalize(vec3(1.0, 0.0, 0.0) - y * y.x);
    vec3 z = cross(x, y), mid = vec3(0.0);
    for (int i = 0; i < n; i++) at[i] = vec3(dot(at[i], x), dot(at[i], y), dot(at[i], z));
    for (int i = 0; i < n; i++) mid += at[i] / float(n);
    mid.y = 0.5 * at[n - 1].y;
    // where it hangs: the chord now in the middle, each older one deeper behind it, at one of four
    // places round the frame, taken in turn, so those in sight never share one
    float id = u_count - float(m), out_ = smoothstep(0.0, 1.0, s), deep = 1.4 * s;
    float way = radians(mod(id, 4.0) < 0.5 ? 152.0 : mod(id, 4.0) < 1.5 ? 38.0 : mod(id, 4.0) < 2.5 ? 212.0 : -30.0);
    vec2 shape = iResolution.xy / min(iResolution.x, iResolution.y);
    vec2 off = vec2(cos(way), sin(way)) * shape * 0.78 * (dist + deep) / LENS * out_;
    off += 0.16 * out_ * vec2(sin(iTime * 0.5 + id * 2.1), cos(iTime * 0.41 + id));
    heart[m] = eyeR * off.x + eyeU * off.y + eyeF * deep;
    float size = mix(1.0, 0.72, out_) * (1.0 - smoothstep(3.1, 3.98, s));
    float turn = 1.5 * s + 0.35 * iTime * out_, c = cos(turn), sn = sin(turn), most = 0.0;
    for (int i = 0; i < n; i++) {
        vec3 q = at[i] - mid;
        q.xz = mat2(c, sn, -sn, c) * q.xz;
        float r = 0.5 * exp2(-float(p[i] - 62) / 26.0);
        if (m == 0) {                                                   // it springs out, bass first
            float a = max(u_since - 0.045 * float(i), 0.0) / 0.45;
            r *= 1.0 - exp(-6.0 * a) * cos(9.0 * a);
            r *= 1.0 + 0.16 * u_kick * u_kick;
        }
        atom[m * 4 + i] = vec4(heart[m] + q * size, clamp(r, 0.0, 0.85) * size);
        pitchOf[m * 4 + i] = p[i];
        most = max(most, length(q) * size + r * size);
    }
    num[m] = n;
    bound[m] = most + 0.25;
}

// how far the camera stands to hold a chord: the wider its bass-to-top interval, the further
float room(float packed_) {
    int v = int(packed_ + 0.5);
    return clamp(1.45 * sqrt(float((v / 128) % 32 + (v / 4096) % 32 + (v / 131072) % 32)), 4.4, 9.0);
}

void camera() {
    dist = mix(room(u_was1), room(u_now), 1.0 - exp(-5.0 * max(u_since, 0.0))) - 0.4 * u_kick * u_kick;
    float a = OA_TAU * u_orbit / max(u_lap, 0.01), lift = 0.10 + 0.16 * sin(iTime * 0.37), roll = 0.10 * sin(iTime * 0.23);
    ro = vec3(sin(a) * cos(lift), sin(lift), -cos(a) * cos(lift)) * dist;
    eyeF = normalize(-ro);
    vec3 r = normalize(cross(vec3(0.0, 1.0, 0.0), eyeF)), up = cross(eyeF, r);
    eyeR = r * cos(roll) + up * sin(roll);
    eyeU = up * cos(roll) - r * sin(roll);
    if (flying()) { ro = flyEye(); eyeF = normalize(flyTo() - ro); eyeR = normalize(cross(vec3(0.0, 1.0, 0.0), eyeF)); eyeU = cross(eyeF, eyeR); }
}

void build() {
    for (int i = 0; i < MOLS * 4; i++) { atom[i] = vec4(0.0); pitchOf[i] = 0; }
    place(0, u_now); place(1, u_was1); place(2, u_was2); place(3, u_was3); place(4, u_was4);
    rootAt = 0;
    int root = int(floor(u_root + 0.5));
    if (root >= 0) for (int i = num[0] - 1; i >= 0; i--) if (pitchOf[i] % 12 == root % 12) rootAt = i;
}

// a bond of molecule m from atom i up to j: the distance to it, and where along it (h)
float rod(vec3 p, int m, int i, int j, out float h) {
    vec3 a = atom[m * 4 + i].xyz, b = atom[m * 4 + j].xyz, ab = b - a;
    float len2 = max(dot(ab, ab), 1e-6);
    h = clamp(dot(p - a, ab) / len2, 0.0, 1.0);
    float half_ = 0.5 * bond[m], at = h < 0.5 ? min(h, half_) : max(h, 1.0 - half_);    // parted in the middle
    float thick = ROD * (m == 0 ? 1.0 : 0.6 * (1.0 - smoothstep(3.0, 3.9, slot[m])));
    if (m == 0) {
        at = min(at, clamp((u_since - 0.05 - 0.05 * float(j)) / 0.18, 0.0, 1.0));       // grown from the lower note
        float shake = 0.035 * harsh(kindOf(pitchOf[j] - pitchOf[i])) + 0.11 * u_tension;
        vec3 side = normalize(cross(ab, vec3(0.31, 0.2, 0.93)));
        p -= side * shake * sin(3.14159265 * at) * sin(iTime * 43.0 + float(i * 3 + j) * 1.7);
    }
    if (half_ < 0.02) return 1e3;
    h = at;
    return length(p - a - ab * at) - thick;
}

// the nearest thing: what is a molecule * 16 + an atom (0..3), or + 4 + 4 * i + j for a bond
float map(vec3 p, out int what, out float h) {
    float d = 1e3;
    what = -1; h = 0.0;
    for (int m = 0; m < MOLS; m++) {
        if (num[m] == 0) continue;
        float far = length(p - heart[m]) - bound[m];
        if (far > 0.4) { if (far < d) { d = far; what = -1; } continue; }
        for (int i = 0; i < num[m]; i++) {
            vec4 a = atom[m * 4 + i];
            float da = length(p - a.xyz) - a.w;
            if (da < d) { d = da; what = m * 32 + i; }
            for (int j = i + 1; j < num[m]; j++) {
                float at, dr = rod(p, m, i, j, at);
                if (dr < d) { d = dr; what = m * 32 + 4 + 4 * i + j; h = at; }
            }
        }
    }
    return d;
}

float mapd(vec3 p) { int w; float h; return map(p, w, h); }

vec3 normalAt(vec3 p) {
    vec2 e = vec2(0.002, -0.002);
    return normalize(e.xyy * mapd(p + e.xyy) + e.yyx * mapd(p + e.yyx) + e.yxy * mapd(p + e.yxy) + e.xxx * mapd(p + e.xxx));
}

float swapAt(float r) {                                                 // the snare's shell, going out
    if (u_snare <= 0.0) return 0.0;
    float head = (1.0 - u_snare) * 15.0;
    return smoothstep(head - 5.5, head - 5.0, r) * (1.0 - smoothstep(head, head + 0.4, r));
}

// a pitch class's own pattern on the ball: n its way out from the middle, turned with the ball
float skin(int pc, vec3 n, float w) {
    vec2 uv = n.xy / (1.0 + abs(n.z));                                  // -1..1 on each half, rings round its pole
    // C rings, C# QR, D stripes, D# hexagons, E zigzag, F meander, F# squares, G checker,
    // G# fine stripes, A dots, A# fine zigzag, B fine rings
    if (pc == 0 || pc == 11) return 0.5 + 0.5 * oaWave(length(uv) * (pc == 0 ? 2.5 : 4.5) + 0.25, w * (pc == 0 ? 2.5 : 4.5));
    int id = pc == 1 ? 7 : pc == 2 || pc == 8 ? 1 : pc == 3 ? 8 : pc == 4 || pc == 10 ? 3 : pc == 5 ? 6 : pc == 6 ? 5 : pc == 7 ? 0 : 2;
    float k = pc == 1 ? 1.0 : pc == 2 ? 1.9 : pc == 3 ? 1.0 : pc == 4 ? 2.0 : pc == 5 ? 1.5 : pc == 6 ? 1.0
            : pc == 7 ? 2.0 : pc == 8 ? 3.2 : pc == 9 ? 2.5 : 3.2;
    return opart(id, uv * k + 0.5, 0.0, vec2(w * k));
}

// the op-art all round, by direction: a cube's faces, three panels by three on each
vec3 around(vec3 rd, float px) {
    vec3 a = abs(rd);
    float face;
    vec2 uv;
    if (a.x >= a.y && a.x >= a.z) { uv = rd.zy / a.x; face = rd.x > 0.0 ? 0.0 : 1.0; }
    else if (a.y >= a.z) { uv = rd.xz / a.y; face = rd.y > 0.0 ? 2.0 : 3.0; }
    else { uv = rd.xy / a.z; face = rd.z > 0.0 ? 4.0 : 5.0; }
    vec2 g = (uv * 0.5 + 0.5) * 3.0, tile = floor(g), q = g - tile - 0.5;
    float w = px * 1.5 * 1.6, rim = 0.5 - max(abs(q.x), abs(q.y));
    float deal = hash1(dot(tile, vec2(3.7, 9.1)) + face * 27.3);
    int id = deal < 0.42 ? 2 : deal < 0.62 ? 0 : deal < 0.78 ? 3 : deal < 0.9 ? 1 : 5;
    float cells = id == 5 ? 1.0 : 4.0;
    float ink = opart(id, q * cells + 0.5 * cells, id == 2 ? 0.9 * u_hat : id == 5 ? iTime * 0.4 : iTime * 0.15, vec2(w * cells));
    ink = mix(ink, 1.0 - ink, swapAt(11.0));
    float tint = hash1(deal * 91.7 + 4.0) < 0.34 ? 1.0 : 0.0;
    vec3 col = ink * u_back * mix(vec3(1.0), 0.25 + 1.5 * hueOf(u_hue + 0.08 * q.x), tint);
    float band = clamp(0.5 + (0.055 - rim) / max(w, 1e-4), 0.0, 1.0);
    return mix(col, foil(rim * 9.0 + (q.x + q.y) * 0.5, u_hue, 0.2) * (1.9 * u_back), band);
}

vec3 look(vec3 rd, float px) {
    float t = 0.0, h = 0.0, d = 1.0;
    int what = -1;
    for (int i = 0; i < 90; i++) {
        d = map(ro + rd * t, what, h);
        if ((d < 0.0007 * (1.0 + t) && what >= 0) || t > FAR) break;
        t += max(d, 0.0005) * (what < 0 ? 1.0 : 0.9);
    }
    vec3 back = around(rd, px);
    if (t > FAR || what < 0) return back;
    int m = what / 32, part = what - m * 32;
    vec3 p = ro + rd * t, v = -rd, sun = normalize(vec3(0.35, 0.8, 0.3) + 0.6 * v);
    vec3 n = part < 4 ? normalize(p - atom[m * 4 + part].xyz) : normalAt(p);
    float facing = max(dot(n, v), 0.0), lit = 0.5 + 0.5 * max(dot(n, sun), 0.0);
    float ao = 0.45 + 0.55 * clamp(mapd(p + n * 0.22) / 0.22, 0.0, 1.0);
    // what a small round thing mirrors is squeezed: the smaller it is, the softer it is drawn
    float bend = part < 4 ? atom[m * 4 + part].w : ROD;
    vec3 mirror_ = around(reflect(rd, n), px * 2.5 * t / max(bend * facing, 0.01)) / max(u_back, 0.2);
    float shine = pow(max(dot(reflect(rd, n), sun), 0.0), 60.0);
    float now = m == 0 ? 1.0 : 0.0, held = m == 0 ? 0.42 + 0.58 * u_level : 0.9 - 0.12 * slot[m];
    float run = 1.0 - u_kick;                                           // the kick's light, on its way from the root
    vec3 col;
    if (part < 4) {
        int k = m * 4 + part, pc = pitchOf[k] % 12;
        vec3 q = n;
        float a = OA_TAU * (u_spin + 0.13 * float(part)) , tilt = 0.6 + 0.5 * float(part);
        q.xz = mat2(cos(a), sin(a), -sin(a), cos(a)) * q.xz;
        q.yz = mat2(cos(tilt), sin(tilt), -sin(tilt), cos(tilt)) * q.yz;
        float w = 0.6 * t * px / max(atom[k].w, 1e-3) / max(facing, 0.12);
        float ink = skin(pc, q, w), swap = swapAt(length(p));
        ink = mix(ink, 1.0 - ink, swap);
        col = vec3(0.02 + 0.95 * ink) * lit * ao * held;
        float struck = now * exp(-5.0 * u_since);
        float reach = part == rootAt ? exp(-run * 5.0) : exp(-pow((run * 2.6 - 1.15) / 0.3, 2.0));
        col += foil(0.5 * facing + 0.3, u_hue, 0.16) * pow(1.0 - facing, 2.5) * (0.75 * held + struck);
        col = mix(col, vec3(1.0), clamp(0.55 * struck + 0.6 * now * reach * step(0.001, u_kick), 0.0, 0.85));
        col += 0.02 * mirror_ * held + 0.6 * shine * held;
    } else {
        int i = (part - 4) / 4, j = part - 4 - 4 * i, kind = kindOf(pitchOf[m * 4 + j] - pitchOf[m * 4 + i]);
        vec3 c = kind == 0 ? mix(vec3(1.0), hueOf(h * 2.0), 0.18) : hueOf(intervalHue(kind) + 0.11 * (2.0 * h - 1.0));
        float along_ = i == rootAt ? h : j == rootAt ? 1.0 - h : 1.0 + min(h, 1.0 - h);
        float light = now * step(0.001, u_kick) * exp(-pow((run * 2.6 - along_) / 0.16, 2.0));
        col = c * (0.55 + 0.6 * lit) * (0.6 + 0.4 * ao) * (m == 0 ? 0.5 + 0.6 * u_level : held);
        col += 0.12 * mirror_ * held + 0.5 * shine;
        col = mix(col, vec3(1.0), clamp(light, 0.0, 1.0)) + c * light * 0.5;
    }
    return mix(back, col, exp(-pow(t / 17.0, 4.0)));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    camera();
    build();
    float half_ = 0.5 * min(iResolution.x, iResolution.y), px = 1.0 / (half_ * LENS * float(AA));
    vec3 col = vec3(0.0);
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        vec2 uv = (fragCoord + o - 0.5 * iResolution.xy) / half_ - vec2(0.0, flying() ? 0.0 : u_high);
        uv = flyUv(uv, LENS);
        col += clamp(look(normalize(eyeF * LENS + eyeR * uv.x + eyeU * uv.y), px), 0.0, 1.0);
    }
    fragColor = vec4(col / float(AA * AA), 1.0);
}
