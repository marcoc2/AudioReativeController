// The cubes: where each one is now, between its place in the word that sounds and its place in the one that comes.

const float CRASH = 9.0;                // how far a crash throws the word apart, in cubes
const float PUFF = 0.17;                // how far a kick opens it
const float JUMP = 1.7;                 // how far a column jumps on its step

// the letters, five wide, a row in each number, top first: A..G seven high, the signs five
const int LETTER[49] = int[49](31,17,17,31,17,17,17,  30,17,17,30,17,17,30,  31,16,16,16,16,16,31,  30,17,17,17,17,17,30,
                               31,16,16,30,16,16,31,  31,16,16,30,16,16,16,  31,16,16,23,17,17,31);
// 0 #  1 b  2 m  3 7  4 M  5 5  6 o  7 +  8 s  9 4  10 2  11 6  12 9
const int SIGN[65] = int[65](10,31,10,31,10,  16,16,30,18,30,  31,21,21,21,21,  31,1,2,4,4,  17,27,21,17,17,  31,16,30,1,30,
                             14,10,14,0,0,  0,4,14,4,0,  15,16,14,1,30,  18,18,31,2,2,  30,1,14,16,31,  31,16,31,17,31,  31,17,31,1,31);
const int SHARP[12] = int[12](2,2,3,3,4,5,5,6,6,0,0,1);         // the letter (A = 0) of each note, spelt with sharps
const int FLAT[12] = int[12](2,3,3,4,4,5,6,6,0,0,1,1);
const int BLACK = 1354;                 // the notes that need a sign: 1 3 6 8 10

struct Word { int letter, sign_, tail[3], cols; float seed; int root; };

// what a set of notes over a root is called: up to three signs, -1 none. False: no name for it
bool named(int have, out int tail[3]) {
    tail = int[3](-1, -1, -1);
    if (have == 145) return true;                                                                  // major
    if (have == 137) { tail[0] = 2; return true; }                                                  // m
    if (have == 73) { tail[0] = 6; return true; }                                                   // dim
    if (have == 273) { tail[0] = 7; return true; }                                                  // aug
    if (have == 129) { tail[0] = 5; return true; }                                                  // 5
    if (have == 133) { tail[0] = 8; tail[1] = 10; return true; }                                    // sus2
    if (have == 161) { tail[0] = 8; tail[1] = 9; return true; }                                     // sus4
    if (have == 1169 || have == 1041) { tail[0] = 3; return true; }                                 // 7
    if (have == 2193 || have == 2065) { tail[0] = 3; tail[1] = 4; return true; }                    // 7M
    if (have == 1161 || have == 1033) { tail[0] = 2; tail[1] = 3; return true; }                    // m7
    if (have == 2185) { tail = int[3](2, 3, 4); return true; }                                      // m7M
    if (have == 1097) { tail[0] = 6; tail[1] = 3; tail[2] = 1; return true; }                       // half-diminished
    if (have == 585) { tail[0] = 6; tail[1] = 3; return true; }                                     // dim7
    if (have == 657) { tail[0] = 11; return true; }                                                 // 6
    if (have == 649) { tail[0] = 2; tail[1] = 11; return true; }                                    // m6
    if (have == 1185) { tail = int[3](3, 8, 9); return true; }                                      // 7sus4
    if (have == 149) { tail[0] = 12; return true; }                                                 // add9
    if (have == 141) { tail[0] = 2; tail[1] = 12; return true; }                                    // m add9
    if (have == 1) return true;
    return false;
}

Word wordOf(float packed_) {
    Word w;
    w.root = -1; w.tail = int[3](-1, -1, -1);
    for (int r = 0; r < 4 && w.root < 0; r++) {                     // the lowest note is the root, unless only another makes sense
        int n = noteOf(packed_, r), have = 0;
        if (n < 0) break;
        for (int k = 0; k < 4; k++) { int m = noteOf(packed_, k); if (m >= 0) have |= 1 << ((m - n + 120) % 12); }
        if (named(have, w.tail)) w.root = n % 12;
    }
    if (w.root < 0) { w.root = max(noteOf(packed_, 0), 0) % 12; w.tail = int[3](-1, -1, -1); }
    bool signed_ = ((BLACK >> w.root) & 1) == 1;
    w.letter = u_flats > 0.5 ? FLAT[w.root] : SHARP[w.root];
    w.sign_ = signed_ ? (u_flats > 0.5 ? 1 : 0) : -1;
    int n = 0;
    for (int k = 0; k < 3; k++) if (w.tail[k] >= 0) n++;
    w.cols = 10 + max(signed_ ? 6 : 0, 6 * n);
    w.seed = mod(packed_, 977.0);
    return w;
}

// the want-th place of a word: xyz and size; w = 0: the word has fewer. Which part it is of: 0 the letter, 1 its sign, 2 the rest
vec4 place(Word w, int want, out int part) {
    int n = 0;
    float mid = 0.5 * float(w.cols);
    part = 0;
    for (int c = 0; c < 35; c++) {
        if (((LETTER[w.letter * 7 + c / 5] >> (4 - c % 5)) & 1) == 0) continue;
        vec2 at = vec2(float(c % 5) * 2.0 + 1.0 - mid, 6.0 - float(c / 5) * 2.0);
        if (hash1(float(c) + w.seed) < 0.34) {                      // one big cube, or eight
            if (n == want) return vec4(at, 0.0, 2.0);
            n++;
        } else {
            if (want < n + 8) { int k = want - n; return vec4(at + vec2(k & 1, (k >> 1) & 1) - 0.5, float(k >> 2) - 0.5, 1.0); }
            n += 8;
        }
    }
    for (int g = 0; g < 4; g++) {
        int s = g == 0 ? w.sign_ : w.tail[g - 1];
        if (s < 0) continue;
        part = g == 0 ? 1 : 2;
        for (int c = 0; c < 25; c++) {
            if (((SIGN[s * 5 + c / 5] >> (4 - c % 5)) & 1) == 0) continue;
            if (want < n + 2) {
                float x = 11.5 + float(c % 5) + (g > 1 ? 6.0 * float(g - 1) : 0.0) - mid;
                return vec4(x, (g == 0 ? 6.5 : -2.5) - float(c / 5), float(want - n) - 0.5, 1.0);
            }
            n += 2;
        }
    }
    return vec4(0.0);
}

struct Pose { vec3 at; float size; vec4 q; float in_, note, across; };

// where a cube with no place in the word drifts: behind it, and round it
Pose loose(int i) {
    Pose p;
    float f = float(i), a = f * 2.3999632 + 0.16 * TAU * u_bar / 4.0 * (hash1(f) < 0.5 ? 1.0 : -1.0), near = step(hash1(f + 71.0), 0.22);
    float r = mix(3.0 + 15.0 * sqrt(hash1(f + 13.0)), 12.5 + 4.0 * hash1(f + 13.0), near);
    p.at = vec3(r * cos(a), 1.25 * r * sin(a) + 0.8 * sin(TAU * (u_bar / 2.0 + hash1(f + 5.0))), mix(-6.0 - 13.0 * hash1(f + 29.0), 4.0 * hash1(f + 29.0), near));
    p.size = mix(0.7, 1.9, pow(hash1(f + 37.0), 3.0));
    vec3 axis = normalize(vec3(hash1(f + 1.0), hash1(f + 2.0), hash1(f + 3.0)) - 0.5);
    p.q = turn(axis, TAU * (hash1(f + 4.0) + u_bar * 0.25));
    p.in_ = 0.0; p.note = float(i % 3); p.across = 0.5;
    return p;
}

float bits(float pattern, int k) { return float((int(pattern + 0.5) >> k) & 1); }

// a cube in the word a chord writes: it opens on the kick, turns a face on the snare, jumps on its step
Pose written(int i, float packed_, bool now, out float jump) {
    jump = 0.0;
    if (packed_ < 1.0) return loose(i);
    Word w = wordOf(packed_);
    int part;
    vec4 at = place(w, (i * 173 + int(w.seed)) % CUBES, part);
    if (at.w == 0.0) return loose(i);
    Pose p;
    float cols = float(w.cols), fit = min(15.4 / cols, 1.08);
    p.across = clamp((at.x + 0.5 * cols) / cols, 0.0, 0.999);
    p.size = at.w * fit; p.in_ = 1.0; p.note = part == 2 ? 1.0 : 0.0;
    vec3 v = at.xyz;
    if (now) {
        v *= 1.0 + PUFF * exp(-u_kick_t * 7.0) * smoothstep(0.0, 0.02, u_kick_t) * vec3(1.0, 1.0, 5.0);
        float here = fract(u_bar) * u_steps;                        // the word is the bar, left to right
        for (int k = 0; k < int(u_steps); k++) {
            if (abs(floor(float(k) * cols / u_steps) - floor(p.across * cols)) > (at.w > 1.5 ? 1.0 : 0.5)) continue;
            float hit = max(max(bits(u_kicks, k), 0.8 * bits(u_snares, k)), 0.45 * bits(u_hats, k)), age = here - float(k);
            if (age >= 0.0) jump = max(jump, hit * exp(-age * 0.75) * smoothstep(0.0, 0.25, age));
        }
        v.z += JUMP * jump;
    }
    float s = clamp((u_snare_t - 0.10 * p.across) / 0.22, 0.0, 1.0);
    s = 1.0 - pow(1.0 - s, 3.0);
    p.q = turn(vec3(0.0, 1.0, 0.0), 0.25 * TAU * (u_snare_n > 0.5 ? mod(u_snare_n - 1.0, 4.0) + s : 0.0));
    p.size *= 1.0 - 0.26 * sin(0.5 * TAU * s);                      // room to turn
    p.at = v * fit;
    return p;
}

vec4 near(vec4 a, vec4 b, float x) { return normalize(mix(a, dot(a, b) < 0.0 ? -b : b, x)); }

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 at = ivec2(fragCoord);
    int i = at.x + (at.y / 4) * WIDE, k = at.y % 4;
    fragColor = vec4(0.0);
    if (at.x >= WIDE || i >= CUBES) return;
    float f = float(i), jump, none;
    Pose p = written(i, u_chord, true, jump);
    float flash = p.in_ * exp(-max(u_since, 0.0) * 5.0);
    // the word that comes: built left to right, whole as the chord sounds
    float window = min(u_gather, 0.62 * (u_since - u_next_t)), x = 1.0 + u_next_t / max(window, 0.05);
    if (u_next > 0.5 && x > 0.0) {
        Pose b = written(i, u_next, false, none);
        float from = 0.22 * hash1(f + 53.0), to = b.in_ > 0.5 ? 0.60 + 0.35 * b.across : 1.0;     // the last ones a blink early
        float e = clamp((x - from) / (to - from), 0.0, 1.0), land = b.in_ * exp(-max(x - to, 0.0) * window * 9.0) * step(1.0, e);
        e = mix(e * e * (3.0 - 2.0 * e), e * e, 0.45);              // it comes in fast, and stops
        Pose c = loose(i);
        c.at.z = mix(c.at.z, 5.0, 0.5 * hash1(f + 59.0));
        vec3 axis = normalize(vec3(hash1(f + 1.0), hash1(f + 2.0), hash1(f + 3.0)) - 0.5);
        p.at = mix(mix(p.at, c.at, e), mix(c.at, b.at, e), e);
        p.q = both(near(p.q, b.q, e), turn(axis, p.in_ + b.in_ > 0.5 ? TAU * e : 0.0));
        p.size = mix(p.size, b.size, e);
        flash = max(flash * (1.0 - e), 0.8 * land); jump *= 1.0 - e;
        p.in_ = mix(p.in_, b.in_, e); p.across = mix(p.across, b.across, e); p.note = e > 0.5 ? b.note : p.note;
    }
    // a crash throws them all apart; they drift back
    float burst = smoothstep(0.0, 0.07, u_crash_t) * exp(-u_crash_t * 1.9) * (1.0 - 0.9 * clamp(x, 0.0, 1.0));
    vec3 out_ = normalize(vec3(p.at.xy, p.at.z + 3.0) + 2.5 * (vec3(hash1(f + 61.0), hash1(f + 62.0), hash1(f + 63.0)) - 0.5));
    p.at += CRASH * burst * out_ * (0.35 + 0.9 * hash1(f + 67.0)) * vec3(1.0, 1.0, 0.8);
    p.q = normalize(both(p.q, turn(out_.yzx, 3.0 * burst * hash1(f + 68.0))));
    if (k == 0) fragColor = vec4(p.at, p.size);
    if (k == 1) fragColor = p.q;
    if (k == 2) fragColor = vec4(p.in_, p.note, flash, p.across);
    if (k == 3) fragColor = vec4(jump, burst, 0.0, 0.0);
}
