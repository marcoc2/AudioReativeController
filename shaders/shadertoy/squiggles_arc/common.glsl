// Buffer A remembers the last eight beats, 32 moments a beat: how high each creature was, how loud, its
// colour, and the drums. A body is that memory laid out behind the head. Below it, a row of what is slowly followed.

#include "fly.glsl"
uniform float u_note1 = 60.0;
uniform float u_level1 = 0.8;
uniform float u_low1 = 54.0;
uniform float u_mouth1 = 0.5;
uniform float u_note2 = 38.0;
uniform float u_level2 = 0.8;
uniform float u_low2 = 30.0;
uniform float u_note3 = 49.0;
uniform float u_level3 = 0.0;
uniform float u_low3 = 44.0;
uniform float u_chord = 12848.0;
uniform float u_play = 0.6;
uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_flinch = 0.0;
uniform float u_hat_t = 9.0;
uniform float u_crash = 0.0;
uniform float u_bar = 2.0;
uniform float u_beats = 4.0;

const float TAU = 6.2831853;
const int KEPT = 256;             // moments
const float A_BEAT = 32.0;        // of them in a beat
const int CREATURES = 6;          // three voices, and the chord's three notes
const int FOLLOW = 40;            // the row of what is followed
const float LENS = 2.05;

float beatNow() { return max(u_bar, 0.0) * max(1.0, u_beats); }
float momentNow() { return floor(beatNow() * A_BEAT); }

// blocks: 0 heights 1-3 and which moment it is, 1 heights 4-6 and the chord's level, 2 levels 1-3 and the hat,
// 3 the kick, 4..9 the creatures' colours
ivec2 cell(float i, int block) {
    int k = int(mod(i, float(KEPT)));
    return ivec2(k % 64, block * 4 + k / 64);
}

vec3 hueOf(float h) {
    vec3 c = clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return 0.02 + 0.98 * pow(c, vec3(1.4));
}

void eyeAt(vec2 frag, float high, out vec3 ro, out vec3 rd, out mat3 cam) {
    float a = u_bar * TAU / 8.0;
    ro = vec3(1.9 + 0.7 * sin(a), 3.7 + 0.25 * sin(a * 0.5), -4.3);
    vec3 f = normalize(vec3(0.05, 0.25, 1.9) - ro), r = normalize(cross(vec3(0.0, 1.0, 0.0), f));
    cam = mat3(r, cross(f, r), f);
    vec2 uv = (frag - 0.5 * iResolution.xy) / (0.5 * min(iResolution.x, iResolution.y)) - vec2(0.0, high);
    if (flying()) {
        ro = flyEye(); f = normalize(flyTo() - ro); r = normalize(cross(vec3(0.0, 1.0, 0.0), f)); cam = mat3(r, cross(f, r), f);
        uv = flyUv(uv + vec2(0.0, high), LENS);
    }
    rd = normalize(cam * vec3(uv, LENS));
}
