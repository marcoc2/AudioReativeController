// The volutes: tapered curves that go straight and then roll up, right half only (the picture is mirrored).
#include "opart.glsl"

const int ROWS = 28, PTS = 40;             // volutes, points on each
const int WINGS = 0, CROWN = 1, BEARD = 2, WHISKERS = 3, BLADES = 4, CREST = 5;

struct Volute {
    vec2 from;                             // where it starts
    float aim, bend, curl, len, wide;      // its first direction, how it bends, how far it rolls up, its size
    int part;                              // whose it is
    float kind;                            // 0 solid, 1 hollow with a core of the other colour
};

float hash1(float n) { return fract(sin(n * 127.1) * 43758.5453); }

// a point on it, s 0..1, and the way it goes there
vec3 along(Volute v, float s) {
    vec2 p = v.from;
    float a = v.aim;
    for (int i = 0; i < 24; i++) {
        float t = (float(i) + 0.5) / 24.0 * s;
        a = v.aim + v.bend * t + v.curl * t * t * t;
        p += vec2(cos(a), sin(a)) * v.len * s / 24.0;
    }
    return vec3(p, a);
}
