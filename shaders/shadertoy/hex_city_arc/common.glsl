// The city: columns one unit apart, corners up and down, and the note each one stands for.

vec2 centre(ivec2 c) { return vec2(float(c.x) + 0.5 * float(c.y), 0.8660254 * float(c.y)); }
ivec2 cellAt(vec2 p) {
    float r = p.y / 0.8660254, q = p.x - 0.5 * r;
    vec3 f = vec3(q, r, -q - r), n = floor(f + 0.5), d = abs(n - f);
    if (d.x > d.y && d.x > d.z) n.x = -n.y - n.z; else if (d.y > d.z) n.y = -n.x - n.z;
    return ivec2(n.xy);
}
// one column to the right is a fifth up, one up to the right a major third: any major or minor chord is three columns that touch
int wrap(int x, int n) { return x - n * int(floor(float(x) / float(n))); }                   // GLSL's own % is undefined below 0
int noteOfCell(ivec2 c) { return wrap(7 * c.x + 4 * c.y, 12); }
float hash3(ivec2 c, float k) { vec3 p = fract(vec3(float(c.x), float(c.y), k) * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
const float PACE = 3.2, HEAD = 4.6;                                                     // the flight, units a bar; how far ahead the voice draws
const int ROWS = 64;                                                                   // of the voice's trail kept, over and over
vec2 travel(float bar) { return vec2(0.35 * sin(bar * 0.7854), PACE * bar); }
vec3 hueOf(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0); }
