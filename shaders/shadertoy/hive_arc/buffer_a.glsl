// The state of the comb, a texel a cell: the life of its lid (openOf), the light of the chord in it, the bass in it, which cell it is.
// The row over them: the snares so far and the last one's clock; the levels, with a little weight.
// iChannel0: buffer_a

uniform float u_chord = 12848.0;
uniform float u_bass = 0.6;
uniform float u_bass_note = 36.0;
uniform float u_keys = 0.6;
uniform float u_guitar = 0.5;
uniform float u_bees = 0.0;
uniform float u_smoke = 0.0;
uniform float u_snare_t = 9.0;
uniform float u_bar = 0.2;

float noteOf(int k) {
    int v = int(u_chord + 0.5), s1 = (v / 128) % 32, s2 = (v / 4096) % 32;
    if (v <= 0 || (k > 0 && s1 == 0) || (k > 1 && s2 == 0)) return -1.0;
    return float(v % 128 + (k > 0 ? s1 : 0) + (k > 1 ? s2 : 0));
}
float ease(float was, float to, float up, float down) { return iFrame == 0 ? to : mix(was, to, 1.0 - exp(-iTimeDelta / (to > was ? up : down))); }

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    vec4 head = texelFetch(iChannel0, ivec2(0, WRAP), 0);
    bool ripped = iFrame == 0 ? u_snare_t < 0.02 : u_snare_t < head.y - 1e-3;
    float count = (iFrame == 0 ? 0.0 : head.x) + (ripped ? 1.0 : 0.0);
    if (c.y == WRAP) {
        vec4 was = texelFetch(iChannel0, c, 0);
        if (c.x == 0) fragColor = vec4(count, u_snare_t, 0.0, 0.0);
        if (c.x == 1) fragColor = vec4(ease(was.x, u_keys, 0.05, 0.25), ease(was.y, u_guitar, 0.04, 0.20), ease(was.z, u_bees, 0.35, 0.9), ease(was.w, u_smoke, 0.3, 0.9));
        return;
    }
    if (c.x >= WRAP || c.y > WRAP) return;
    ivec2 mid = cellAt(travel(u_bar) + vec2(0.0, 2.0)), id = mid + ((c - mid + WRAP / 2) % WRAP + WRAP) % WRAP - WRAP / 2;      // the one in sight that this texel is for
    vec4 was = texelFetch(iChannel0, c, 0);
    float me = float(id.x + 4096) + 8192.0 * float(id.y & 1023);
    bool new_ = iFrame == 0 || was.w != me;
    if (new_) was = vec4(1.0 - lidded(id), 0.0, 0.0, me);
    float open_ = was.x;
    if (ripped && open_ <= 0.0 && hash2(id, 20.0 + count) < 0.45) open_ = 0.12;
    if (open_ > 0.0 && open_ < 1.0) open_ = min(open_ + iTimeDelta * 4.5, 1.0);
    else if (open_ >= 1.0 && lidded(id) > 0.5) { open_ += iTimeDelta * 0.30; if (open_ >= 2.0) open_ = 0.0; }
    int pc = noteOfCell(id);
    float lit = 0.0;
    for (int k = 0; k < 3; k++) { float n = noteOf(k); if (n >= 0.0 && int(n) % 12 == pc) lit = 1.0; }
    float off = abs(mod(u_bass_note - float(pc) + 6.0, 12.0) - 6.0), low = smoothstep(0.75, 0.35, off) * u_bass;
    fragColor = vec4(open_, new_ ? lit : ease(was.y, lit, 0.05, 0.28), new_ ? low : ease(was.z, low, 0.03, 0.16), me);
}
