// title: Fractal ribbons: what was played
// iChannel0: buffer_a

// how fast a note twists its ribbon, radians a moment: an octave up, twice as fast
float rate(float note, float middle) { return 0.040 * exp2((note - middle) / 12.0); }

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= 64 || c.y > 16) return;
    float now = floor(moment()), fresh = iTimeDelta + 1e-4;
    vec4 last = texelFetch(iChannel0, ivec2(0, 16), 0), turned = texelFetch(iChannel0, ivec2(1, 16), 0);
    bool start = iFrame < 1 || abs(moment() - last.x) > 64.0;
    if (start) { last = vec4(moment()); turned = vec4(0.0); }
    bool third = u_level3 > 0.1 && u_level1 < 0.15;
    float went = max(moment() - last.x, 0.0);
    vec4 rates = vec4(rate(third ? u_note3 : u_note1, 58.0), rate(u_note2, 34.0), rate(noteOf(u_chord, 2), 60.0), 0.025), turn = turned + rates * went;
    if (c.y == 16) { fragColor = c.x == 0 ? vec4(moment()) : c.x == 1 ? turn : vec4(0.0); return; }
    int block = c.y / 4, k = (c.y % 4) * 64 + c.x;
    float m = now - mod(now - float(k), float(KEPT));                       // the moment this texel is for
    fragColor = start ? vec4(0.0, 0.0, 0.0, block == 3 ? 0.0 : -1.0) : texelFetch(iChannel0, c, 0);
    bool passed = m >= floor(last.x) && m <= now;                           // since the last frame
    if (start) { if (block == 3) fragColor = rates * (m - now); if (block == 0) fragColor = vec4(u_note1, 0.0, u_note2, 0.0); if (block == 1) fragColor = vec4(u_chord, 0.0, 0.0, m); }
    if (passed) {
        if (block == 0) fragColor = vec4(third ? u_note3 : u_note1, third ? u_level3 : u_level1, u_note2, u_level2);
        if (block == 1) fragColor = vec4(u_chord, u_guitar, u_organ, m);
        if (block == 3) fragColor = turned + rates * clamp(m + 1.0 - last.x, 0.0, went);
    }
    if (block == 2) {
        int bits = fragColor.w == m ? int(fragColor.x + 0.5) : 0;
        if (m == now) {
            if (u_kick_t <= fresh) bits |= 1;
            if (u_snare_t <= fresh) bits |= 2;
            if (u_hat_t <= fresh) bits |= 4;
            if (u_crash_t <= fresh) bits |= 8;
        }
        fragColor = vec4(float(bits), 0.0, 0.0, m);
    }
}
