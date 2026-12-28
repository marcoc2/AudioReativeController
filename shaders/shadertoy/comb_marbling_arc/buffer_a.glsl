// title: Comb marbling: what was poured, and every stroke on it
// iChannel0: buffer_a

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= STROKES || c.y > 9) return;
    float bar = max(u_bar, 0.0), fresh = iTimeDelta + 1e-4;
    vec4 head = texelFetch(iChannel0, ivec2(0, 1), 0), clocks = texelFetch(iChannel0, ivec2(1, 1), 0);
    bool start = iFrame < 1 || abs(bar - head.y) > 1.0;
    if (start) { head = vec4(0.0, bar, 0.0, 0.0); clocks = vec4(1e3); }
    // a drum was hit when its clock went back
    vec4 now = vec4(u_kick_t, u_snare_t, u_hat_t, u_crash_t);
    bvec4 hit = start ? lessThanEqual(now, vec4(fresh)) : lessThan(now, clocks - 1e-3);
    float n = head.x;
    if (c.y == 0) {
        fragColor = start ? vec4(0.0) : texelFetch(iChannel0, c, 0);
        if (fragColor.x == 1.0 && fragColor.w < 0.0 && bar - fragColor.y < 0.15 && u_level2 > 0.35) fragColor.w = u_note2;   // the bass may speak after the kick
        float at = n;
        vec4 kind = vec4(1.0, 2.0, 3.0, 4.0);
        for (int d = 0; d < 4; d++) if (hit[d]) {
            if (int(mod(at, float(STROKES))) == c.x) fragColor = vec4(kind[d], bar, at, d == 0 ? (u_level2 > 0.35 ? u_note2 : -u_note2) : 0.0);
            at += 1.0;
        }
        return;
    }
    if (c.y == 1) {
        if (c.x == 0) fragColor = vec4(n + dot(vec4(hit), vec4(1.0)), bar, 0.0, 0.0);
        if (c.x == 1) fragColor = now;
        return;
    }
    if (c.x >= 64) return;
    int row = c.y < 6 ? 2 : 6, k = (c.y - row) * 64 + c.x;
    float step_ = floor(poured(bar)), m = step_ - mod(step_ - float(k), float(POURED));     // the bundle this texel is for
    vec4 old = start ? vec4(0.0, 0.0, 0.0, -1.0) : texelFetch(iChannel0, c, 0);
    fragColor = old;
    if (m >= floor(poured(head.y)) && m <= step_) {
        bool third = u_level3 > 0.1 && u_level1 < 0.15, same = old.w == m;
        float level = third ? u_level3 : u_level1;
        if (row == 2) fragColor = vec4(!same || level > old.y ? (third ? u_note3 : u_note1) : old.x, same ? max(old.y, level) : level, same ? max(old.z, u_guitar) : u_guitar, m);
        else fragColor = vec4(u_chord, 0.0, 0.0, m);
    }
}
