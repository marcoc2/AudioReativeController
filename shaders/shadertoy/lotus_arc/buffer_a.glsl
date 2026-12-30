// title: Lotus: what each ring of petals heard
// iChannel0: buffer_a

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= KEPT || c.y >= 2) return;
    fragColor = iFrame < 1 ? vec4(0.0, 0.0, 0.0, c.y == 0 ? -1.0 : 0.0) : texelFetch(iChannel0, c, 0);
    float k = floor(ringNow());
    if (c.x != cell(k, 0).x) return;
    bool new_ = iFrame < 1 || texelFetch(iChannel0, cell(k, 0), 0).w != k;
    if (c.y == 0) {
        fragColor = vec4(u_chord, new_ ? u_play : max(u_play, fragColor.y), u_fill, k);
    } else {
        if (new_) fragColor = vec4(0.0);
        fragColor.y = max(fragColor.y, u_level);
        int bits = int(fragColor.w + 0.5);
        // a hit belongs to the ring that begins with it, even when it comes a hair before the beat
        float fresh = fract(ringNow()) < 0.8 ? 0.12 : -1.0;
        if (u_kick_t <= fresh) bits |= 1;
        if (u_snare_t <= fresh) bits |= 2;
        if (u_crash_t <= fresh) bits |= 8;
        fragColor.w = float(bits);
    }
}
