// title: Cosmic tube: the chord each stretch of it was first seen with
// iChannel0: buffer_a

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= KEPT || c.y > 0) return;
    fragColor = iFrame < 1 ? vec4(0.0, 0.0, 0.0, -1.0) : texelFetch(iChannel0, c, 0);
    float k = floor(way() / PART) + 2.0;                              // two crowns ahead: it is just large enough to be seen
    for (int i = 0; i < 8; i++) {                                     // and those already there when it all begins
        float at = k + 5.0 - float(i);
        if (c.x == int(mod(at, float(KEPT))) && (i <= 5 || fragColor.w != at)) fragColor = vec4(u_chord, 0.0, 0.0, at);
    }
}
