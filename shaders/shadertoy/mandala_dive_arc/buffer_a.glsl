// title: Mandala dive: the chord each world was born with
// iChannel0: buffer_a

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= KEPT || c.y > 0) return;
    fragColor = iFrame < 1 ? vec4(0.0, 0.0, 0.0, -1.0) : texelFetch(iChannel0, c, 0);
    float k = floor(dived()) + 2.0;                                   // two doors down: it is just large enough to be seen
    for (int i = 0; i < 6; i++) {                                     // and those already there when it all begins
        float at = k - float(i);
        if (c.x == int(mod(at, float(KEPT))) && (i == 0 || fragColor.w != at)) fragColor = vec4(u_chord, 0.0, 0.0, at);
    }
}
