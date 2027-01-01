// title: Pin tunnel: what was played lately, a point for each moment
// iChannel0: buffer_a

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= WIDE || c.y >= ROWS) return;
    float now = floor(max(u_bar, 0.0) * SLOTS), kept = texelFetch(iChannel0, c, 0).w;
    float at = now - mod(now - float(c.x + WIDE * c.y), float(KEPT)); // the last moment this point stands for
    fragColor = iFrame > 0 && kept == at && at < now ? texelFetch(iChannel0, c, 0) : vec4(u_chord, u_low, 0.0, at);
}
