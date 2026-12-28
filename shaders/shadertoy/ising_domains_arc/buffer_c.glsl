// title: Magnetic domains: what a cell feels of its neighbours, and across
// iChannel0: buffer_b

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord), g = grid();
    if (c.x >= g.x || c.y >= g.y) { fragColor = vec4(0.0); return; }
    float width = WAVE * 0.5 * side() * 0.215, v = 0.0, sum = 0.0;
    int n = int(ceil(width * 2.6));
    for (int i = -n; i <= n; i++) {
        float w = exp(-0.5 * float(i * i) / (width * width));
        v += w * texelFetch(iChannel0, clamp(c + ivec2(0, i), ivec2(0), g - 1), 0).x;
        sum += w;
    }
    fragColor = vec4(v / sum, 0.0, 0.0, 1.0);
}
