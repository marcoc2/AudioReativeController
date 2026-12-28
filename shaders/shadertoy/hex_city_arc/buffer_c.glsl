// iChannel0: buffer_b
// The light the lens spreads, up and down.
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec3 sum = vec3(0.0); float all_ = 0.0, step_ = min(iResolution.x, iResolution.y) / 1080.0 * 3.0;
    for (int i = -16; i <= 16; i++) {
        float x = float(i), w = exp(-x * x / 90.0) + 0.6 * exp(-x * x / 9.0);
        sum += w * min(texture(iChannel0, (fragCoord + vec2(0.0, x * step_)) / iResolution.xy).rgb, vec3(8.0)); all_ += w;
    }
    fragColor = vec4(sum / all_, 1.0);
}
