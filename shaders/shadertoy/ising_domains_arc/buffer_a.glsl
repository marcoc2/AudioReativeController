// title: Magnetic domains: the film
// iChannel0: buffer_a
// iChannel1: buffer_c
// notes: a domain holds together over a short distance and pushes away over a longer one, which is
//        what makes stripes; the field leans it one way, the magnets draw rings, heat shakes it

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord), g = grid();
    if (c.x >= g.x || c.y >= g.y) { fragColor = vec4(0.0); return; }
    vec2 p = placeOf(fragCoord);
    vec3 dust = hash3(vec3(floor(fragCoord / 2.0), float(iFrame % 4096)));
    if (iFrame < 1) { fragColor = vec4(0.6 * (dust.x - 0.5), 0.0, 0.0, 1.0); return; }
    float near = 0.0, sum = 0.0;
    for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
        float w = exp(-float(x * x + y * y) / 3.2);
        near += w * texelFetch(iChannel0, clamp(c + ivec2(x, y), ivec2(0), g - 1), 0).x;
        sum += w;
    }
    near /= sum;
    float far = texelFetch(iChannel1, c, 0).x;
    // the bass leans the whole film up: the down domains shrink to stripes, then to bubbles
    float field = 0.36 * clamp(u_bass, 0.0, 1.0) - 0.05;
    // each magnet sends out a ring a beat
    for (int i = 0; i < 8; i++) {
        vec4 m = magnet(i);
        if (m.z < 0.01) continue;
        float r = length(p - m.xy), reach = i % 4 == 0 ? 0.40 : 0.31;
        field += m.z * (0.35 + 0.45 * u_play) * exp(-pow(r / reach, 4.0)) * cos(TAU * (r / WAVE - u_bar * u_beats));
    }
    // heat: the snare shakes it to grains, the crash takes it past the point where magnets are magnets
    float heat = 1.3 * exp(-9.0 * max(u_snare_t, 0.0)) + 0.8 * u_crash * u_crash, cold = 1.0 - 0.45 * u_crash * u_crash;
    field += (dust.y - 0.5) * (0.02 + 2.6 * heat);
    float now = tanh(3.0 * cold * (near - 1.12 * far + field));
    float was = texelFetch(iChannel0, c, 0).x, rate = 1.0 - exp(-26.0 * clamp(iTimeDelta, 0.004, 0.05));
    fragColor = vec4(mix(was, now, rate), 0.0, 0.0, 1.0);
}
