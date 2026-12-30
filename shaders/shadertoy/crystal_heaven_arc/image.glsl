// title: Crystal heaven (a flight under arches of crystal, over glittering dunes, to a prismatic sun)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b mipmap
// iChannel1: buffer_a
// notes: a flight through gates of crystal lace, over pale dunes covered in flakes that flash in every colour, among clouds, to a sun
//        whose rays break into the spectrum. The camera (camera: in the layer) is given from where the flight is: x across it
//        (the columns of a gate are at -6 and 6), y above the ground, z ahead. A gate stands every 36 units.
//          u_bar        the song's place in bars ({bar: {steady: true}}): it flies with it
//          u_pace       gates passed in a bar (0.25: one every four bars)
//          u_first      the first gate, in gates from bar 0 (bar x u_pace): before it, only sky
//          u_last       the last one: past it, the open sky
//          u_chord      the chord now, packed ({struck: .., part: notes}): a third of the flakes have its notes' colours, its root
//                       tints the crystal and the clouds
//          u_key        the key's tonic, 0..11 (C = 0): it is rose
//          u_tint       how much the root tints them, 0..1
//          u_level      how loud the voice is, 0..1: the sun, and how long its rays are
//          u_play       how loud the guitar is, 0..1: light that runs up the ribs of the arches
//          u_swell      how high the dunes are, 0..1 (the bass)
//          u_sparkle    how much the flakes shine, 0..2
//          u_kick_t     seconds since the last kick: a wave of light runs over the ground to the horizon
//          u_snare_t    seconds since the last snare: the sun's rays shoot out and are dealt anew
//          u_hat_t      seconds since the last hat: some of the flakes flash
//          u_crash_t    seconds since the last crash: the air fills with sparks
//          u_fine       1 draft, 2 fine, 3 finer: how many times a side each point is drawn

vec3 rays(vec2 v, float r, float a, float cells, float seed, float grow) {
    vec3 sum = vec3(0.0);
    float x = (a / TAU + 0.5) * cells;
    for (int i = -1; i <= 1; i++) {
        float id = floor(x) + float(i), k = mod(id, cells);
        float h = hash1(k + seed), h2 = hash1(k * 1.7 + seed + 9.0), h3 = hash1(k * 2.3 + seed + 21.0);
        float len = (0.10 + 1.05 * h * h) * grow, off = abs(x - id - 0.5 - 0.5 * (h2 - 0.5)) / cells * TAU * r;
        float wide = 0.0028 + 0.011 * r * (0.4 + h3);
        float on = exp(-off * off / (wide * wide)) * exp(-pow(r / len, 1.6) * 2.2);
        vec3 col = mix(vec3(1.0), spectrum(1.0 - abs(1.0 - mod(r / len * (0.6 + 0.5 * h2) + 1.6 * h3, 2.0))) * 1.5, smoothstep(0.03, 0.16, r));
        sum += on * col * (0.35 + 0.65 * h3);
    }
    return sum;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 q = fragCoord / iResolution.xy, uv = (2.0 * fragCoord - iResolution.xy) / min(iResolution.x, iResolution.y);
    vec3 col = texelFetch(iChannel0, ivec2(fragCoord), 0).rgb, ro, rd; mat3 axes; float lens;
    camera(fragCoord, iResolution.xy, ro, rd, axes, lens);
    float unit = log2(min(iResolution.x, iResolution.y) / 270.0);
    vec3 glow = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        float l = max(unit + float(i), 0.0);
        vec2 h = 0.5 * exp2(l) / iResolution.xy;
        for (int k = 0; k < 4; k++) glow += max(textureLod(iChannel0, q + h * vec2(k % 2 * 2 - 1, k / 2 * 2 - 1), l).rgb - 0.75, 0.0) * 0.25;
    }
    col += 0.22 * glow;

    // the sun, as much of it as is not hidden
    vec3 s = SUN * axes;                                             // in the camera's own axes
    if (s.z > 0.02) {
        vec2 at = s.xy / s.z * lens, v = uv - at, w = at * min(iResolution.x, iResolution.y) / iResolution.xy * 0.5 + 0.5;
        float seen = 0.0;
        for (int i = 0; i < 24; i++) {
            vec2 o = 0.030 * sqrt((float(i) + 0.5) / 24.0) * vec2(cos(float(i) * 2.4), sin(float(i) * 2.4));
            vec2 y = w + o * min(iResolution.x, iResolution.y) / iResolution.xy;
            seen += textureLod(iChannel0, clamp(y, 0.0, 1.0), max(unit - 1.0, 0.0)).a / 24.0;
        }
        vec2 out_ = max(abs(w - 0.5) - 0.5, 0.0);
        seen *= exp(-40.0 * dot(out_, out_));
        float hit = exp(-u_snare_t / 0.16), r = length(v), a = atan(v.y, v.x);
        float grow = (0.75 + 0.55 * u_level + 0.50 * hit) * (0.35 + 0.65 * seen), power = seen * (0.85 + 0.5 * u_level + 0.35 * hit);
        float deal = floor(u_bar * 4.0 + 1e-3);
        vec3 star = rays(v, r, a, 41.0, 3.0, grow) + 0.8 * rays(v, r, a, 67.0, 71.0, grow * 0.7);
        star += hit * 0.9 * rays(v, r, a, 29.0, 100.0 + 13.0 * mod(deal, 97.0), grow * 1.2);
        star *= 0.75;
        star += vec3(1.0, 0.98, 0.95) * (0.0009 / (r * r + 0.0006) + 0.10 * exp(-r * 5.0)) + vec3(0.5, 0.6, 1.0) * 0.07 * exp(-r * 1.8);
        for (int i = 0; i < 4; i++) {                                 // ghosts in the lens, along the line through the middle
            float k = -0.35 - 0.33 * float(i), g = length(uv - at * k), R = 0.030 + 0.022 * float(i % 3);
            star += spectrum(0.95 - 0.22 * float(i)) * 0.10 * smoothstep(R, R * 0.75, g);
        }
        col = col + star * power;
    }

    // sparks in the air: each keeps its place while one flies by it
    float deep = texelFetch(iChannel1, ivec2(fragCoord), 0).a, burst = exp(-u_crash_t / 0.9);
    for (int i = 0; i < 90; i++) {
        vec3 h = hash33(vec3(float(i), 7.0, 3.0)), h2 = hash33(vec3(float(i), 1.0, 13.0));
        vec3 p = vec3((h.x - 0.5) * 16.0, 0.6 + 9.0 * h.y, h.z * 26.0);
        p.x += 0.8 * sin(iTime * 0.5 + 9.0 * h2.x); p.y += 0.5 * sin(iTime * 0.37 + 7.0 * h2.y);
        p.z = ro.z + mod(p.z - ro.z, 26.0);
        vec3 c = (p - ro) * axes;
        if (c.z < 0.4 || c.z > deep) continue;
        float size = max((0.010 + 0.016 * h2.z * h2.z) * lens / c.z, 2.2 / min(iResolution.x, iResolution.y)), d = length(uv - c.xy / c.z * lens) / size;
        if (d > 3.0) continue;
        float turn = h2.x + iTime * (0.6 + h2.y), on = pow(0.5 + 0.5 * cos(TAU * turn), 3.0) * (0.35 + 2.5 * burst);
        col += mix(vec3(1.0), spectrum(fract(turn)) * 1.5, 0.65) * on * exp(-d * d * 1.6) * smoothstep(26.0, 18.0, c.z);
    }

    col *= 1.0 - 0.16 * dot(q - 0.5, q - 0.5) * 2.0;
    col = col * (1.0 + col * 0.10) / (1.0 + col * 0.42) * 1.18;
    col = mix(vec3(dot(col, vec3(0.3, 0.55, 0.15))), col, 1.12);
    col += (hash2(fragCoord + 0.7) - 0.5) / 255.0;
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(0.86)), 1.0);
}
