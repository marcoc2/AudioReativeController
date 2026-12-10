// title: Metaball lens (a drop of glass that inverts what it looks through)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: frame
// notes: a soft glass drop made of a few metaballs drifts over the picture below, its shape always
//        changing as the balls inside it wander round each other. Light passing through it is
//        bent by its curved surface (the picture under it refracts, the colours parting a little
//        at the edges) and comes out inverted, so the drop reads as a negative of what it
//        crosses. On the kick it swells, the balls burst apart and come back, and a ripple runs
//        over its surface, bending the light with it:
//          u_kick        pulse 1 -> 0 (hits:): the swell, the burst and the ripple
//          u_size        the drop's size, a share of the frame's shorter side (0.3: about a third)
//          u_refract     how strongly its surface bends the light (0: a flat window)
//          u_invert      0..1: how far the colours inside turn to their negative
//          u_speed       how fast it drifts round the frame (1: about a pass every 30 seconds)
//          u_seed        which path it drifts along
//          u_wander      0..1: how far it drifts from the middle (1: round the whole frame, 0: stays put)
//          u_beat        0 -> 1 across each beat (lfo: saw, period: 1/4): it shivers on every beat,
//                        a quick wobble of its balls and its outline that settles before the next
//          u_vibrate     how hard it shivers (0: not at all)

uniform float u_kick = 0.0;
uniform float u_size = 0.3;
uniform float u_refract = 1.0;
uniform float u_invert = 1.0;
uniform float u_speed = 1.0;
uniform float u_seed = 0.0;
uniform float u_wander = 1.0;
uniform float u_beat = 0.0;
uniform float u_vibrate = 0.0;

const int NB = 5;

vec3 ball[NB];                  // centre (x, y), radius
vec2 centre;

void build(vec2 frame) {
    float t = iTime * u_speed + u_seed * 17.0;
    float k = clamp(u_kick, 0.0, 1.0);
    // the drop wanders over the whole frame, slowly (frame: its half size, in shorter-side units)
    float roam = clamp(u_wander, 0.0, 1.0);
    centre = vec2(mix(0.04, max(frame.x - u_size * 0.6, 0.04), roam) * sin(0.21 * t + 0.4),
                  mix(0.05, max(frame.y - u_size * 0.6, 0.05), roam) * sin(0.13 * t + 1.7));
    float b = fract(u_beat);
    float vib = u_vibrate * exp(-b * 6.0);                       // the shiver, dying away within the beat
    for (int i = 0; i < NB; i++) {
        float fi = float(i);
        float a = 0.6 * t * (0.7 + 0.13 * fi) + fi * 1.2566;      // each ball circles at its own pace
        float reach = u_size * (0.40 + 0.14 * sin(0.37 * t + fi * 2.1)) * (1.0 + 0.6 * k);   // the kick bursts them apart
        vec2 c = centre + reach * vec2(cos(a), sin(a * 1.3 + fi))
               + vib * u_size * 0.05 * vec2(sin(b * 6.2832 * 5.0 + fi * 2.0), cos(b * 6.2832 * 7.0 + fi * 3.0));
        float r = u_size * (0.25 + 0.08 * sin(0.5 * t + fi * 1.7)) * (1.0 + 0.25 * k);
        ball[i] = vec3(c, r);
    }
    // the balls change the drop's shape, not where it is: their weighted middle is kept on centre
    vec2 mid = vec2(0.0);
    float wsum = 0.0;
    for (int i = 0; i < NB; i++) { float w = ball[i].z * ball[i].z; mid += w * ball[i].xy; wsum += w; }
    mid /= max(wsum, 1e-6);
    for (int i = 0; i < NB; i++) ball[i].xy += centre - mid;
}

float field(vec2 p) {
    float f = 0.0;
    for (int i = 0; i < NB; i++) {
        vec2 d = p - ball[i].xy;
        f += ball[i].z * ball[i].z / (dot(d, d) + 0.09 * ball[i].z * ball[i].z);   // (softened at the centre)
    }
    // the kick's ripple, running out from the middle of the drop
    float k = clamp(u_kick, 0.0, 1.0);
    f *= 1.0 + 0.10 * k * sin(60.0 * length(p - centre) / max(u_size, 1e-3) * 0.15 - 22.0 * (1.0 - k));
    // the beat's shiver: the outline trembles, a standing wave round the drop
    float b = fract(u_beat);
    vec2 d = p - centre;
    float out_ = smoothstep(0.25, 0.6, length(d) / max(u_size, 1e-3));   // (the outline, not the middle)
    f *= 1.0 + 0.07 * u_vibrate * exp(-b * 6.0) * out_ * sin(atan(d.y, d.x) * 9.0) * sin(b * 6.2832 * 6.0);
    return f;
}

// the drop's thickness: 0 at its outline (field = 1), rising like a dome inside it, with a bulge
// over each ball (so deep inside the surface still bends the light)
float height(vec2 p) {
    float f = field(p);
    return f > 1.0 ? sqrt(1.0 - 1.0 / f) + 0.25 * log(f) : 0.0;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y);
    vec2 p = (fragCoord - 0.5 * iResolution.xy) / side;
    build(0.5 * iResolution.xy / side);
    vec2 uv = fragCoord / iResolution.xy;

    float h = height(p);
    vec3 col = texture(iChannel0, uv).rgb;
    if (h > 0.0) {
        float e = 1.5 / side;
        vec2 g = vec2(height(p + vec2(e, 0.0)) - height(p - vec2(e, 0.0)),
                      height(p + vec2(0.0, e)) - height(p - vec2(0.0, e))) / (2.0 * e);
        // the curved surface bends the light; red, green and blue a little differently
        vec2 bend = -g * 0.035 * u_refract * vec2(side / iResolution.x, side / iResolution.y);
        vec3 seen;
        seen.r = texture(iChannel0, clamp(uv + bend * 1.00, 0.0, 1.0)).r;
        seen.g = texture(iChannel0, clamp(uv + bend * 1.12, 0.0, 1.0)).g;
        seen.b = texture(iChannel0, clamp(uv + bend * 1.25, 0.0, 1.0)).b;
        vec3 inside = mix(seen, 1.0 - seen, clamp(u_invert, 0.0, 1.0));
        // the outline catches the light; a highlight where the surface faces it
        float rim = exp(-h * 14.0);
        vec3 n = normalize(vec3(-g * 0.06, 1.0));
        float spec = pow(max(dot(n, normalize(vec3(-0.4, 0.5, 0.8))), 0.0), 60.0);
        inside += 0.35 * rim + 0.8 * spec;
        float edge = smoothstep(0.0, 0.02, h);                       // a soft, anti-aliased outline
        col = mix(col, clamp(inside, 0.0, 1.0), edge);
    }
    fragColor = vec4(col, 1.0);
}
