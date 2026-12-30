// title: Mandelbulb
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: White and Nylander's Mandelbulb, raymarched: z -> z^n + c in spherical coordinates
//        (the radius raised to the power n, both angles multiplied by n). The power sets
//        how many lobes it grows: 2 a smooth seed, 8 the classic cauliflower, 12 a spiked
//        crown. Sliding the added constant from the point itself to a fixed one turns it into
//        a Julia bulb, a ball of berries.
//        Distance estimated from the running derivative; coloured by the orbit's closest
//        pass to the centre and to the equator (written from scratch).
//          u_power  the power n, 2..12 (8 the classic; a fractional power splits a seam down one side)
//          u_julia  0..1: from the Mandelbulb (0) to a Julia bulb (1) of the constant u_seed picks
//          u_seed   the Julia constant, as turns round a ring, 0..1 (only seen when u_julia is above 0):
//                   0..0.4 grows berries; round 0.6 the side facing the camera fills in smooth
//          u_kick   pulse 1 -> 0: the power jumps up a little (the lobes flinch) and the skin flashes
//          u_hue    the colour, 0..1 round the colour wheel (harmony:)
//          u_orbit  the camera round it, in turns (0..1 once round; it keeps counting)
//          u_dist   the camera's distance from the centre, 1.4..6 (3.6 shows it whole; 1.6 close on the lobes)
//          u_steps  quality, 0.25..3: 1 normal, 0.5 fast (the Live preview), 2 fine

#include "fly.glsl"
uniform float u_power = 8.0;
uniform float u_julia = 0.0;
uniform float u_seed = 0.0;
uniform float u_kick = 0.0;
uniform float u_hue = 0.6;
uniform float u_orbit = 0.0;
uniform float u_dist = 3.6;
uniform float u_steps = 1.0;

vec3 hsv(float h, float s, float v) {
    vec3 k = fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0;
    return v * mix(vec3(1.0), clamp(abs(k - 3.0) - 1.0, 0.0, 1.0), s);
}

float gTrap, gBand;

float de(vec3 q) {
    vec3 p = q.xzy;                                       // the bulb's pole points up
    float n = clamp(u_power + 0.7 * u_kick, 2.0, 16.0);
    float a = 6.2831853 * u_seed;
    float j = clamp(u_julia, 0.0, 1.0);
    vec3 c = mix(p, 0.9 * vec3(cos(a), sin(a), 0.35 * sin(2.0 * a)), j);   // the constant: the point itself, or a fixed one
    float dc = 1.0 - j;                                    // how much c moves with the point
    vec3 z = p;
    float dr = 1.0, r = length(z), trap = 1e9, band = 1e9;
    for (int i = 0; i < 9; i++) {
        r = length(z);
        if (r > 2.0) break;
        float theta = acos(clamp(z.z / max(r, 1e-6), -1.0, 1.0)) * n;
        float phi = atan(z.y, z.x) * n;
        dr = pow(r, n - 1.0) * n * dr + dc;
        z = pow(r, n) * vec3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)) + c;
        trap = min(trap, dot(z, z));
        band = min(band, abs(z.z));
    }
    gTrap = trap;
    gBand = band;
    return 0.5 * log(max(r, 1e-6)) * r / dr;
}

vec3 normalAt(vec3 p, float e) {
    vec2 k = vec2(1.0, -1.0);
    return normalize(k.xyy * de(p + k.xyy * e) + k.yyx * de(p + k.yyx * e) +
                     k.yxy * de(p + k.yxy * e) + k.xxx * de(p + k.xxx * e));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / min(iResolution.x, iResolution.y);
    float ca = 6.2831853 * u_orbit + 0.03 * iTime;
    vec3 ro = u_dist * vec3(0.9 * sin(ca), 0.44, 0.9 * cos(ca));
    vec3 fw = normalize(-ro), rt = normalize(cross(vec3(0.0, 1.0, 0.0), fw)), up = cross(fw, rt);
    if (flying()) { ro = flyEye(); fw = normalize(flyTo() - ro); rt = normalize(cross(vec3(0.0, 1.0, 0.0), fw)); up = cross(fw, rt); }
    const float focal = 1.6;
    if (flying()) uv = flyUv((fragCoord - 0.5 * iResolution.xy) / (0.5 * min(iResolution.x, iResolution.y)), focal);
    vec3 rd = normalize(fw * focal + uv.x * rt + uv.y * up);
    if (flying()) uv = (fragCoord - 0.5 * iResolution.xy) / min(iResolution.x, iResolution.y);          // the backdrop stays with the picture
    float quality = clamp(u_steps, 0.25, 3.0);
    float pixel = 1.0 / (focal * min(iResolution.x, iResolution.y));   // the angle one pixel spans
    int maxSteps = int(200.0 * quality);
    float t = 0.0, closest = 1e9;
    int steps = 0;
    bool hit = false;
    float b = dot(ro, rd), c = dot(ro, ro) - 4.2;         // skip to the escape sphere (radius 2: nothing reaches past it)
    float h = b * b - c;
    if (h > 0.0) {
        t = max(0.0, -b - sqrt(h));
        for (int i = 0; i < 600; i++) {
            if (i >= maxSteps) break;
            float d = de(ro + rd * t);
            closest = min(closest, d / max(t, 1e-3));
            if (d < 1.5 * pixel * t / quality) { hit = true; break; }
            t += 0.85 * d;
            steps = i;
            if (t > -b + sqrt(h)) break;
        }
    }
    vec3 bg = hsv(u_hue + 0.5, 0.45, 0.06) * (1.0 - 0.5 * length(uv));
    bg += hsv(u_hue, 0.6, 0.5) * exp(-40.0 * closest) * (0.3 + 1.2 * u_kick);    // halo round the lobes
    vec3 col = bg;
    if (hit) {
        vec3 p = ro + rd * t;
        vec3 n = normalAt(p, max(pixel * t, 1e-4));
        de(p);
        float trap = gTrap, band = gBand;
        float ao = 1.0;
        for (int k = 1; k <= 4; k++) {                    // occlusion: deep in the folds between lobes
            float s = 0.02 * float(k);
            ao -= (s - de(p + n * s)) * (12.0 / float(k));
        }
        ao = clamp(ao, 0.0, 1.0) * (1.0 - 0.6 * float(steps) / float(maxSteps));
        vec3 base = hsv(u_hue + 0.22 * sqrt(trap), 0.65, 1.0);   // inner pockets one hue, outer lobes the next
        base = mix(base, hsv(u_hue - 0.1, 0.8, 0.9), exp(-30.0 * band) * 0.6);   // the equator's seams
        vec3 l = normalize(vec3(0.6, 0.8, -0.3));
        float dif = clamp(dot(n, l), 0.0, 1.0);
        float spec = pow(clamp(dot(reflect(rd, n), l), 0.0, 1.0), 32.0);
        float rim = pow(1.0 - abs(dot(n, rd)), 3.0);
        col = base * (0.15 + 0.85 * dif) * (0.25 + 0.75 * ao) + 0.6 * spec * ao;
        col += rim * hsv(u_hue + 0.5, 0.5, 0.45 + 0.8 * u_kick);
    }
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(0.4545)), 1.0);
}
