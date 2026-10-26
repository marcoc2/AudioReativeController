// title: Escape-time fractals (Mandelbrot to Julia, Phoenix, Burning Ship, Multibrot)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: four escape-time fractals of the complex plane, each with its own home view:
//        0 z -> z^2 + c (Mandelbrot), 1 Phoenix (z -> z^2 + c + q * the z before),
//        2 Burning Ship (z -> (|x| + i|y|)^2 + c), 3 Multibrot z -> z^4 + c.
//        The weave slides any of them from its parameter plane (z starts at 0, c is the
//        point) to one of its Julia sets (z starts at the point, c is fixed on a ring).
//        Coloured by a smooth iteration count (no bands), with orbit traps drawn as bright
//        threads where the orbit grazes the real axis; the metal finish reads the count as a
//        height and lights it (written from scratch).
//          u_formula  which fractal, 0..3 (0 Mandelbrot, 1 Phoenix, 2 Burning Ship,
//                     3 Multibrot); the fraction crossfades to the next one (bar: step 1
//                     moves on each bar, melting over morph seconds)
//          u_weave    0..1: from the parameter plane (0) to a Julia set (1)
//          u_k        the Julia constant, as turns round the formula's ring, 0..1 (only seen when u_weave is above 0)
//          u_phoenix  Phoenix's q, -1..0.5 (-0.5 the classic bird)
//          u_zoom     zoom in octaves, 0..12 (each doubles it; 32-bit floats blur past ~15)
//          u_cx, u_cy the view's centre, moved from the formula's home spot, -2..2
//          u_spin     the view's turn, in turns (0..1 once round)
//          u_trap     0..1: how bright the orbit-trap threads are
//          u_metal    0..1: from flat colour (0) to embossed, lit metal (1)
//          u_kick     pulse 1 -> 0: the view punches in a little and the threads flash
//          u_hue      the colour, 0..1 round the colour wheel (harmony:)
//          u_steps    quality, 0.25..3: 1 normal (2x2 samples a pixel), 0.5 fast (the Live preview), 2 fine

uniform float u_formula = 0.0;
uniform float u_weave = 0.0;
uniform float u_k = 0.0;
uniform float u_phoenix = -0.5;
uniform float u_zoom = 0.0;
uniform float u_cx = 0.0;
uniform float u_cy = 0.0;
uniform float u_spin = 0.0;
uniform float u_trap = 0.3;
uniform float u_metal = 0.6;
uniform float u_kick = 0.0;
uniform float u_hue = 0.6;
uniform float u_steps = 1.0;

vec3 hsv(float h, float s, float v) {
    vec3 k = fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0;
    return v * mix(vec3(1.0), clamp(abs(k - 3.0) - 1.0, 0.0, 1.0), s);
}

vec2 csq(vec2 a) { return vec2(a.x * a.x - a.y * a.y, 2.0 * a.x * a.y); }

// each formula's home view: centre (xy) and half the width (z) of the short side
vec3 home(int f) {
    if (f == 1) return vec3(0.0, 0.0, 1.6);
    if (f == 2) return vec3(-0.45, 0.45, 1.6);
    if (f == 3) return vec3(0.0, 0.0, 1.4);
    return vec3(-0.75, 0.1, 1.6);
}

// the ring the Julia constant travels: near each set's edge, where its Julia sets are lace
float ring(int f) {
    if (f == 1) return 0.5667;
    if (f == 2) return 1.1;
    if (f == 3) return 0.95;
    return 0.7885;
}

float gPoint, gLine;

// the smooth count of steps before the orbit of p leaves (-1: it never does)
float escape(int f, vec2 p, int iters) {
    if (f == 2) p.y = -p.y;                               // the ship sails upright
    float w = clamp(u_weave, 0.0, 1.0);
    float a = 6.2831853 * u_k;
    vec2 z = w * p, c = mix(p, ring(f) * vec2(cos(a), sin(a)), w), prev = vec2(0.0);
    float degree = f == 3 ? 4.0 : 2.0;
    gPoint = 1e9;
    gLine = 1e9;
    for (int i = 0; i < 2000; i++) {
        if (i >= iters) break;
        vec2 next;
        if (f == 1) next = csq(z) + c + u_phoenix * prev;
        else if (f == 2) next = csq(abs(z)) + c;
        else if (f == 3) next = csq(csq(z)) + c;
        else next = csq(z) + c;
        prev = z;
        z = next;
        float m = dot(z, z);
        gPoint = min(gPoint, m);
        if (i >= 2) gLine = min(gLine, abs(z.y));        // the first steps' threads are straight lines
        if (m > 256.0) return max(0.0, float(i) + 1.0 - log(0.5 * log2(m)) / log(degree));
    }
    return -1.0;
}

vec3 shade(int f, vec2 frag) {
    vec3 h = home(f);
    float w = clamp(u_weave, 0.0, 1.0);
    vec2 centre = mix(h.xy, vec2(0.0), w) + vec2(u_cx, u_cy);
    float halfw = mix(h.z, 1.6, w) * exp2(-u_zoom - 0.25 * u_kick);
    float px = 2.0 * halfw / min(iResolution.x, iResolution.y);        // one pixel in the plane
    float sa = sin(6.2831853 * u_spin), ca = cos(6.2831853 * u_spin);
    vec2 uv = (frag - 0.5 * iResolution.xy) * px;
    vec2 p = centre + vec2(ca * uv.x - sa * uv.y, sa * uv.x + ca * uv.y);
    int iters = int(min(1500.0, (160.0 + 70.0 * max(u_zoom, 0.0)) * clamp(u_steps, 0.5, 3.0)));
    float n = escape(f, p, iters);
    float point = gPoint, line = gLine;
    if (n < 0.0)                                          // inside: dark, tinted by how near the orbit came to 0
        return hsv(u_hue + 0.5, 0.55, 0.03 + 0.16 * exp(-3.0 * sqrt(point)));
    float s = sqrt(n);
    float glow = 0.12 + 0.88 * (1.0 - exp(-n / 7.0));   // dark far out, bright along the edge
    vec3 base = hsv(u_hue + 0.05 * s, 0.7, glow * (0.72 + 0.28 * sin(0.8 * s)));
    base += (u_trap + 0.8 * u_kick) * exp(-40.0 * line / max(1.0, 0.2 * s)) * hsv(u_hue + 0.5, 0.35, 1.0);
    if (u_metal > 0.01) {                                 // the count as a height, lit from the top left
        float nx = escape(f, p + vec2(ca, sa) * px, iters);
        float ny = escape(f, p + vec2(-sa, ca) * px, iters);
        vec3 nrm = vec3(0.0, 0.0, 1.0);
        if (nx >= 0.0 && ny >= 0.0)
            nrm = normalize(vec3(-(log(1.0 + nx) - log(1.0 + n)), -(log(1.0 + ny) - log(1.0 + n)), 0.04));
        vec3 l = normalize(vec3(-0.5, 0.6, 0.65));
        float dif = clamp(dot(nrm, l), 0.0, 1.0);
        float spec = pow(clamp(dot(reflect(-l, nrm), vec3(0.0, 0.0, 1.0)), 0.0, 1.0), 24.0);
        vec3 lit = base * (0.25 + 0.75 * dif) + 0.6 * spec * hsv(u_hue + 0.1, 0.2, 1.0);
        base = mix(base, lit, clamp(u_metal, 0.0, 1.0));
    }
    return clamp(base, 0.0, 1.0);
}

vec3 picture(int f, vec2 fragCoord) {
    int aa = u_steps >= 2.0 ? 3 : (u_steps >= 1.0 ? 2 : 1);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            if (i >= aa || j >= aa) continue;
            sum += shade(f, fragCoord + (vec2(i, j) + 0.5) / float(aa) - 0.5);
        }
    return sum / float(aa * aa);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float k = floor(u_formula);
    float blend = smoothstep(0.0, 1.0, u_formula - k);
    int f0 = int(mod(k, 4.0)), f1 = int(mod(k + 1.0, 4.0));
    vec3 col = picture(f0, fragCoord);
    if (blend > 0.001) col = mix(col, picture(f1, fragCoord), blend);
    fragColor = vec4(col, 1.0);
}
