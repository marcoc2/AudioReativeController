// title: Magnetic domains (a film the chord's magnets pull into rings)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_a
// iChannel1: none
// notes: a thin magnetic film under polarised light, as garnet films are looked at: it splits by itself into
//        domains, up (bright) and down (dark), that keep apart and wind into a labyrinth. Under it
//        stand the notes of the chord, magnets on the clock of the circle of fifths with the key's
//        tonic at the top: round each the stripes close into rings, one more leaving at every beat, and the
//        film takes the note's colour (as in iris_reactor_arc and stained_glass_arc). On a new chord the old rings
//        dissolve and new ones form. It is a simulation: what each hit does stays, and grows on from there.
//          u_chord      the chord now, packed ({struck: .., part: notes})
//          u_chord_was  the chord before it (ago: 1)
//          u_chord_t    seconds since the chord came ({struck: .., part: since})
//          u_play       0..1: how hard the chord is played: the magnets' pull and the colours' light
//          u_key        the key's tonic, 0..11 (C = 0): the magnet at the top
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_bass       0..1: a field over the whole film: the bright domains swallow the dark ones, until
//                       only bubbles are left; when it stops, the labyrinth grows back
//          u_kick_t     seconds since the last kick: a ring runs out from the middle, turning up to down
//          u_snare_t    seconds since the last snare: a burst of heat, the stripes break into grains
//          u_hat_n      hats so far ({count: .., per: song}): each moves the lamp one step round the clock
//          u_hat_t      seconds since the last hat: the walls between domains flash
//          u_crash      pulse 1 -> 0: too hot to be a magnet: the film melts white, and freezes anew
//          u_voice      0..1: the oily rainbow on the film
//          u_bar        the song's place in bars ({bar: {steady: true}}): the rings, a slow swell of the view
//          u_beats      beats in a bar: rings a bar
//          u_high       how far up the frame the clock's middle sits, in half its short side

uniform float u_hat_n = 3.0;
uniform float u_hat_t = 9.0;
uniform float u_voice = 0.5;

vec3 hueOf(float h) {
    vec3 c = clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return 0.02 + 0.98 * c * c * (3.0 - 2.0 * c);
}

// the film at a cell's place, smooth between cells (a cubic B-spline in four looks)
float film(vec2 g) {
    vec2 size = vec2(textureSize(iChannel0, 0)), top = vec2(grid()) - 1.5;
    g = clamp(g, vec2(1.5), top) - 0.5;
    vec2 i = floor(g), f = g - i, f2 = f * f, f3 = f2 * f;
    vec2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0, w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0, w3 = f3 / 6.0, w2 = 1.0 - w0 - w1 - w3;
    vec2 a = w0 + w1, b = w2 + w3, pa = min(i - 0.5 + w1 / a, top), pb = min(i + 1.5 + w3 / b, top);
    return a.y * (a.x * texture(iChannel0, vec2(pa.x, pa.y) / size).x + b.x * texture(iChannel0, vec2(pb.x, pa.y) / size).x)
         + b.y * (a.x * texture(iChannel0, vec2(pa.x, pb.y) / size).x + b.x * texture(iChannel0, vec2(pb.x, pb.y) / size).x);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float cells = side() / min(iResolution.x, iResolution.y), half_ = 0.5 * side();
    vec2 mid = 0.5 * vec2(grid()) + vec2(0.0, u_high) * half_, g = fragCoord * cells;
    g = mid + (g - mid) * (0.965 + 0.03 * sin(u_bar * TAU / 8.0));
    vec2 p = placeOf(g);

    // the film, its slope
    float e = 1.0, u = film(g);
    vec2 slope = vec2(film(g + vec2(e, 0.0)) - film(g - vec2(e, 0.0)), film(g + vec2(0.0, e)) - film(g - vec2(0.0, e))) / (2.0 * e);
    // the kick: a ring that turns it over, running out
    float kt = max(u_kick_t, 0.0), run = length(p) - kt * 3.4, ring = run * run / 0.0121, turned = exp(-ring * ring) * smoothstep(0.75, 0.35, kt);
    u = mix(u, -u, turned);
    slope *= 1.0 - 2.0 * turned;
    u += 0.55 * exp(-9.0 * kt);                                          // and the bright domains swell all over

    // whose colour: the nearest magnets'
    vec3 own = vec3(0.0), second = vec3(0.0);
    float sum = 1e-6, pull = 0.0, nearest = 9.0;
    for (int i = 0; i < 8; i++) { vec4 m = magnet(i); if (m.z > 0.005) nearest = min(nearest, length(p - m.xy)); }
    for (int i = 0; i < 8; i++) {
        vec4 m = magnet(i);
        if (m.z < 0.005) continue;
        float r = length(p - m.xy), w = m.z * exp(-11.0 * (r - nearest));
        own += w * hueOf(u_hue + m.w / 12.0);
        second += w * hueOf(u_hue + (m.w + 1.0) / 12.0);
        sum += w;
        pull += m.z * exp(-r * r / 0.09);
    }
    own /= sum;
    second /= sum;
    if (sum < 1e-5) { own = hueOf(u_hue); second = own; }

    // the domains as low hills, lit by a lamp that goes round with the hat
    float steep = length(slope), aa = max(steep * cells, 0.02);
    float up = smoothstep(-aa, aa, u), over = u / max(steep * 1.15, 0.05), wall = exp(-over * over) * smoothstep(0.02, 0.10, steep);
    vec3 n = normalize(vec3(-slope * 4.2 * (1.0 - 0.75 * u * u), 1.0));
    float a = (floor(u_hat_n + 0.5) - exp(-20.0 * max(u_hat_t, 0.0))) * TAU / 12.0, flash = exp(-9.0 * max(u_hat_t, 0.0));
    vec3 l = normalize(vec3(1.25 * vec2(sin(a), cos(a)) - 0.35 * p, 0.85)), v = normalize(vec3(-0.25 * p, 1.0));
    float lit = max(dot(n, l), 0.0), shine = pow(max(dot(reflect(-l, n), v), 0.0), 22.0);
    // an oily film: the colour turns with the slope and the thickness
    float film_ = 0.9 * dot(n.xy, vec2(0.6, 0.8)) + 0.35 * u + 0.5 * length(p) - u_bar / 8.0;
    vec3 oil = 0.5 + 0.5 * cos(TAU * (film_ + vec3(0.0, 0.33, 0.67)));

    float light = 0.50 + 0.65 * u_play;
    vec3 bright = own * light * (0.45 + 0.80 * lit) * (1.0 + 0.25 * pull);
    vec3 dark = (0.045 * second + 0.02 * own) * (0.5 + lit) + 0.10 * second * smoothstep(-0.6, -1.0, u);
    vec3 col = mix(dark, bright, up);
    col = mix(col, col * (0.35 + 1.5 * oil), 0.18 + 0.42 * u_voice);
    col += oil * (0.04 + 0.16 * u_voice) * (1.0 - up) * smoothstep(0.02, 0.2, steep);
    col += (0.10 + 0.55 * shine) * shine * mix(vec3(1.0), own, 0.25);
    col += wall * mix(own, vec3(1.0), 0.45) * (0.16 + 0.95 * flash);
    // heat shows
    float hot = 0.55 * exp(-11.0 * max(u_snare_t, 0.0)) + 0.75 * u_crash * u_crash;
    col += hot * mix(own, vec3(1.0), 0.6) * (0.25 + 0.75 * up);
    col += turned * own * 0.35;
    col *= 1.0 - 0.25 * smoothstep(0.7, 1.9, length(p));
    float top = max(col.r, max(col.g, col.b));                          // brighter, never paler
    col *= (1.0 - exp(-1.5 * top)) / max(top, 1e-4);
    fragColor = vec4(pow(col, vec3(0.88)), 1.0);
}
