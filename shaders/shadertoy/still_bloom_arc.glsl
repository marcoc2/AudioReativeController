// title: Still bloom (a woven rainbow flower that seems to grow and never moves)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: an illusion. Ten ribbons turn out of the middle one way and ten the other, woven over and under, on plain grey.
//        Nothing in the drawing moves: only the colours run across each ribbon, between a pale and a dark outline, and the eye
//        sees the whole flower growing for ever. When the colours run the other way it shrinks. So the song moves
//        light and colour, never the shape (but for the bass, a little, and slowly).
//          u_bar        the song's place in bars ({bar: {steady: true}}): the colours go round twice in a bar
//          u_speed      how fast they go round, 1 as drawn (hold it: it is not for a signal)
//          u_flips      crashes so far ({count: .., per: song}): each turns the growing into shrinking, or back
//          u_flip_t     seconds since the last crash: the turn takes a third of a second
//          u_way        1 it grows (after an even number of crashes), -1 it shrinks; 0.5 is a weaker illusion
//          u_chords     chords so far ({struck: .., part: count}): each pushes the colours a third of the way round
//          u_chord_t    seconds since the chord came ({struck: .., part: since}): the push
//          u_kick_t     seconds since the last kick: a ring of light runs out along the ribbons
//          u_kick       how bright that is, 0..2
//          u_snare_t    seconds since the last snare: the outlines flash
//          u_level      how loud the voice is, 0..1: how strong the colours are
//          u_low        how loud the bass is, 0..1: how wide the ribbons are
//          u_zoom       how near the flower is, 1 as drawn (hold it)
//          u_fine       1 draft, 2 fine, 3 finer: how many times a side each point is drawn

uniform float u_bar = 20.0;
uniform float u_speed = 1.0;
uniform float u_flips = 0.0;
uniform float u_flip_t = 9.0;
uniform float u_way = 1.0;
uniform float u_chords = 0.0;
uniform float u_chord_t = 9.0;
uniform float u_kick_t = 9.0;
uniform float u_kick = 1.0;
uniform float u_snare_t = 9.0;
uniform float u_level = 1.0;
uniform float u_low = 0.4;
uniform float u_zoom = 1.0;
uniform float u_fine = 2.0;

const float TAU = 6.2831853;
const float ARMS = 10.0, CURL = 0.552, RING = 0.361;                  // ribbons each way, how much they turn on the way out, where a ring of crossings is
const float GREY = 0.494;

// Across a ribbon, in hundredths of the space between two, from the edge nearer the middle (-14) to the outer one (14): how strong
// the colour is, how far round the wheel, and the pale and dark outline.
const float STRONG[29] = float[29](0.005, 0.01, 0.027, 0.068, 0.11, 0.20, 0.32, 0.455, 0.69, 0.92, 0.985, 0.99, 0.99, 1.0, 1.0,
                                   1.0, 1.0, 1.0, 0.99, 0.965, 0.80, 0.515, 0.345, 0.245, 0.15, 0.085, 0.043, 0.017, 0.005);
const float ROUND[29] = float[29](0.484, 0.451, 0.414, 0.373, 0.293, 0.205, 0.176, 0.197, 0.222, 0.211, 0.175, 0.132, 0.088, 0.044, 0.0,
                                  -0.044, -0.089, -0.133, -0.178, -0.224, -0.280, -0.375, -0.506, -0.586, -0.595, -0.573, -0.560, -0.518, -0.463);
const float LINE[29] = float[29](0.0, -0.008, -0.031, -0.051, -0.051, -0.031, 0.004, 0.027, 0.016, -0.008, -0.012, -0.012, -0.008, -0.008, -0.008,
                                 -0.008, -0.008, -0.008, -0.008, -0.008, 0.004, 0.027, 0.020, -0.014, -0.047, -0.055, -0.043, -0.016, 0.0);

/** One ribbon at u (0 its middle, + outwards): its colour about the grey, in w how much it hides, and how dark its outline is. */
vec4 ribbon(float u, float turn, float way, float strong, float snare, out float dark) {
    float x = clamp(u * 100.0 + 14.0, 0.0, 27.999), f = fract(x), y = 28.0 - x, g = fract(y);
    int i = int(x), j = min(int(y), 27);
    float a = mix(STRONG[i], STRONG[i + 1], f) * strong * step(abs(u), 0.14), l = mix(LINE[i], LINE[i + 1], f);
    float h = way > 0.0 ? mix(ROUND[i], ROUND[i + 1], f) : mix(ROUND[j], ROUND[j + 1], g);           // the other way: seen in a mirror
    dark = min(l, 0.0);
    vec3 c = vec3(l - dark + snare * 0.36 * exp(-pow((abs(u) - 0.072) / 0.014, 2.0)));
    c += 0.459 * a * cos(TAU * (turn + abs(way) * h + vec3(0.0, 1.0, -1.0) / 3.0));
    return vec4(c, 1.0 - smoothstep(0.065, 0.130, abs(u)));
}

vec3 flower(vec2 p) {
    float r = max(length(p), 1e-4), far = log(r / RING), th = atan(p.y, p.x);
    float back = mod(floor(u_flips + 0.5), 2.0) > 0.5 ? -1.0 : 1.0;
    float way = u_way * back * mix(-1.0, 1.0, smoothstep(0.0, 0.33, u_flip_t));
    if (u_flips < 0.5) way = u_way;
    float turn = 2.0 * u_bar * u_speed + (u_chords - 1.0 + (1.0 - exp(-u_chord_t / 0.09))) / 3.0;
    vec2 v = ARMS * (th + vec2(1.0, -1.0) * CURL * far) / TAU, n = floor(v + 0.5), u = (v - n) * vec2(1.0, -1.0);
    u /= 0.92 + 0.20 * clamp(u_low, 0.0, 1.0);
    vec2 t = turn - n / ARMS + vec2(-0.425, -0.19) + vec2(0.16, -0.148) * far;
    float seen = 1.0 / (1.0 + pow(0.10 / r, 3.2));                    // the middle, where the ribbons are thinner than a line
    float strong = mix(0.80, 1.0, clamp(u_level, 0.0, 1.0));
    float snare = exp(-u_snare_t / 0.11);
    vec2 dark;
    vec4 a = ribbon(u.x, t.x, way, strong, snare, dark.x), b = ribbon(u.y, t.y, way, strong, snare, dark.y);
    if (mod(n.x - n.y, 2.0) < 0.5) { vec4 s = a; a = b; b = s; dark = dark.yx; }      // over, under, over
    vec3 c = a.rgb + b.rgb * (1.0 - a.w) + min(dark.x, dark.y * (1.0 - a.w));   // where two outlines meet, one is enough
    float on = max(a.w, b.w);
    float ring = exp(-pow((log(r) + 2.6 - 9.0 * u_kick_t) / 0.45, 2.0)) * exp(-u_kick_t / 0.35);
    c += on * u_kick * ring * (0.22 + 0.45 * max(c, 0.0));
    return GREY + c * seen;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y);
    int n = int(clamp(u_fine, 1.0, 4.0));
    vec3 col = vec3(0.0);
    for (int i = 0; i < n * n; i++) {
        vec2 o = (vec2(i % n, i / n) + 0.5) / float(n);
        col += clamp(flower((2.0 * (floor(fragCoord) + o) - iResolution.xy) / (side * u_zoom)), 0.0, 1.0);
    }
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    fragColor = vec4(col / float(n * n) + (grain - 0.5) / 255.0, 1.0);
}
