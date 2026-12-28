// title: Comb marbling: the paint
// iChannel2: buffer_a

uniform float u_key = 0.0;
uniform float u_hue = 0.95;

const int AA = 3;                 // samples a pixel, each way
const float FLOW = 8.5;          // bundles in one unit (half the frame's short side)

vec3 hueOf(float h) {
    vec3 c = clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return 0.02 + 0.98 * pow(c, vec3(1.4));
}
vec3 ink(float note) { return hueOf(u_hue + mod(7.0 * (floor(note + 0.5) - u_key), 12.0) / 12.0); }
float band(float f, float at, float halfw, float px) { float d = abs(f - at); d = min(d, 1.0 - d); return clamp((halfw - d) / px + 0.5, 0.0, 1.0) * min(1.0, 2.0 * halfw / px); }

// the lines as they were poured: the bundle now comes out of the middle, the older ones have run up and down
vec4 lines(float w, float px) {
    float m = floor(w), f = w - m;
    vec4 sung = texelFetch(iChannel2, cell(max(m, 0.0), 2), 0);
    float chord = texelFetch(iChannel2, cell(max(m, 0.0), 6), 0).x;
    if (sung.w != m) { sung = vec4(0.0); chord = 0.0; }
    float dark = mod(floor(m * 8.0 / u_steps), 2.0);                                 // a beat on black, a beat on white
    vec3 paper = vec3(0.92), black = vec3(0.012), base = dark < 0.5 ? black : paper, other = dark < 0.5 ? paper : black, col = base;
    float loud = smoothstep(0.08, 0.8, sung.y), rough = clamp((px - 0.35) * 1.5, 0.0, 1.0), h = 0.0, b;
    b = band(f, 0.12, 0.075, px); col = mix(col, other, b); h = max(h, 0.6 * b);
    b = band(f, 0.42, 0.05 + 0.15 * loud, px); col = mix(col, loud > 0.02 ? ink(sung.x) : other, b); h = max(h, b * (0.5 + 0.5 * loud));
    if (loud > 0.3) { b = band(f, 0.42, 0.022, px); col = mix(col, vec3(1.0), 0.75 * b); }
    b = band(f, 0.80, 0.03 + 0.10 * clamp(sung.z, 0.0, 1.0), px); col = mix(col, chord > 1.0 ? ink(noteOf(chord, int(mod(m, 3.0)))) : other, b); h = max(h, 0.8 * b);
    return vec4(col, h * (1.0 - rough));
}

vec4 drop(float out_, float note, float px) {
    vec3 col = ink(note) * mix(0.55, 1.3, clamp(u_level2, 0.0, 1.0));                // the drops shine with the bass
    float ring = out_ * out_ * 4.0;                                                 // rings of one area
    float b = band(fract(ring), 0.5, 0.22, 0.10 + px);
    col = mix(col, mod(floor(ring), 2.0) < 0.5 ? vec3(0.95) : vec3(0.012), b);
    col = mix(col, vec3(0.012), smoothstep(0.93, 0.97, out_));
    return vec4(col, 1.0 - pow(out_, 6.0));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float half_ = 0.5 * min(iResolution.x, iResolution.y), light, lit = 0.0;
    vec2 mid = 0.5 * iResolution.xy + vec2(0.0, u_high * half_);
    mat2 sway = swaying();
    vec4 q[AA * AA];
    for (int i = 0; i < AA * AA; i++) {
        vec2 p = (fragCoord + (vec2(i % AA, i / AA) + 0.5) / float(AA) - 0.5 - mid) / half_;
        q[i] = undo(sway * p, light);
        lit += light / float(AA * AA);
    }
    vec4 sum = vec4(0.0);
    for (int i = 0; i < AA * AA; i++) {
        vec4 c;
        float w = poured(u_bar) - abs(q[i].y) * FLOW;
        vec2 near_ = vec2(q[i % AA < AA - 1 ? i + 1 : i - 1].y - q[i].y, q[i / AA < AA - 1 ? i + AA : i - AA].y - q[i].y);
        float px = clamp(length(near_) * FLOW * 1.2, 0.02, 1.0);
        if (q[i].w > 0.5) c = drop(q[i].z, q[i].w, 0.02);
        else c = lines(w, px);
        sum += c / float(AA * AA);
    }
    fragColor = vec4(sum.rgb + 1.4 * lit, sum.a);
}
