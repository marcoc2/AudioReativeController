// title: Wah lens
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: frame
// notes: what a solo does to a picture. A wah pedal lets one band of the sound through and slides it; this does the
//        same to the picture's detail: closed it is dark and soft, only the broad shapes; halfway its middle shapes
//        stand out; open every edge is there, bright. A bend pushes the picture like a string, at the height of the
//        note; vibrato runs along it as a ripple; a held note glows; in a rest it all dims.
//          u_wah     0..1: the pedal, closed .. open ({lead: solo.wav, part: wah})
//          u_quack   0..1: it opening just now: the colours come apart (part: quack)
//          u_note    the note, a MIDI pitch (part: note)
//          u_low     the note at the bottom of the picture
//          u_top     the note at its top
//          u_bend    semitones the note is pushed (part: bend)
//          u_shake   0..1: vibrato (part: shake)
//          u_hold    0..1: how long the note has been held (part: hold)
//          u_level   0..1: how strongly it sounds (part: level)
//          u_mix     0..1: how much of all this (1: all)

uniform float u_wah = 0.5;
uniform float u_quack = 0.0;
uniform float u_note = 60.0;
uniform float u_low = 48.0;
uniform float u_top = 74.0;
uniform float u_bend = 0.0;
uniform float u_shake = 0.0;
uniform float u_hold = 0.0;
uniform float u_level = 1.0;
uniform float u_mix = 1.0;

vec3 at(vec2 p) {                                       // mirrored past the edges
    p = 1.0 - abs(1.0 - mod(p, 2.0));
    return texture(iChannel0, p).rgb;
}

vec3 soft(vec2 p, vec2 r) {                             // the mean round p, a spiral of 14
    vec3 sum = at(p);
    for (int i = 1; i < 14; i++) {
        float a = 2.39996 * float(i);
        sum += at(p + r * sqrt(float(i) / 14.0) * vec2(cos(a), sin(a)));
    }
    return sum / 14.0;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 px = 1.0 / iResolution.xy, uv = fragCoord * px;
    float s = min(iResolution.x, iResolution.y);
    vec2 unit = s * px;                                 // the short side, in uv
    vec3 plain = at(uv);

    // the string: across the picture at the note's height, its two ends held
    float h = mix(0.16, 0.84, clamp((u_note - u_low) / max(u_top - u_low, 1.0), 0.0, 1.0));
    float near = exp(-pow((uv.y - h) / 0.20, 2.0)), bow = sin(3.14159 * uv.x);
    vec2 p = uv;
    p.y -= u_bend * 0.045 * near * bow;
    float shake = smoothstep(0.35, 1.0, u_shake) * u_level;             // a slide trembles a little too: not that
    float ripple = sin(uv.x * 34.0 - iTime * 38.0) * bow;
    p.y += shake * 0.0085 * near * ripple;
    p.x += shake * 0.0050 * near * cos(uv.y * 46.0 + iTime * 38.0);

    vec2 out_ = (uv - vec2(0.5, h)) * u_quack * 0.020;
    vec3 c = vec3(at(p + out_).r, at(p).g, at(p - out_).b);
    vec3 fineless = soft(p, 0.010 * unit), broad = soft(p, 0.050 * unit);

    // three bands of detail, and the pedal's place among them
    float w = clamp(u_wah, 0.0, 1.0);
    vec3 fine = c - fineless, middle = fineless - broad;
    vec3 col = broad * mix(0.66, 1.10, w)
             + middle * (mix(0.70, 1.15, w) + 0.75 * exp(-pow((w - 0.45) / 0.22, 2.0)))
             + fine * mix(0.10, 1.75, smoothstep(0.15, 1.0, w));
    float grey = dot(max(col, 0.0), vec3(0.2126, 0.7152, 0.0722));
    col = mix(vec3(grey), col, mix(0.72, 1.22, w));
    col += broad * broad * 0.55 * u_hold;               // a held note goes on growing
    col *= mix(0.42, 1.0, smoothstep(0.0, 0.5, u_level));
    col = max(col, 0.0);
    col = mix(col, 1.0 - exp(-col * 1.35), smoothstep(0.75, 1.4, max(col.r, max(col.g, col.b))));
    fragColor = vec4(mix(plain, clamp(col, 0.0, 1.0), u_mix), 1.0);
}
