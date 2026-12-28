// title: Hex city (a city of hollow hexagonal columns with neon rims)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_a mipmap
// iChannel1: buffer_c
// notes: a camera flies over a city without end, of hollow hexagonal columns: tubes in tubes that slide like a telescope,
//        dark metal with neon rims. A column is a note (one to the right is a fifth up, one up to the right a major third),
//        so the three notes of a chord are three columns that touch, all over the city.
//          u_chord      the chord now, packed ({struck: .., part: notes}): its columns rise and shine; its notes are the colours
//          u_chord1     the one before it ({.., ago: 1}), that gives way over a third of a second
//          u_chord_t    seconds since the chord was struck ({.., part: since})
//          u_kick_t     seconds since the last kick: a wave of light runs out through the city and lifts it
//          u_snare_t    seconds since the last snare: a column blazes and lights the ones round it
//          u_snare_t1   seconds since the one before it ({since: .., nth: 1})
//          u_snare_n    snares so far ({count: .., per: song}): which column
//          u_hat_t      seconds since the last hat: panes light up, the bar from left to right
//          u_crash_t    seconds since the last crash: every rim lights up
//          u_voice      how loud the voice is, 0..1: it draws a trail of columns ahead, and is the ball's sun
//          u_note       the note it sings (MIDI pitch): the higher, the further right
//          u_low        the note at the trail's left end
//          u_top        the note at its right end
//          u_relief     how hilly the city is, 0..1
//          u_rings      how far the tubes slide in and out, 0..1
//          u_bar        the song's place in bars ({bar: {steady: true}}): the camera travels with it
//          u_bar_s      seconds a bar lasts: a column that blazed stays in its place as the camera flies on
//          u_cut        bars the world keeps a shape: ground, ground and roof, tube, ball
//          u_from       the bar the phrases are counted from
//          u_melt       bars it takes to melt into the next one
//          u_form       the shape by hand: 0 ground, 1 roof, 2 tube, 3 ball, and between them (-1: by the phrases)
//          u_core       how bright the sun at the ball's pole is, 0..1
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_high       how far up the frame the middle of the picture sits, in half its short side
//          u_fine       samples a pixel's side, 1 to 3
//          u_glow       how much light the lens spreads

uniform float u_glow = 1.0;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.xy, c = uv - 0.5;
    float away = dot(c, c) * 2.0, soft = smoothstep(0.18, 0.85, away) * 0.016;           // the edges are out of the lens's focus
    float lod = log2(max(soft * iResolution.x * 0.42, 1.0));
    vec3 col = vec3(0.0), all_ = vec3(0.0);
    for (int i = 0; i < 24; i++) {
        float f = (float(i) + 0.5) / 24.0, s = 2.0 * f - 1.0, g = float(i) * 2.39996;
        vec2 at = uv + c * s * (0.0010 + 0.0075 * away) + sqrt(f) * soft * vec2(cos(g), sin(g) * iResolution.x / iResolution.y);
        vec3 w = max(vec3(1.0 - 2.0 * f, 1.0 - 2.0 * abs(f - 0.5), 2.0 * f - 1.0) + vec3(0.12), 0.0);       // red falls inside, blue outside
        col += w * textureLod(iChannel0, at, lod).rgb; all_ += w;
    }
    col = col / all_ + u_glow * 0.62 * texture(iChannel1, uv).rgb;
    col *= 1.0 - 0.75 * smoothstep(0.20, 0.95, away);
    float top = max(col.r, max(col.g, col.b)), m = 1.0 - exp(-top * 1.9);
    col = mix(col / max(top, 1e-4), vec3(1.0), 0.85 * smoothstep(0.9, 5.5, top)) * m;      // only what is very bright goes white
    col *= col / (col + 0.012);
    fragColor = vec4(pow(col, vec3(1.0 / 1.75)) + (fract(sin(dot(fragCoord, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0, 1.0);
}
