// title: Voxel glyph
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b
// iChannel1: none
// notes: hundreds of cubes with op-art faces that gather to write the name of the chord (A, F#m, D7M) and
//        have it written the moment it sounds: the score knows what is coming. A big letter, its sign and its kind to the
//        right of it. The cubes with no place in the word drift behind. The front is black and white, the
//        sides wear the chord's colours (a note's place on the circle of fifths, as in stained_glass_arc). Motif: the swarms of
//        cubes of Pai Lactobacillus, drawn from scratch.
//          u_chord      the chord now, packed ({struck: {score: ..}, part: notes}): the word
//          u_since      seconds since it sounded ({struck: .., part: since}): it flashes
//          u_next       the chord that comes ({struck: .., ago: -1}): the word they gather to write
//          u_next_t     seconds until it sounds, below 0 ({struck: .., part: since, ago: -1})
//          u_gather     seconds the cubes take from one word to the next (at most 0.62 of the chord)
//          u_flats      1: black notes are written as flats (Bb), 0: as sharps (A#)
//          u_kick_t     seconds since the last kick: the word opens, a square frame runs out over the wall
//          u_snare_t    seconds since the last snare: every cube turns a quarter, left to right
//          u_snare_n    snares so far ({count: .., per: song}): which face they show
//          u_crash_t    seconds since the last crash: it throws them all apart
//          u_kicks      the bar's kicks ({groove: ..}): the word is the bar, left to right; its columns jump on their step
//          u_snares     the bar's snares, the same way
//          u_hats       the bar's hats, a smaller jump
//          u_steps      steps in the bar ({groove: .., part: steps})
//          u_hat_t      seconds since the last hat: some of the loose cubes glint
//          u_note1      the MIDI note of the voice: how high its band of colour crosses the word, and which colour
//          u_level1     0..1: how loud it is
//          u_note2      the note of the bass: the colour that climbs the wall from below
//          u_level2     0..1: how loud it is: how far up
//          u_guitar     0..1: how loud the guitar is: how bright the loose cubes are
//          u_organ      0..1: how loud the organ is: the chord's colours come down the wall from above
//          u_bar        the song's place in bars ({bar: {steady: true}}): the camera's swing, the wall's code, the columns
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_high       how far up the frame the middle is, in half its short side
//          u_lens       0..1: how much the lights glow

uniform float u_lens = 0.5;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y), grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    vec3 col = texelFetch(iChannel0, ivec2(fragCoord), 0).rgb, glow = vec3(0.0);
    for (int i = 0; i < 28; i++) {
        float a = (float(i) + grain) * 2.3999632;
        glow += max(texture(iChannel0, (fragCoord + pow((float(i) + 0.5) / 28.0, 0.75) * vec2(cos(a), sin(a)) * 0.026 * side) / iResolution.xy).rgb - 0.55, 0.0);
    }
    col += u_lens * 0.7 * glow / 28.0;
    float top = max(col.r, max(col.g, col.b));
    col *= (1.0 - exp(-1.9 * top)) / max(top, 1e-4);
    fragColor = vec4(pow(max(col, 0.0), vec3(0.80)) + (grain - 0.5) / 255.0, 1.0);
}
