// title: Fractal ribbons
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_c
// iChannel1: none
// notes: five ribbons of light, one for each part of the band, in a space that keeps folding. On each beat a
//        new mirror slides in and folds everything once more, and the oldest slides out, so the figure is
//        always four beats of folds deep and never repeats. A ribbon starts in the middle with what is heard now,
//        and the sound runs out along it both ways until it meets a mirror (a quarter to half a bar): it is as wide and bright as the part was loud, and
//        coloured by note (place on the circle of fifths, as in stained_glass_arc). A high note twists it tighter.
//        The voice has a white-hot middle, the bass two rails, the guitar the chord's three notes side by
//        side, the organ the same three in slats, and the drums are black and white.
//          u_note1      the MIDI note of the voice ({tune: voice.mp3} or {voice: {track: ..}})
//          u_level1     0..1: how loud it is: its ribbon's width and light
//          u_note2      the note of the bass
//          u_level2     0..1: how loud it is
//          u_note3      the note that takes the voice's ribbon while it rests (a riff)
//          u_level3     0..1: how loud it is
//          u_chord      the chord now, packed ({struck: .., part: notes}): the guitar's and the organ's colours
//          u_guitar     0..1: how loud the guitar is
//          u_organ      0..1: how loud the organ is
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_kick_t     seconds since the last kick: a light that runs along every ribbon, a swell on the drums'
//          u_snare_t    seconds since the last snare: a chequered stretch on the drums' ribbon
//          u_hat_t      seconds since the last hat: a short one
//          u_crash_t    seconds since the last crash: a long white one
//          u_bar        the song's place in bars ({bar: {steady: true}}): the folding
//          u_steps      steps in the bar, four to a beat ({groove: .., part: steps}): folds in a bar
//          u_high       how far up the frame the middle is, in half its short side
//          u_lens       0..1: how much the lens glows, and splits colours at the edges

uniform float u_lens = 0.6;
uniform float u_high = 0.0;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y);
    vec2 mid = 0.5 * iResolution.xy + vec2(0.0, 0.5 * u_high * side), off = (fragCoord - mid) / side, s = (fragCoord - mid) * u_lens * 0.007 * dot(off, off);
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    vec3 glow = vec3(0.0);
    for (int i = 0; i < 24; i++) {
        float a = (float(i) + grain) * 2.3999632;
        glow += max(texture(iChannel0, (fragCoord + sqrt((float(i) + 0.5) / 24.0) * vec2(cos(a), sin(a)) * 0.030 * side) / iResolution.xy).rgb - 0.35, 0.0);
    }
    vec3 col = vec3(texture(iChannel0, (fragCoord + s) / iResolution.xy).r, texture(iChannel0, fragCoord / iResolution.xy).g, texture(iChannel0, (fragCoord - s) / iResolution.xy).b);
    col += u_lens * 0.55 * glow / 24.0;
    float top = max(col.r, max(col.g, col.b));
    col *= (1.0 - exp(-1.8 * top)) / max(top, 1e-4);
    fragColor = vec4(pow(max(col, 0.0), vec3(0.80)) + (grain - 0.5) / 255.0, 1.0);
}
