// title: Squiggles
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b
// iChannel1: none
// notes: neon creatures that crawl over a mirror of black and white squares, one for each voice, and each is
//        the melody it sings: the head rises and sinks with the note, and the body is the path it took, so the
//        last beats of the tune trail behind it, coloured by note (place on the circle of fifths, as in
//        stained_glass_arc). Where it was silent the body is dark glass; after a second of rest it falls
//        asleep. Behind the three singers, three little ones hold the notes of the chord. The drums are written
//        into the bodies too: a kick swells them, a hat puts a white ring round them, and both travel to the tail.
//        The floor goes by two squares a beat.
//          u_note1      the MIDI note of the one in front ({tune: voice.mp3} or {voice: {track: ..}})
//          u_level1     0..1: how loud it sings; 0 and it goes dark, then sleeps
//          u_low1       the note at which it lies on the floor; it rises from there
//          u_mouth1     0..1: how open its mouth is ({mouth: voice.mp3, part: open})
//          u_note2      the note of the fat one on the left (a bass)
//          u_level2     0..1: how loud it is
//          u_low2       its note on the floor
//          u_note3      the note of the thin one on the right
//          u_level3     0..1: how loud it is
//          u_low3       its note on the floor
//          u_chord      the chord now, packed ({struck: .., part: notes}): the three little ones
//          u_play       0..1: how loud the chord is played
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_kick_t     seconds since the last kick: a swelling in the bodies, a ring of light on the floor
//          u_snare_t    seconds since the last snare: they all blink
//          u_flinch     0..1: just before a snare ({before: ..}): they duck and squint
//          u_hat_t      seconds since the last hat: a white ring down the bodies
//          u_crash      pulse 1 -> 0: every square of the floor lights in a colour
//          u_bar        the song's place in bars ({bar: {steady: true}}): the floor's travel, the camera's sway
//          u_beats      beats in a bar
//          u_high       how far up the frame the scene sits, in half its short side
//          u_lens       0..1: how much a lens blurs what is near and far, and splits its colours at the edges

uniform float u_lens = 0.6;

float blurOf(float depth) { return u_lens * clamp(abs(1.0 / 6.0 - 1.0 / max(depth, 1.0)) * 10.0 - 0.30, 0.0, 1.0); }

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 mid = 0.5 * iResolution.xy, off = (fragCoord - mid) / iResolution.y;
    float side = min(iResolution.x, iResolution.y), split = u_lens * 0.010 * dot(off, off) * 4.0;
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    float r0 = blurOf(texelFetch(iChannel0, ivec2(fragCoord), 0).w) * 0.013 * side;
    vec3 sum = vec3(0.0);
    float n = 0.0;
    for (int i = 0; i < 28; i++) {
        float a = (float(i) + grain) * 2.3999632, r = sqrt((float(i) + 0.5) / 28.0) * max(r0, 0.35);
        vec2 q = fragCoord + r * vec2(cos(a), sin(a)), s = (q - mid) * split;
        vec4 g = texture(iChannel0, q / iResolution.xy);
        float w = r < 1.0 ? 1.0 : clamp(blurOf(g.w) * 0.013 * side - r + 1.5, 0.05, 1.0);      // what is sharp does not spill
        vec3 c = vec3(texture(iChannel0, (q + s) / iResolution.xy).r, g.g, texture(iChannel0, (q - s) / iResolution.xy).b);
        sum += c * w;
        n += w;
    }
    vec3 col = sum / n;
    float top = max(col.r, max(col.g, col.b));
    col *= (1.0 - exp(-1.6 * top)) / max(top, 1e-4);
    fragColor = vec4(pow(max(col, 0.0), vec3(0.80)) + (grain - 0.5) / 255.0, 1.0);
}
