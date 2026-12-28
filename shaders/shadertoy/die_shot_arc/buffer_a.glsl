// title: The chip that plays: what each note did
// iChannel0: buffer_a

float at(float note, float hour) {                      // 1 if the note is the one of this hour of the clock
    float n = floor(note + 0.5);
    return clockOf(n) == hour ? smoothstep(0.55, 0.40, abs(note - n)) : 0.0;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= 64 || c.y >= (DRUMS + 1) * 4) return;
    int block = c.y / 4;
    float k = float(c.x + 64 * (c.y % 4)), now = floor(beatNow() * A_BEAT), i = now - mod(now - k, float(KEPT));   // the moment kept here
    fragColor = texelFetch(iChannel0, c, 0);
    if (iFrame > 0 && texelFetch(iChannel0, cell(i, DRUMS), 0).w == i) return;
    if (block == DRUMS) {
        fragColor = vec4(exp(-15.0 * max(u_kick_t, 0.0)), exp(-15.0 * max(u_snare_t, 0.0)), exp(-26.0 * max(u_hat_t, 0.0)), i);
        return;
    }
    float h = float(block), chord = u_chord < 0.5 ? 0.0 : max(at(noteOf(0), h), max(at(noteOf(1), h), at(noteOf(2), h)));
    fragColor = iFrame < 1 ? vec4(0.0) : vec4(at(u_note1, h) * u_level1, at(u_note2, h) * u_level2, at(u_note3, h) * u_level3, chord * u_play);
}
