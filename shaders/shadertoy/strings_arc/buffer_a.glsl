// title: Strings: how each one is moving
// iChannel0: buffer_a

const float SLIDE = 14.0;               // semitones a second: faster than this is a jump
const float RAKE = 0.022;               // seconds between two strings of a strum

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= 64 || c.y > 5) return;
    float dt = iTimeDelta, bar = max(u_bar, 0.0);
    vec4 was_ = texelFetch(iChannel0, ivec2(0, 3), 0), had = texelFetch(iChannel0, ivec2(1, 3), 0);
    bool start = iFrame < 1 || abs(bar - was_.x) > 1.0;
    vec4 s = start ? vec4(0.0, 0.0, 9.0, 0.0) : texelFetch(iChannel0, c, 0);
    float bass = floor(u_note2 + 0.5);
    bool third = u_level3 > 0.1 && u_level1 < 0.15;
    float sung = floor((third ? u_note3 : u_note1) + 0.5), sings = third ? u_level3 : u_level1;
    // between two notes the reading slides over the ones in the middle: those are not played
    vec4 slid = texelFetch(iChannel0, ivec2(2, 3), 0);
    float raw = third ? u_note3 : u_note1;
    bool still2 = start || abs(u_note2 - slid.x) < SLIDE * dt, still1 = start || abs(raw - slid.y) < SLIDE * dt;
    // seconds since the last strum; a new chord is one too
    float strum = start || u_strum_t < had.y - 1e-3 || abs(u_chord - was_.w) > 0.5 ? min(u_strum_t, dt) : had.z + dt;
    if (c.y == 3) {
        if (c.x == 0) fragColor = vec4(bar, bass, u_level2, u_chord);
        if (c.x == 1) fragColor = vec4(u_bass_t, u_strum_t, strum, 0.0);
        if (c.x == 2) fragColor = vec4(u_note2, raw, 0.0, 0.0);
        return;
    }
    if (c.y == 4) {
        float step_ = floor(fract(bar) * u_steps + 0.25), at = floor(bar + 0.25 / u_steps);
        if (step_ >= u_steps) step_ = 0.0;
        fragColor = s;
        if (float(c.x) == step_) {
            int bits = start || s.y != at ? 0 : int(s.x + 0.5);
            if (u_kick_t <= dt + 1e-4) bits |= 1;
            if (u_snare_t <= dt + 1e-4) bits |= 2;
            if (u_hat_t <= dt + 1e-4) bits |= 4;
            fragColor = vec4(float(bits), at, 0.0, 0.0);
        }
        return;
    }
    if (c.y > 2 || c.x >= STRINGS) return;
    float note = u_low + float(c.x), hz = 2.4 * exp2((note - 28.0) / 26.0);          // slowed down until the eye can follow it
    s.y = fract(s.y + dt * hz);
    s.z += dt;
    if (c.y == 0) {                                                                  // the bass: plucked, damped when it leaves the note
        bool on = note == bass && u_level2 > 0.12 && still2;
        bool struck = on && (start || s.x < 0.1 || was_.z <= 0.12 || u_bass_t < had.x - 1e-3 || u_level2 > s.x + 0.35);
        if (struck) { s.x = max(s.x, 0.55 * u_level2); s.y = 0.0; s.z = 0.0; }
        if (on) s.x = max(s.x * exp(-dt * 1.1), mix(s.x, u_level2, 1.0 - exp(-dt * 30.0)));
        else s.x *= exp(-dt * 4.5);
    } else if (c.y == 1) {                                                           // the voice: bowed, as long as it is sung
        bool on = note == sung && still1;
        if (on && sings > s.x) s.x = mix(s.x, sings, 1.0 - exp(-dt * 22.0));
        else s.x *= exp(-dt * (on ? 7.0 : 5.5));
        if (on && sings > 0.1) s.z = 0.0;
    } else {                                                                         // the chord: a strum, string after string
        float k = place(note, u_chord);
        float due = k * RAKE;
        if (k >= 0.0 && strum > due - 1e-5 && strum - dt <= due + 1e-5) { s.x = 0.30 + 0.70 * u_guitar; s.y = 0.0; s.z = 0.0; }
        s.x *= exp(-dt * (k >= 0.0 ? 1.5 + 1.5 * (1.0 - u_guitar) : 7.0));
    }
    if (s.x < 0.004) s.x = 0.0;
    fragColor = s;
}
