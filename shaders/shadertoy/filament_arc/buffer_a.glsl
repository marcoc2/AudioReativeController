// title: Filaments: how each ribbon moves and shines
// iChannel0: buffer_a

const float SPEED = 2.4;                // how fast a strike runs from ribbon to ribbon, widths a second

const vec3 WARM = vec3(1.0, 0.30, 0.085), COOL = vec3(0.07, 0.30, 0.95), ROSE = vec3(0.66, 0.31, 0.33), LEAF = vec3(0.22, 0.86, 0.52);

/** How far round the circle of fifths the chord is from the key, -1..1. */
float away() {
    if (u_chord < 1.0) return 0.0;
    float n = mod(float(int(u_chord + 0.5) % 128) - u_key, 12.0), f = mod(n * 7.0, 12.0);
    return (f > 6.0 ? f - 12.0 : f) / 6.0;
}

void mainImage(out vec4 o, in vec2 at) {
    ivec2 c = ivec2(at);
    o = vec4(0.0);
    vec3 r = room();
    int count = int(r.z);
    if (c.x >= MOST || c.y > 5) return;
    float dt = clamp(iTimeDelta, 0.001, 0.1);
    vec4 was0 = texelFetch(iChannel0, ivec2(0, 2), 0), was1 = texelFetch(iChannel0, ivec2(1, 2), 0), was2 = texelFetch(iChannel0, ivec2(2, 2), 0);
    bool start = iFrame < 1 || abs(u_bar - was2.x) > 1.0;
    float since[7] = float[7](u_kick_t, u_bass_t, u_strum_t, 9.0, u_snare_t, u_hat_t, u_crash_t);
    float before[7] = float[7](was0.x, was0.y, was0.z, 9.0, was0.w, was1.x, was1.y);
    float heard = floor(u_note + 0.5), sung = was1.z;
    // a note has to hold for a moment before it is one: a slide goes over the ones between
    float held = abs(heard - was1.w) < 0.5 ? was2.y + dt : 0.0;
    bool note = held > 0.045 && abs(heard - sung) > 0.5 && u_level > 0.12;
    if (c.y == 2) {
        if (c.x == 0) o = vec4(u_kick_t, u_bass_t, u_strum_t, u_snare_t);
        if (c.x == 1) o = vec4(u_hat_t, u_crash_t, note ? heard : sung, heard);
        if (c.x == 2) o = vec4(u_bar, held, 0.0, 0.0);
        return;
    }
    if (c.y == 1) {                                                   // a strike: how long ago, where, how hard
        int part = c.x / KEPT, k = c.x % KEPT;
        if (part >= PARTS) return;
        bool fires = part == 3 ? note && !start : start ? since[part] < 0.5 : since[part] < before[part] - 1e-3;
        vec4 mine = start ? vec4(99.0, 0.0, 0.0, 0.0) : texelFetch(iChannel0, ivec2(c.x - (fires && k > 0 ? 1 : 0), 1), 0);
        mine.x += dt;
        if (fires && k == 0) {
            float when = floor((u_bar + 64.0) * 16.0 + 0.5), pick = floor(hash(when, float(part) + 20.0) * floor(r.z / 6.0));
            vec2 from = part == 6 ? vec2(0.0) : home(int(pick) * 6 + min(part, 5), r.y);
            if (part == 3) from.y = mix(-0.55, 0.55, clamp((u_note - 48.0) / 28.0, 0.0, 1.0));
            float hard[7] = float[7](2.3, 1.5, 1.35, 1.3, 2.1, 1.5, 2.6);
            mine = vec4(min(since[part], dt) * (part == 3 ? 0.0 : 1.0), from, hard[part]);
        }
        o = mine;
        return;
    }
    int i = c.x;
    if (i >= count) return;
    float f = float(i);
    vec2 at_ = home(i, r.y);
    vec4 s = start ? vec4(0.0, 0.0, 0.0, 0.5) : texelFetch(iChannel0, ivec2(i, 0), 0);     // how far it slid, how fast, its light, how cool
    if (c.y == 0) {
        float light = 0.0, reach[7] = float[7](0.30, 0.15, 0.20, 0.17, 0.27, 0.05, 9.0);
        for (int k = 0; k < PARTS * KEPT; k++) {
            vec4 hit = texelFetch(iChannel0, ivec2(k, 1), 0);
            float far = length((at_ + vec2(0.0, s.x) - hit.yz) * vec2(1.0, 0.6)), due = hit.x + dt - far / SPEED;
            if (hit.x > 50.0 || due < 0.0 || due >= dt) continue;     // the wave is here in this frame, or it is not
            int part = k / KEPT;
            light += hit.w * exp(-far * far / (reach[part] * reach[part])) * (part == i % 6 ? 1.0 : 0.72);
        }
        s.z = s.z * exp(-dt * (2.3 + 1.1 * s.z)) + light;
        s.y += u_slide * light * 0.50 * (s.x > -0.07 ? -1.0 : 1.0);
        s.y = clamp(s.y, -1.6, 1.6) * exp(-dt * 6.0) - 1.3 * s.x * dt;
        s.x += s.y * dt;
        float cool = smoothstep(-0.30, 0.30, at_.x * 0.9 * WIDE / r.y - at_.y * 0.34 + (hash(f, 5.0) - 0.5) * 0.80 + away() * 0.30);
        s.w += (cool - s.w) * (start ? 1.0 : 1.0 - exp(-dt * 5.0));
        o = s;
        return;
    }
    float sway = 0.016 * sin(6.2831853 * (u_bar / 4.0 + hash(f, 6.0))), part = float(i % 6);
    float own = part == 1.0 ? u_low : part == 2.0 ? u_play : part == 3.0 ? u_level : 0.0;
    vec2 place = at_ + vec2(0.0, s.x + sway);
    if (c.y == 3) o = vec4(place, hash(f, 7.0) < 0.2 ? 0.044 : 0.0545, 0.012 + 0.165 * pow(hash(f, 8.0), 1.25));
    if (c.y == 4) {
        vec3 tint = mix(WARM, COOL, s.w);
        tint = mix(tint, ROSE, (1.0 - abs(2.0 * s.w - 1.0)) * 0.7 + 0.55 * smoothstep(0.05, -0.5, at_.y) * (1.0 - s.w) * step(0.4, hash(f, 9.0)));
        if (part == 3.0) tint = mix(tint, LEAF, 0.62 * u_green * smoothstep(0.1, 0.6, u_level));
        float edge = exp(-pow(abs(place.x) / (r.y * 0.90), 3.0) - pow(abs(place.y) / (TALL * 0.90), 5.0));
        o = vec4(tint, (u_rest * (0.07 + 0.27 * pow(hash(f, 10.0), 2.0)) + 0.30 * own + s.z) * (0.06 + 0.94 * edge));
    }
    // which side the light comes from; how high up it is; the end that is lost in the dark (0: none); how much it hides
    if (c.y == 5) o = vec4(hash(f, 11.0) < 0.5 ? -1.0 : 1.0, (hash(f, 12.0) * 2.0 - 1.0) * 0.8,
                           hash(f, 13.0) < 0.62 ? (hash(f, 14.0) < 0.5 ? -1.0 : 1.0) : 0.0, 0.40 + 0.45 * hash(f, 15.0));
}
