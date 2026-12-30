// title: Micélio bioluminescente (Physarum)
// url: (escrito para o ARC, não vem do Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_d
// iChannel1: buffer_c
// iChannel2: none
// notes: rede viva de Physarum polycephalum / hifas fúngicas bioluminescentes por Reintegration
//        Tracking (2 subpassos por quadro). As notas do acorde depositam nutrientes nos pontos da
//        roda das quintas e a voz melódica move um atrator no anel interno, fazendo o micélio
//        reorganizar estradas pulsantes entre as notas que soam:
//          u_kick                   pulso 1 -> 0 (hits:): dispara onda bioluminescente conduzida do centro pelas veias
//          u_snare                  0..1 (hits: ou lfo:): abre o sensor_angle, de artérias grossas (0) a malha rendada fina (1)
//          u_t0, u_t1, u_t2, u_t3   as notas do acorde (0..11, chord: part: tone) na roda das quintas
//          u_size                   quantas notas do acorde alimentam colônias (1..4, chord: part: size)
//          u_mode                   0 menor .. 1 maior: bioluminescência ciano/violeta abissal no menor, âmbar/esmeralda no maior
//          u_voice                  altura MIDI da melodia (voice: part: pitch), atrator móvel no anel interno
//          u_vlevel                 0..1 (voice: part: level): força do atrator melódico
//          u_flow                   0..1: vigor metabólico e velocidade das hifas
//          u_video                  0..1: com channel2: frame, refrata e ilumina o clipe sob as veias úmidas

uniform float u_video = 0.0;

vec3 acesTone(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 res = iResolution.xy;
    vec2 uv = fragCoord / res;
    vec2 px = 1.0 / res;
    vec2 w = toWorld(fragCoord, res);

    vec4 tr = texture(iChannel0, uv);
    vec4 ag = texture(iChannel1, uv);

    float slime  = tr.r;
    float vessel = tr.g;
    float pulse  = tr.b;
    float dye    = tr.a;
    float tips   = ag.w;

    // 3D wet-relief normal from combined slime + chitinous vessel heightfield
    float hC = slime * 0.65 + vessel * 1.35;
    float hR = dot(texture(iChannel0, uv + vec2(px.x, 0.0)).rg, vec2(0.65, 1.35));
    float hL = dot(texture(iChannel0, uv - vec2(px.x, 0.0)).rg, vec2(0.65, 1.35));
    float hU = dot(texture(iChannel0, uv + vec2(0.0, px.y)).rg, vec2(0.65, 1.35));
    float hD = dot(texture(iChannel0, uv - vec2(0.0, px.y)).rg, vec2(0.65, 1.35));
    vec3 normal = normalize(vec3((hL - hR) * 4.2, (hD - hU) * 4.2, 1.0));

    // Dark obsidian agar substrate with subtle organic petri vignette
    float rDist = length(w);
    float grain = sin(w.x * 95.0 + sin(w.y * 80.0)) * sin(w.y * 90.0 - sin(w.x * 75.0));
    vec3 bgMinor = vec3(0.003, 0.007, 0.016);
    vec3 bgMajor = vec3(0.010, 0.006, 0.003);
    float mode = clamp(u_mode, 0.0, 1.0);
    vec3 col = mix(bgMinor, bgMajor, mode) * (1.0 + 0.08 * grain) * clamp(1.15 - 0.85 * rDist * rDist, 0.25, 1.15);

    // Optional video clip refracted through the wet mycelial heightfield
    float vidMix = clamp(u_video, 0.0, 1.0);
    if (vidMix > 0.001) {
        vec2 refractUV = clamp(uv + normal.xy * 0.024, vec2(0.001), vec2(0.999));
        vec3 clip = pow(texture(iChannel2, refractUV).rgb, vec3(2.2));
        float veinReveal = 0.18 + 0.82 * smoothstep(0.03, 0.65, slime + vessel);
        col = mix(col, clip * veinReveal, vidMix);
    }

    // Deeply saturated linear-space bioluminescent palettes (kept < 1.0 before highlights so hues stay rich!):
    // Minor = Mycena cyan-teal + abyssal royal indigo + bioluminescent coral-magenta kick pulse
    // Major = Physarum golden-amber + forest luciferin emerald + electric cyan-lime kick pulse
    vec3 veinMinorA = vec3(0.02, 0.52, 0.48);
    vec3 veinMinorB = vec3(0.14, 0.09, 0.68);
    vec3 tipMinor   = vec3(0.16, 0.92, 0.78);
    vec3 pulseMinor = vec3(0.95, 0.14, 0.58);

    vec3 veinMajorA = vec3(0.76, 0.34, 0.02);
    vec3 veinMajorB = vec3(0.08, 0.56, 0.18);
    vec3 tipMajor   = vec3(1.00, 0.78, 0.22);
    vec3 pulseMajor = vec3(0.15, 0.95, 0.62);

    vec3 cVeinA = mix(veinMinorA, veinMajorA, mode);
    vec3 cVeinB = mix(veinMinorB, veinMajorB, mode);
    vec3 cTip   = mix(tipMinor,   tipMajor,   mode);
    vec3 cPulse = mix(pulseMinor, pulseMajor, mode);

    vec3 baseVeinCol = mix(cVeinA, cVeinB, smoothstep(0.18, 0.82, dye));

    // Subsurface scattering + wet cylindrical rim & specular lighting on vessels
    vec3 lightDir1 = normalize(vec3(-0.45, 0.60, 0.66));
    vec3 lightDir2 = normalize(vec3( 0.55, -0.35, 0.75));
    vec3 viewDir   = vec3(0.0, 0.0, 1.0);
    float diff1 = max(dot(normal, lightDir1), 0.0);
    float diff2 = max(dot(normal, lightDir2), 0.0);
    float spec1 = pow(max(dot(normal, normalize(lightDir1 + viewDir)), 0.0), 42.0);
    float spec2 = pow(max(dot(normal, normalize(lightDir2 + viewDir)), 0.0), 24.0);
    float fresnel = pow(1.0 - max(dot(normal, viewDir), 0.0), 2.2);

    // Hierarchical venation: soft subsurface glow + rich arterial walls + crisp lacy capillaries
    float haloBody = smoothstep(0.02, 0.45, slime);
    float coreVein = smoothstep(0.10, 0.90, vessel + 0.35 * slime);
    float fineLace = smoothstep(0.04, 0.42, slime) * (1.0 - 0.60 * vessel);

    vec3 hypha = baseVeinCol * (0.20 * haloBody + 0.85 * coreVein * (0.38 + 0.78 * diff1 + 0.28 * diff2));
    hypha += mix(baseVeinCol, cTip, 0.55) * fineLace * 0.58;
    hypha += cTip * fresnel * coreVein * 0.48;

    // Active apical Spitzenkorper tips: crisp glowing streaming particles at the growing fronts
    float apical = smoothstep(0.18, 1.25, tips) * (0.40 + 0.60 * (1.0 - vessel));
    hypha += cTip * apical * 0.52;

    // Travelling bioluminescent action-potential wave along veins (triggered by u_kick)
    float veinMask = smoothstep(0.04, 0.32, slime + 1.4 * vessel);
    hypha += (cPulse * 1.15 + 0.22 * cTip) * pulse * (0.12 + 1.45 * veinMask);

    // Wet mucus specular glints on swollen veins
    float wetness = smoothstep(0.12, 0.75, slime + 1.2 * vessel);
    hypha += vec3(0.85, 0.94, 1.0) * (0.42 * spec1 + 0.18 * spec2) * wetness;

    col += hypha;

    // Translucent Circle-of-Fifths sporangia / fruiting rings at active chord nodes
    int nChord = clamp(int(floor(u_size + 0.5)), 1, 4);
    for (int i = 0; i < 4; i++) {
        if (i >= nChord) break;
        vec2 np = chordNodePos(i);
        float d = length(w - np);
        float a = fifthAngle(chordNodeTone(i));
        vec3 nodeCol = mix(cVeinA, cVeinB, 0.5 + 0.5 * sin(a - 0.5));
        float ring = exp(-pow((d - 0.016) / 0.0036, 2.0));
        float core = exp(-d * d / 0.00010);
        float aura = exp(-d * d / 0.0014);
        col += nodeCol * (0.22 * aura + 0.50 * ring) + mix(cTip, vec3(1.0), 0.45) * 0.65 * core;
    }

    // Subtle reference spore-dots around the 12 stations of the Circle of Fifths
    for (int k = 0; k < 12; k++) {
        float ak = float(k) * (TAU / 12.0);
        vec2 pk = 0.345 * vec2(sin(ak), cos(ak));
        float dk = length(w - pk);
        col += mix(cVeinA, cVeinB, 0.5) * 0.09 * exp(-dk * dk / 0.000035);
    }

    // Melodic voice fruiting body on inner ring
    float vLev = clamp(u_vlevel, 0.0, 1.0);
    if (vLev > 0.01) {
        vec2 vp = voiceNodePos();
        float dv = length(w - vp);
        float vRing = exp(-pow((dv - 0.012) / 0.0030, 2.0));
        float vCore = exp(-dv * dv / 0.00009);
        col += cPulse * vLev * (0.32 * exp(-dv * dv / 0.0011) + 0.55 * vRing) + mix(cTip, vec3(1.0), 0.5) * 0.70 * vLev * vCore;
    }

    // Central mother sporangium pulse
    float dHub = length(w);
    float hubGlow = exp(-dHub * dHub / (0.00065 + 0.0012 * u_kick));
    col += mix(cTip, cPulse, clamp(u_kick, 0.0, 1.0)) * (0.24 + 0.65 * u_kick) * hubGlow;

    col = acesTone(col);
    col = pow(col, vec3(1.0 / 2.2));
    fragColor = vec4(col, 1.0);
}
