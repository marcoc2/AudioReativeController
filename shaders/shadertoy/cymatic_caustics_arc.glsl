// title: Cáusticas cimáticas (piscina harmônica)
// url: (escrito para o ARC, não vem do Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: o fundo de uma piscina iluminada pelo sol, onde ondas estacionárias do acorde e
//        fontes pontuais das notas que soam interferem na superfície da água e projetam
//        redes nítidas de cáusticas luminosas com cúspides triplas e dispersão cromática
//        prismática nos acordes tensos:
//          u_root                   a tônica do acorde, 0..11: matiz da água e giro da grade cimática
//          u_third                  a terça do acorde, 0..11: cor secundária dos filamentos de luz
//          u_mode                   0 menor .. 1 maior: simetria da onda estacionária (4 eixos no menor, 6 no maior)
//          u_tension                0..1: dispersão cromática (abre franjas de arco-íris nas cáusticas nos acordes tensos)
//          u_kick                   pulso 1 -> 0: onda radial de choque do centro e foco das lentes
//          u_depth                  0.2..2.5: profundidade da piscina (escala e refração das cáusticas)
//          u_p0, u_p1, u_p2, u_p3   altura MIDI das 4 vozes (0..127: ângulo na roda das quintas e frequência da onda)
//          u_l0, u_l1, u_l2, u_l3   0..1: nível de cada voz (amplitude da fonte de onda daquela nota)
//          u_video                  0..1: com channel0: frame, refrata o clipe no fundo da piscina sob as cáusticas

uniform float u_root = 4.0;
uniform float u_third = 7.0;
uniform float u_mode = 0.0;
uniform float u_tension = 0.2;
uniform float u_kick = 0.0;
uniform float u_depth = 1.0;
uniform float u_p0 = 52.0, u_p1 = 55.0, u_p2 = 59.0, u_p3 = 62.0;
uniform float u_l0 = 0.0, u_l1 = 0.0, u_l2 = 0.0, u_l3 = 0.0;
uniform float u_video = 0.0;

const float TAU = 6.28318530718;

vec3 hsv(float h, float s, float v) {
    vec3 k = fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0;
    return v * mix(vec3(1.0), clamp(abs(k - 3.0) - 1.0, 0.0, 1.0), s);
}

// a note's colour on the circle of fifths
vec3 note(float pc) { return hsv(mod(pc * 7.0, 12.0) / 12.0, 0.82, 1.0); }

// position of a MIDI note emitter on the pool surface (angle by circle of fifths, radius by octave)
vec2 emitterPos(float midi) {
    float an = 1.5707963 - TAU * mod(midi * 7.0, 12.0) / 12.0;
    float r = 0.24 + 0.06 * clamp((midi - 48.0) / 24.0, -0.5, 1.5);
    return r * vec2(cos(an), sin(an));
}

// cymatic phase displacement from the 4 sounding voices and the central kick shockwave
vec2 musicalWave(vec2 uv, out vec2 refractOffset) {
    float t = iTime;
    vec2 disp = vec2(0.0);
    float mp[4] = float[4](u_p0, u_p1, u_p2, u_p3);
    float ml[4] = float[4](u_l0, u_l1, u_l2, u_l3);
    for (int j = 0; j < 4; j++) {
        float lv = clamp(ml[j], 0.0, 1.5);
        if (lv <= 1e-4) continue;
        vec2 d = uv - emitterPos(mp[j]);
        float r = length(d) + 1e-4;
        vec2 dir = d / r;
        // higher MIDI pitch -> tighter cymatic ripples
        float freq = 18.0 * exp2(clamp((mp[j] - 60.0) / 24.0, -0.8, 1.2));
        float wave = sin(freq * r - 3.6 * t + float(j) * 1.57) / (1.0 + 2.5 * r);
        disp += dir * (0.55 * lv * wave);
    }
    if (u_kick > 1e-4) {
        float r = length(uv) + 1e-4;
        float ring = (1.0 - u_kick) * 0.52;
        float env = exp(-18.0 * (r - ring) * (r - ring));
        float kw = sin(24.0 * r - 7.0 * (1.0 - u_kick)) * (0.45 + 0.55 * env) / (1.0 + 1.8 * r);
        disp += (uv / r) * (0.85 * u_kick * kw);
    }
    refractOffset = disp * 0.06;
    return disp;
}

// iterative catastrophe-folding caustic network:
// blends a 4-fold orthogonal cymatic lattice (minor, u_mode = 0) with a 6-fold hexagonal lattice (major, u_mode = 1)
float causticWeb(vec2 uv, vec2 waveDisp, float scale) {
    float rot = TAU * u_root / 12.0;
    float cr = cos(rot), sr = sin(rot);
    vec2 p = (mat2(cr, sr, -sr, cr) * uv) * (4.2 * scale) + waveDisp;
    vec2 i = p;
    float c = 0.0;
    float t = iTime * 0.55;
    float mode = clamp(u_mode, 0.0, 1.0);

    // 60-degree basis for hexagonal (major) standing waves
    const vec2 h1 = vec2(0.5, 0.8660254);
    const vec2 h2 = vec2(-0.5, 0.8660254);

    for (int n = 0; n < 5; n++) {
        float fn = float(n) + 1.0;
        float tn = t * (1.0 - 0.11 * fn) + fn * 1.17;

        // 4-fold orthogonal wave step (minor)
        vec2 step4 = vec2(
            cos(tn - i.x) + sin(tn + i.y),
            sin(tn - i.y) + cos(tn + i.x)
        );

        // 6-fold tri-axial wave step (major)
        float u1 = dot(i, h1), u2 = dot(i, h2);
        vec2 step6 = vec2(
            cos(tn - i.x) + 0.5 * cos(tn + u1) - 0.5 * cos(tn - u2),
            0.8660254 * (sin(tn + u1) + sin(tn - u2))
        ) * 1.08;

        i = p + mix(step4, step6, mode);

        // exact singularity-free harmonic distance to the folded caustic curves sin(A)=0 and cos(B)=0
        float sx = abs(sin(i.x + tn));
        float cy = abs(cos(i.y + tn));
        float cell = (sx * cy) / sqrt(sx * sx + cy * cy + 1e-4);
        c += exp(-7.2 * cell) + 0.35 * exp(-22.0 * cell);
    }
    c /= 5.0;
    return clamp(pow(c * 1.55, 2.2), 0.0, 3.5);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    float depth = clamp(u_depth, 0.2, 2.5) * (1.0 + 0.22 * u_kick);

    vec2 refractOff;
    vec2 waveDisp = musicalWave(uv, refractOff);

    // chromatic dispersion vector: separates R, G, B caustic filaments on tense chords (u_tension)
    float tens = clamp(u_tension, 0.0, 1.0);
    vec2 radial = normalize(uv + vec2(1e-4, -1e-4) + 0.35 * waveDisp);
    vec2 chroma = radial * (0.002 + 0.015 * tens) * depth;

    float cR = causticWeb(uv - chroma, waveDisp * 0.95, depth * (1.0 - 0.035 * tens));
    float cG = causticWeb(uv,          waveDisp,        depth);
    float cB = causticWeb(uv + chroma, waveDisp * 1.05, depth * (1.0 + 0.035 * tens));
    vec3 caustics = vec3(cR, cG, cB);

    // harmonic water palette from the chord's root and third
    vec3 cRoot = note(u_root);
    vec3 cThird = note(u_third);
    vec3 waterDeep = mix(cRoot * 0.14 + vec3(0.01, 0.05, 0.11), cThird * 0.15, 0.38);
    vec3 causticTint = mix(mix(cRoot, cThird, 0.45), vec3(0.92, 0.98, 1.0), 0.62);

    // refracted pool floor coordinates (bent by the notes' waves and caustic gradient)
    vec2 qFloor = uv + refractOff * depth + 0.012 * vec2(cR - cB, cG - 0.5 * (cR + cB));
    vec2 tileUV = qFloor * 10.0;
    vec2 gridLine = smoothstep(0.45, 0.495, abs(fract(tileUV) - 0.5));
    float tile = 1.0 - 0.22 * max(gridLine.x, gridLine.y);
    vec3 floorCol = waterDeep * tile * (1.05 - 0.45 * dot(uv, uv));

    if (u_video > 0.0) {
        vec2 aspect = vec2(iResolution.y / iResolution.x, 1.0);
        vec3 vid = vec3(
            texture(iChannel0, fract((qFloor - chroma) * aspect + 0.5)).r,
            texture(iChannel0, fract( qFloor           * aspect + 0.5)).g,
            texture(iChannel0, fract((qFloor + chroma) * aspect + 0.5)).b
        );
        floorCol = mix(floorCol, vid * (0.55 + 0.45 * mix(vec3(1.0), cRoot * 1.2, 0.25)), clamp(u_video, 0.0, 1.0));
    }

    // glowing underwater light pools & concentric wave crests around each active note emitter
    float mp[4] = float[4](u_p0, u_p1, u_p2, u_p3);
    float ml[4] = float[4](u_l0, u_l1, u_l2, u_l3);
    vec3 noteGlow = vec3(0.0);
    for (int j = 0; j < 4; j++) {
        float lv = clamp(ml[j], 0.0, 1.5);
        if (lv <= 1e-4) continue;
        vec2 d = uv - emitterPos(mp[j]);
        float r = length(d);
        float freq = 18.0 * exp2(clamp((mp[j] - 60.0) / 24.0, -0.8, 1.2));
        float crest = 0.5 + 0.5 * cos(freq * r - 3.6 * iTime + float(j) * 1.57);
        float fall = lv / (1.0 + 18.0 * r * r);
        noteGlow += note(mp[j]) * fall * (0.20 + 0.25 * crest + 0.55 * caustics);
    }

    // combine pool floor, razor-sharp caustic web, and note emitter light pools
    vec3 filament = mix(vec3(cG) * causticTint, caustics * mix(causticTint, vec3(1.0), 0.78), 0.30 + 0.70 * tens);
    vec3 col = floorCol * (0.65 + 0.85 * cG) + 0.75 * filament + 0.25 * filament * filament + noteGlow;
    col += 0.22 * u_kick * cThird * (0.3 + caustics);

    // tone mapping & gamma
    col = col / (1.0 + 0.30 * col);
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(0.88)), 1.0);
}
