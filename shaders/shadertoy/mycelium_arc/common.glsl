// Shared Physarum polycephalum / bioluminescent fungal mycelium simulation (2 substeps/frame).
// Agent buffers (A, C) store: xy = subpixel centroid offset (-0.5..0.5), z = heading angle, w = hyphal biomass.
// Trail buffers (B, D) store: r = chemoattractant slime, g = mature vessel wall, b = conducted kick pulse, a = harmonic dye.

uniform float u_kick = 0.0;
uniform float u_snare = 0.0;
uniform float u_t0 = 0.0, u_t1 = 4.0, u_t2 = 7.0, u_t3 = 11.0;
uniform float u_size = 3.0;
uniform float u_mode = 1.0;
uniform float u_voice = 60.0;
uniform float u_vlevel = 0.0;
uniform float u_flow = 0.55;

const float PI  = 3.14159265359;
const float TAU = 6.28318530718;

vec3 hash33(uvec3 x) {
    x = ((x >> 8u) ^ x.yzx) * 1103515245u;
    x = ((x >> 8u) ^ x.yzx) * 1103515245u;
    x = ((x >> 8u) ^ x.yzx) * 1103515245u;
    return vec3(x) * (1.0 / float(0xffffffffu));
}

vec2 toWorld(vec2 fragCoord, vec2 res) {
    return (fragCoord - 0.5 * res) / min(res.x, res.y);
}

// Circle of Fifths angle (C at 12 o'clock, G at 1, D at 2, A at 3, E at 4, B at 5, F# at 6...)
float fifthAngle(float pc) {
    float t = mod(pc, 12.0);
    float i0 = floor(t);
    float f = t - i0;
    float a0 = mod(i0 * 7.0, 12.0) * (TAU / 12.0);
    float a1 = mod(mod(i0 + 1.0, 12.0) * 7.0, 12.0) * (TAU / 12.0);
    float da = mod(a1 - a0 + PI, TAU) - PI;
    return a0 + da * smoothstep(0.0, 1.0, f);
}

float chordNodeTone(int idx) {
    return (idx == 0) ? u_t0 : (idx == 1) ? u_t1 : (idx == 2) ? u_t2 : u_t3;
}

vec2 chordNodePos(int idx) {
    float a = fifthAngle(chordNodeTone(idx));
    float rad = 0.345 + 0.010 * sin(3.0 * a + 0.5 * iTime);
    return rad * vec2(sin(a), cos(a));
}

vec2 voiceNodePos() {
    float a = fifthAngle(u_voice);
    float reg = clamp((u_voice - 48.0) / 30.0, 0.0, 1.0);
    float rad = 0.165 + 0.095 * reg;
    return rad * vec2(sin(a), cos(a));
}

float sdSeg(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

// Organic elliptical dish metric: 0 at center, 1 near frame borders
float dishRadius(vec2 uv) {
    vec2 s = uv * 2.0 - 1.0;
    // Soft rounded-superellipse + subtle organic waviness so the colony fills the frame naturally
    float ang = atan(s.y, s.x);
    float wave = 1.0 + 0.03 * sin(5.0 * ang + 0.2 * iTime) + 0.02 * cos(8.0 * ang);
    return length(s) * wave;
}

// Analytic chemoattractant scent emitted by active chord tones, melodic voice, and mother hub.
// Returns vec3(longRangeScent, localFoodDeposit, harmonicTint).
vec3 nutrientField(vec2 w, vec2 uv) {
    int nChord = clamp(int(floor(u_size + 0.5)), 1, 4);
    float scent = 0.0;
    float food  = 0.0;
    float tintSum = 0.0;
    float wSum = 1e-4;

    // Central mother sporangium
    float dHub = length(w);
    scent += 0.14 * exp(-dHub * 4.5);
    food  += 0.45 * exp(-dHub * dHub / 0.00075);
    tintSum += 0.5 * 0.20;
    wSum += 0.20;

    for (int i = 0; i < 4; i++) {
        if (i >= nChord) break;
        vec2 np = chordNodePos(i);
        float d = length(w - np);
        float a = fifthAngle(chordNodeTone(i));
        float nodeTint = 0.5 + 0.5 * sin(a - 0.5);

        float plume = exp(-d * 4.5) + 0.50 * exp(-d * 18.0);
        scent += 0.28 * plume;
        food  += 0.95 * exp(-d * d / 0.00070);
        tintSum += nodeTint * (plume + 0.12);
        wSum += plume + 0.12;

        // Steiner corridors between ALL pairs of active chord nodes + central hub
        float dHubSeg = sdSeg(w, vec2(0.0), np);
        scent += 0.095 * exp(-dHubSeg * 18.0);
        for (int j = i + 1; j < 4; j++) {
            if (j >= nChord) break;
            float dPair = sdSeg(w, np, chordNodePos(j));
            scent += 0.115 * exp(-dPair * 16.0);
        }
    }

    // Melodic voice mobile attractor on inner ring
    float vLev = clamp(u_vlevel, 0.0, 1.0);
    if (vLev > 0.01) {
        vec2 vp = voiceNodePos();
        float dv = length(w - vp);
        float va = fifthAngle(u_voice);
        float vPlume = exp(-dv * 6.0) + 0.65 * exp(-dv * 22.0);
        scent += 0.36 * vLev * vPlume;
        food  += 1.05 * vLev * exp(-dv * dv / 0.00060);
        for (int i = 0; i < 4; i++) {
            if (i >= nChord) break;
            scent += 0.08 * vLev * exp(-sdSeg(w, vp, chordNodePos(i)) * 18.0);
        }
        tintSum += (0.5 + 0.5 * cos(va)) * vLev * vPlume;
        wSum += vLev * vPlume;
    }

    // Gentle organic agar drop-off near outer rim so hyphae curve back inward naturally
    float dr = dishRadius(uv);
    scent -= 0.55 * smoothstep(0.78, 1.02, dr);

    return vec3(scent, food, tintSum / wSum);
}

float senseChemo(sampler2D prevTrail, vec2 samplePos, vec2 res) {
    if (samplePos.x < 2.0 || samplePos.y < 2.0 || samplePos.x > res.x - 2.0 || samplePos.y > res.y - 2.0) {
        return -1.5;
    }
    vec2 uv = samplePos / res;
    float slime = texture(prevTrail, uv).r;
    vec2 w = toWorld(samplePos, res);
    float scent = nutrientField(w, uv).x;
    return slime + scent;
}

vec4 agentStep(sampler2D prevAgents, sampler2D prevTrail, vec2 fragCoord, int subStep) {
    vec2 res = iResolution.xy;
    ivec2 resI = ivec2(res);
    ivec2 pI = ivec2(fragCoord);
    vec2 uv = fragCoord / res;
    vec2 w = toWorld(fragCoord, res);
    vec3 rnd = hash33(uvec3(uint(pI.x), uint(pI.y), uint(iFrame * 2 + subStep + 17)));

    int nChord = clamp(int(floor(u_size + 0.5)), 1, 4);
    float dr = dishRadius(uv);
    float inside = smoothstep(0.98, 0.76, dr);

    // Initial isotropic colonization across the whole agar dish on very first substep
    if (iFrame == 0 && subStep == 0) {
        vec3 nf = nutrientField(w, uv);
        float seedProb = inside * (0.22 + 0.60 * clamp(nf.y, 0.0, 1.0));
        if (rnd.x < seedProb) {
            // Isotropic headings biased slightly toward chord centers so an interconnected web forms immediately
            float dirAng = rnd.y * TAU;
            if (nf.y > 0.15 && nChord > 1) {
                int targetIdx = int(floor(rnd.z * float(nChord))) % nChord;
                vec2 toOther = chordNodePos(targetIdx) - w;
                if (dot(toOther, toOther) > 0.002) {
                    dirAng = atan(toOther.y, toOther.x) + (rnd.y - 0.5) * 1.3;
                }
            }
            vec2 off = (rnd.yz - 0.5) * 0.5;
            float m0 = 0.42 + 0.55 * clamp(nf.y, 0.0, 1.0);
            return vec4(off, dirAng, m0);
        }
        return vec4(0.0, 0.0, rnd.y * TAU, 0.0);
    }

    float flow = clamp(u_flow, 0.0, 1.0);
    float kick = clamp(u_kick, 0.0, 1.0);
    float speed = 1.12 + 0.24 * flow + 0.12 * kick;

    float M = 0.0;
    vec2 posSum = vec2(0.0);
    vec2 dirSum = vec2(0.0);
    float bestDm = -1.0;
    vec2 bestDir = vec2(1.0, 0.0);

    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            ivec2 qI = pI + ivec2(dx, dy);
            if (qI.x < 1 || qI.y < 1 || qI.x >= resI.x - 1 || qI.y >= resI.y - 1) continue;
            vec4 ag = texelFetch(prevAgents, qI, 0);
            if (ag.w <= 1e-4) continue;

            vec2 q = vec2(qI) + 0.5;
            vec2 dir = vec2(cos(ag.z), sin(ag.z));
            vec2 moved = q + ag.xy + speed * dir;
            float rad = clamp(0.07 + 0.10 * ag.w, 0.07, 0.28);

            vec2 lo = max(fragCoord - 0.5, moved - rad);
            vec2 hi = min(fragCoord + 0.5, moved + rad);
            vec2 sz = max(hi - lo, 0.0);
            float area = (sz.x * sz.y) / (4.0 * rad * rad);
            if (area > 0.0) {
                float dm = ag.w * area;
                M += dm;
                posSum += dm * (0.5 * (lo + hi));
                dirSum += dm * dir;
                if (dm > bestDm) {
                    bestDm = dm;
                    bestDir = dir;
                }
            }
        }
    }

    vec3 nf = nutrientField(w, uv);
    float lace = clamp(u_snare, 0.0, 1.0);

    // Homeostasis: preserve living exploratory web across the dish while fading outside the rim
    M *= (0.9965 + 0.0030 * clamp(nf.x, 0.0, 1.0)) * (0.90 + 0.10 * inside);

    // Colony inoculation aimed toward sibling chord nodes (builds bidirectional Steiner highways!)
    float colony = clamp(nf.y, 0.0, 1.2);
    if (colony > 0.10 && M < 0.65 && rnd.x < 0.30 * colony) {
        float bud = 0.34 * colony;
        int targetIdx = int(floor(rnd.z * float(nChord))) % max(nChord, 1);
        vec2 targetPos = (rnd.y < 0.22) ? vec2(0.0) : chordNodePos(targetIdx);
        vec2 diff = targetPos - w;
        float budAng = (dot(diff, diff) > 0.002)
            ? (atan(diff.y, diff.x) + (rnd.y - 0.5) * 1.35)
            : (rnd.y * TAU);
        posSum += bud * fragCoord;
        dirSum += bud * vec2(cos(budAng), sin(budAng));
        M += bud;
    } else if (inside > 0.25 && M < 0.04 && rnd.x < (0.0045 + 0.0080 * lace)) {
        // Gentle background spore germination keeps delicate capillaries alive across the whole dish
        float bud = 0.24;
        float budAng = rnd.y * TAU;
        posSum += bud * fragCoord;
        dirSum += bud * vec2(cos(budAng), sin(budAng));
        M += bud;
    }

    if (M <= 1e-4) {
        return vec4(0.0, 0.0, 0.0, 0.0);
    }

    vec2 pos = posSum / M;
    vec2 off = clamp(pos - fragCoord, vec2(-0.495), vec2(0.495));

    // Counter-streaming shuttle flow: when two opposing veins anastomose head-on,
    // follow the dominant incoming stream rather than cancelling to zero!
    vec2 meanDir = dirSum / M;
    if (dot(meanDir, meanDir) < 0.20 && bestDm > 0.0) {
        meanDir = bestDir * ((rnd.z < 0.5) ? 1.0 : -1.0);
    }
    float theta = (dot(meanDir, meanDir) > 1e-8) ? atan(meanDir.y, meanDir.x) : (rnd.y * TAU);

    M = min(M, 1.50);

    // Jones (2010) Physarum morphology regimes:
    // lace = 0 -> arterial Steiner highways (narrow SA 21 deg < RA 32 deg, long SO 14 px)
    // lace = 1 -> reticulated fungal lacework (wide SA 72 deg > RA 26 deg, short SO 4.8 px)
    float scalePx = clamp(min(res.x, res.y) / 512.0, 0.15, 2.2);
    float sensorAngle = mix(0.36, 1.25, lace);
    float turnAngle   = mix(0.55, 0.45, lace);
    float sensorDist  = mix(14.0, 4.8, lace) * scalePx;

    float fC = senseChemo(prevTrail, pos + sensorDist * vec2(cos(theta), sin(theta)), res);
    float fL = senseChemo(prevTrail, pos + sensorDist * vec2(cos(theta + sensorAngle), sin(theta + sensorAngle)), res);
    float fR = senseChemo(prevTrail, pos + sensorDist * vec2(cos(theta - sensorAngle), sin(theta - sensorAngle)), res);

    float jitter = (rnd.z - 0.5) * (0.12 + 0.14 * lace);
    if (fC > fL && fC > fR) {
        theta += jitter * 0.25;
    } else if (fC < fL && fC < fR) {
        theta += ((rnd.x < 0.5) ? 1.0 : -1.0) * turnAngle + jitter;
    } else if (fL > fR) {
        theta += turnAngle + jitter * 0.4;
    } else if (fR > fL) {
        theta -= turnAngle + jitter * 0.4;
    }

    // Gentle organic inward curl near outer margin
    if (inside < 0.65) {
        vec2 toCenter = normalize(-w + vec2(1e-5));
        vec2 arcIn = normalize(toCenter + 0.30 * vec2(-toCenter.y, toCenter.x));
        vec2 curDir = vec2(cos(theta), sin(theta));
        vec2 steered = normalize(mix(curDir, arcIn, (1.0 - inside) * 0.34));
        theta = atan(steered.y, steered.x);
    }

    return vec4(off, theta, M);
}

vec4 trailStep(sampler2D currAgents, sampler2D prevTrail, vec2 fragCoord, int subStep) {
    vec2 res = iResolution.xy;
    ivec2 resI = ivec2(res);
    ivec2 pI = ivec2(fragCoord);
    vec2 uv = fragCoord / res;
    vec2 px = 1.0 / res;
    vec2 w = toWorld(fragCoord, res);
    vec3 nf = nutrientField(w, uv);

    // Gather crisp subpixel hyphal deposits from 3x3 agent neighborhood
    float deposit = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            ivec2 qI = pI + ivec2(dx, dy);
            if (qI.x < 0 || qI.y < 0 || qI.x >= resI.x || qI.y >= resI.y) continue;
            vec4 ag = texelFetch(currAgents, qI, 0);
            if (ag.w <= 1e-4) continue;
            vec2 agPos = vec2(qI) + 0.5 + ag.xy;
            vec2 d = fragCoord - agPos;
            deposit += ag.w * exp(-3.6 * dot(d, d));
        }
    }

    if (iFrame == 0 && subStep == 0) {
        float initTrail = clamp(0.45 * deposit + 0.40 * nf.y, 0.0, 1.8);
        return vec4(initTrail, 0.28 * initTrail, clamp(u_kick, 0.0, 1.0) * nf.y, nf.z);
    }

    vec4 prev = texture(prevTrail, uv);

    // 9-point isotropic Gaussian blur
    vec4 blur = 0.20 * prev
        + 0.12 * (texture(prevTrail, uv + vec2(px.x, 0.0))
                + texture(prevTrail, uv - vec2(px.x, 0.0))
                + texture(prevTrail, uv + vec2(0.0, px.y))
                + texture(prevTrail, uv - vec2(0.0, px.y)))
        + 0.08 * (texture(prevTrail, uv + px)
                + texture(prevTrail, uv - px)
                + texture(prevTrail, uv + vec2(px.x, -px.y))
                + texture(prevTrail, uv + vec2(-px.x, px.y)));

    float lace = clamp(u_snare, 0.0, 1.0);
    float diffRate = mix(0.46, 0.26, lace);
    float decay    = mix(0.922, 0.902, lace);
    float rTrail = mix(prev.r, blur.r, diffRate) * decay + 0.34 * deposit + 0.07 * nf.y;
    rTrail = clamp(rTrail, 0.0, 2.2);

    // Mature chitinous vessel wall (.g)
    float targetVessel = smoothstep(0.24, 1.30, rTrail);
    float gVessel = mix(prev.g * 0.982, targetVessel, 0.075);

    // Bioluminescent action potential (.b): launched at central heart on kick,
    // conducted outward along radial & curving veins via a causal 3-ray upstream fan!
    float scalePx = clamp(min(res.x, res.y) / 512.0, 0.15, 2.2);
    float rDist = length(w);
    vec2 inDir = (rDist > 1e-4) ? (-w / rDist) : vec2(0.0);
    vec2 inPerp = vec2(-inDir.y, inDir.x);
    vec2 uv0 = clamp((fragCoord + inDir * 4.0 * scalePx) / res, px, 1.0 - px);
    vec2 uv1 = clamp((fragCoord + normalize(inDir + 0.90 * inPerp + vec2(1e-5)) * 3.8 * scalePx) / res, px, 1.0 - px);
    vec2 uv2 = clamp((fragCoord + normalize(inDir - 0.90 * inPerp + vec2(1e-5)) * 3.8 * scalePx) / res, px, 1.0 - px);
    float upPulse = max(texture(prevTrail, uv0).b, max(texture(prevTrail, uv1).b, texture(prevTrail, uv2).b));
    float conductivity = smoothstep(0.04, 0.28, rTrail + 1.5 * gVessel);
    float conducted = upPulse * (0.20 + 0.792 * conductivity);
    float hubSource = exp(-rDist * rDist / 0.0032);
    float bPulse = clamp(max(prev.b * 0.78, max(conducted, clamp(u_kick, 0.0, 1.0) * hubSource * 1.35)), 0.0, 1.45);

    // Harmonic dye (.a)
    float aDye = mix(blur.a, nf.z, clamp(0.03 + 0.28 * nf.y, 0.0, 0.45));

    return vec4(rTrail, gVessel, bPulse, aDye);
}
