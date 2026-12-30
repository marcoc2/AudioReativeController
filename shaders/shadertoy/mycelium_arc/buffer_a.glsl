// title: Micélio bioluminescente (Physarum) — Buffer A
// url: (escrito para o ARC, não vem do Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_c
// iChannel1: buffer_d
// notes: subpasso 1 dos agentes de hifas (Reintegration Tracking + quimiotaxia de 3 sensores)

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    fragColor = agentStep(iChannel0, iChannel1, fragCoord, 0);
}
