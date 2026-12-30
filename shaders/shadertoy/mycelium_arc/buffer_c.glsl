// title: Micélio bioluminescente (Physarum) — Buffer C
// url: (escrito para o ARC, não vem do Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_a
// iChannel1: buffer_b
// notes: subpasso 2 dos agentes de hifas

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    fragColor = agentStep(iChannel0, iChannel1, fragCoord, 1);
}
