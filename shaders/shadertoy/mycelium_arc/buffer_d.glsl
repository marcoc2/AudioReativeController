// title: Micélio bioluminescente (Physarum) — Buffer D
// url: (escrito para o ARC, não vem do Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_c
// iChannel1: buffer_b
// notes: subpasso 2 do campo químico de feromônio, parede vascular e pulso bioluminescente

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    fragColor = trailStep(iChannel0, iChannel1, fragCoord, 1);
}
