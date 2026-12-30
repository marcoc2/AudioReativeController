// title: Micélio bioluminescente (Physarum) — Buffer B
// url: (escrito para o ARC, não vem do Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_a
// iChannel1: buffer_d
// notes: subpasso 1 do campo químico de feromônio, parede vascular e pulso bioluminescente

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    fragColor = trailStep(iChannel0, iChannel1, fragCoord, 0);
}
