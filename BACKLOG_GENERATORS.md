# Backlog: Novos Generators (Instrumentos Visuais)

19 ideias inéditas de **Generators** (`frame_at` / shaders sem leitura obrigatória de `frame`), concebidas para expandir as 6 categorias de [`core/catalog.py`](core/catalog.py) sem sobrepor os itens já listados em [`docs/EFFECTS_BACKLOG.md`](docs/EFFECTS_BACKLOG.md).

A regra da coleção (ver [`docs/EFFECTS_GUIDELINES.md`](docs/EFFECTS_GUIDELINES.md)): **o gerador é regido pela partitura, não apenas pelo volume**. Cada item define como notas (`voice:`, `adsr:`), harmonia (`chord:`, `harmony:`), ritmo (`groove:`, `hits:`, `before:`), compasso (`grid`, `bar:`) e figuras (`mask`, `figure:`) esculpem a forma.

Status: `[ ]` a fazer · `[~]` em andamento · `[x]` feito

---

## Resumo e Encaixe no Catálogo (`core/catalog.py`)

| # | Status | Key no Catálogo | Categoria | Seam / Tecnologia | Knobs Principais |
|---|---|---|---|---|---|
| 1 | `[x]` | `shadertoy:cymatic_caustics_arc` | `Colour` | `.glsl` (`takes_input=True`) | `voice:`, `chord:`, `hits:` |
| 2 | `[x]` | `ossicone` | `Faces` | Layer GPU (`core/flesh.py` inc.) | `groove:`, `adsr:`, `before:` |
| 3 | `[x]` | `shadertoy:orrery_arc` | `Stage` | `.glsl` 2.5D SDF metálico (`takes_input=True`) | `grid`, `hits:`, `chord: tone` |
| 4 | `[x]` | `shadertoy:mycelium_arc` | `Organic & particles` | Multipass `.glsl` (Buffer A–D) | `chord:`, `voice:`, `hits:` |
| 5 | `[x]` | `shadertoy:lightning_cage_arc` | `Organic & particles` | `.glsl` SDF + `mask_distance` | `voice:`, `hits:`, `figure:` |
| 6 | `[x]` | `shadertoy:origami_arc` | `Patterns & tunnels` | `.glsl` (`takes_input=True`) | `bar:`, `chord: mode`, `hits:` |
| 7 | `[x]` | `shadertoy:stained_glass_arc` | `Colour` | `.glsl` (`takes_input=True`) | `chord:`, `voice:`, `hits:` |
| 8 | `[x]` | `shadertoy:harmonograph_arc` | `Fractals` | `.glsl` SDF 3D | `chord:`, `hits:`, `centroid` |
| 9 | `[x]` | `shadertoy:ising_domains_arc` | `Organic & particles` | Multipass `.glsl` (Buffer A) | `subbands.bass`, `flux`, `harmony:` |
| 10 | `[x]` | `shadertoy:vocal_cathedral_arc` | `Stage` | Layer GPU + `core/voice.py` | `voice` ($F_1/F_2$), `grid`, `chord:` |
| 11 | `[x]` | `shadertoy:marbles_arc` | `Organic & particles` | `.glsl` raytrace de esferas (`takes_input=True`) | `voice:`, `before:`, `hits:`, `chord:` |
| 12 | `[x]` | `shadertoy:squiggles_arc` | `Faces` | Layer GPU (splines + `sin()`) | `voice:`, `groove:`, `before:`, `mask` |
| 13 | `[x]` | `shadertoy:die_shot_arc` | `Stage` | `.glsl` camadas de trilhas | `groove:`, `bar:`, `voice:`, `chord:` |
| 14 | `[x]` | `kaleido_canon` | `Time & trails` (FX) | Post-op numpy + GPU, anel de quadros | `grid`, `bar:`, `chord: size`, `hits:` |
| 15 | `[x]` | `shadertoy:doyle_spiral_arc` | `Fractals` | `.glsl` empacotamento de círculos | `grid` (fórmula de compasso), `chord:` |
| 16 | `[x]` | `shadertoy:moire_led_arc` | `Patterns & tunnels` | `.glsl` duas grades de pontos | `voice:` (intervalo), `chord: tension` |
| 17 | `[x]` | `shadertoy:fractal_ribbons_arc` | `Fractals` | `.glsl` tubos em dobras KIFS | stems (loudness), `pitch:`, `bar:` |
| 18 | `[x]` | `shadertoy:sphere_stage_arc` | `Stage` | `.glsl` cúpula de LED (`takes_input=True`) | `bar:`, `hits:`, `chord:` |
| 19 | `[x]` | `shadertoy:metaballs_arc` | `Organic & particles` | `.glsl` raymarch de campo implícito (`takes_input=True`) | `adsr:` (por classe de nota), `chord:`, `before:`, `hits:` |

Os itens 11–18 vieram do perfil [@uon.visuals](https://www.instagram.com/uon.visuals/) (Mike V, arte matemática psicodélica em HDR), amostrado em 21/10/2026: o que se tirou de lá é o motivo visual; o que a música faz com ele é nosso.

---

## 1. [x] `cymatic_caustics_arc`: Cáusticas de Piscina & Refração Harmônica
→ [`shaders/shadertoy/cymatic_caustics_arc.glsl`](shaders/shadertoy/cymatic_caustics_arc.glsl), [`examples/me_diz_causticas.yaml`](examples/me_diz_causticas.yaml)

Simula o fundo de uma piscina iluminada pelo sol, onde ondas estacionárias do acorde e fontes pontuais das notas que soam interferem na superfície da água e projetam redes contínuas de cáusticas luminosas com cúspides triplas e dispersão espectral (arco-íris nas cúspides de foco). Com `u_video > 0` (`takes_input=True`), refrata o clipe de baixo no fundo da piscina.

| Papel musical | Gesto |
|---|---|
| `voice:` (`u_p0..u_p3`, `u_l0..u_l3`) | Cada nota soando é uma fonte pontual de onda na superfície (posição pela roda das quintas × oitava; frequência espacial pelo *pitch*). Acordes criam interferência construtiva/destrutiva real. |
| `chord:` (`u_root`, `u_third`, `u_mode`) | Define a cor da água e a simetria da onda estacionária de base (hexagonal em maior, ortogonal/octagonal em menor). |
| `chord: {part: tension}` (`u_tension`) | Dispersão cromática: separa a distância focal de R, G e B nas cúspides das cáusticas. |
| `hits: {track: kick}` (`u_kick`) | Dispara uma frente de onda radial do centro e aprofunda o foco das lentes. |

---

## 2. [x] `ossicone` (ou `spine`): Coluna Vertebral / Exoesqueleto Biomecânico
→ [`core/ossicone.py`](core/ossicone.py), [`OssiconeLayer`](core/video/layers.py), [`examples/me_diz_ossicone.yaml`](examples/me_diz_ossicone.yaml)
* **Categoria:** `Faces` (GPU Raymarching, reaproveitando SSS e iluminação de [`core/flesh.py`](core/flesh.py))
* **Conceito:** Uma estrutura óssea e cartilaginosa articulada (coluna vertebral infinita com costelas biomecânicas) que serpenteia pela tela, contraindo-se e abrindo as costelas como uma caixa torácica que respira.

| Papel musical | Gesto |
|---|---|
| `groove: {track: drums}` | Os 16 bits da levada definem a morfologia de cada vértebra do compasso (bumbo = vértebra larga com espinho dorsal; caixa = par de costelas abertas; chimbal = articulação fina). |
| `subbands.bass` / `adsr: {track: bass}` | Curvatura da espinha (ondulação) e abertura da caixa torácica. |
| `before: {track: snare}` | A coluna se arqueia acumulando tensão muscular antes do ataque da caixa e dá o bote no instante do *hit*. |
| `chord:` | Tom da medula bioluminescente entre os discos vertebrais. |

---

## 3. [x] `orrery_arc`: Planetário Mecânico de Engrenagens Harmônicas
→ [`shaders/shadertoy/orrery_arc.glsl`](shaders/shadertoy/orrery_arc.glsl), [`examples/me_diz_orrery.yaml`](examples/me_diz_orrery.yaml)
* **Categoria:** `Stage` (`.glsl` 2.5D SDF com sombreamento metálico de latão, cobre e vidro)
* **Conceito:** Evolução mecânica de `orbiters`: um mecanismo de relojoaria astronômica com engrenagens dentadas que se encaixam, escapamento de âncora e anéis armilares.

| Papel musical | Gesto |
|---|---|
| `grid` (métrica do compasso) | O número de dentes da engrenagem central reflete a fórmula de compasso (4/4, 5/4, 6/4). |
| `hits: {track: hihat}` | Destrava a âncora do escapamento: as engrenagens avançam em cliques secos (*tick-tack* quantizado). |
| `chord: {part: tone}` | Alinha os braços do astrolábio nos ângulos da roda de 12 semitons; quando o acorde muda, lentes nas pontas alinham feixes de luz. |
| `hits: {track: kick}` | Pulso na mola espiral central (*balance wheel*). |

---

## 4. [x] `mycelium_arc`: Rede de Micélio / Physarum Guiado por Acordes
→ [`shaders/shadertoy/mycelium_arc/`](shaders/shadertoy/mycelium_arc/image.glsl), [`examples/me_diz_mycelium.yaml`](examples/me_diz_mycelium.yaml)
* **Categoria:** `Organic & particles` (Multipass `.glsl` com `buffer_a`..`buffer_d` por *Reintegration Tracking*, `takes_input=True`)
* **Conceito:** Simulação de *Physarum polycephalum* (bolor limoso) ou hifas fúngicas bioluminescentes que crescem, ramificam e formam estradas pulsantes de nutrientes entre nós.

| Papel musical | Gesto |
|---|---|
| `chord:` / `voice:` | As notas ativas depositam atratores químicos em pontos da roda das quintas (ou sobre o contorno das figuras SAM2 via `channel: mask`). A rede se reorganiza para conectar os pontos do acorde. |
| `hits: {track: kick}` | Dispara um pulso bioluminescente que viaja pelas veias formadas do centro até as extremidades. |
| `hits: {track: snare}` | Modula o `sensor_angle` dos agentes, alternando a morfologia entre malha rendada fina e artérias grossas. |

---

## 5. [x] `lightning_cage_arc`: Bobina de Tesla & Gaiola de Faraday Musical
→ [`shaders/shadertoy/lightning_cage_arc.glsl`](shaders/shadertoy/lightning_cage_arc.glsl), [`examples/me_diz_lightning.yaml`](examples/me_diz_lightning.yaml)
* **Categoria:** `Organic & particles` (`.glsl` SDF + FBM vincado + gaiola 3D / `channel1: mask_distance`, `takes_input=True`)
* **Conceito:** Eletrodos metálicos nas bordas ou ao redor das figuras disparam arcos voltaicos de alta tensão que estalam, ramificam e ionizam o ar.

| Papel musical | Gesto |
|---|---|
| `voice:` / `adsr:` | A nota escolhe o eletrodo ativo; o `pitch` controla a frequência espacial e nervosismo do arco (agudos = filamentos finos; graves = arco grosso de plasma). |
| `hits: {track: snare}` / `flux` | Descarga disruptiva ramificada que cruza o quadro. |
| `channel: mask_distance` / `figure:` | Os raios usam o contorno das figuras SAM2 como condutor de uma gaiola de Faraday, contornando os personagens. |

---

## 6. [x] `origami_arc`: Dobradura Cinética (Tesselações Miura-ori / Ron Resch)
→ [`shaders/shadertoy/origami_arc.glsl`](shaders/shadertoy/origami_arc.glsl), [`examples/me_diz_origami.yaml`](examples/me_diz_origami.yaml)
* **Categoria:** `Patterns & tunnels` (`.glsl` 3D ray-slab com sombras rasantes e papel *washi*, `takes_input=True`)
* **Conceito:** Uma folha contínua de papel texturizado (ou o próprio clipe via `u_video`) vincada num padrão geométrico de origami que se dobra e desdobra em 3D sob iluminação rasante.

| Papel musical | Gesto |
|---|---|
| `bar:` / `lfo:` | A folha respira contraindo e expandindo o ângulo diedro das dobras ao longo do compasso. |
| `chord: {part: mode, size}` | Troca a família geométrica da tesselação (Miura-ori quadrilátera em maior, triangular/hexagonal em menor, assimétrica em acordes tensos). |
| `hits: {track: kick}` | Inversão bistável (*pop-through*) entre dobras montanha e vale, invertendo o relevo sob a luz rasante. |

---

## 7. [x] `stained_glass_arc`: Vitral Gótico de Chumbo e Luz Volumétrica
* **Feito:** [`shaders/shadertoy/stained_glass_arc.glsl`](shaders/shadertoy/stained_glass_arc.glsl), cena `examples/uni_stained_glass.yaml` (Uni). Cada pétala é uma nota fixa na roda das quintas, em vez de a rosácea inteira trocar de cor: dá para ver quais notas ficam e quais mudam entre dois acordes.
* **Categoria:** `Colour` (`.glsl` Voronoi simétrico + *God Rays*, `takes_input=True`)
* **Conceito:** Uma rosácea catedralícia com calhas de chumbo escuro separando cacos de vidro colorido translúcido (com bolhas e estrias internas), atravessados por feixes de luz volumétrica. Com `u_video > 0`, o clipe é visto através dos cacos de vidro.

| Papel musical | Gesto |
|---|---|
| `chord: {part: root, tone, mode}` | Cada anel/setor da rosácea recebe as cores das notas do acorde atual. |
| `voice:` / `adsr:` | Os cacos correspondentes às notas que estão soando projetam feixes de luz volumétrica (*crepuscular rays*) através da poeira. |
| `hits: {track: snare}` | Subdivide os cacos de Voronoi (aumenta a densidade de calhas de chumbo) até o fim do compasso. |

---

## 8. [x] `harmonograph_arc`: Harmonógrafo 3D / Fita de Osciloscópio Vetorial
* **Feito:** [`shaders/shadertoy/harmonograph_arc.glsl`](shaders/shadertoy/harmonograph_arc.glsl), cena `examples/uni_harmonograph.yaml` (Uni). As notas são lidas na ordem em que ficam acima da tônica, para dois acordes maiores não darem a mesma figura. A caixa, o chimbal e as paredes com os intervalos são acréscimos ao plano.
* **Categoria:** `Fractals` (`.glsl` SDF 3D de curva paramétrica com brilho de fósforo ou fita metálica)
* **Conceito:** Três pêndulos ortogonais amortecidos traçam nós e fitas de Lissajous tridimensionais no espaço: $x(t) = \sum A_i e^{-\lambda_i t} \sin(\omega_{x,i} t + \phi_{x,i})$.

| Papel musical | Gesto |
|---|---|
| `chord:` | As razões de frequência $(\omega_x : \omega_y : \omega_z)$ assumem as razões justas do acorde ($1 : 5/4 : 3/2$ no maior, $1 : 6/5 : 3/2$ no menor), travando a figura num nó harmônico estável em consonâncias e precessando em dissonâncias (`tension`). |
| `hits: {track: kick}` | Reimpulsiona a energia dos pêndulos contra o amortecimento. |
| `subbands.high` / `centroid` | Torção da fita e intensidade do *bloom* nas dobras de alta curvatura. |

---

## 9. [x] `ising_domains_arc`: Domínios Magnéticos de Ising & Birrefringência
* **Feito:** [`shaders/shadertoy/ising_domains_arc/`](shaders/shadertoy/ising_domains_arc/), cena `examples/uni_magnetic_domains.yaml` (Uni). A harmonia não gira só a cor: cada nota do acorde é um ímã que fecha as faixas em anéis.
* **Categoria:** `Organic & particles` (Multipass `.glsl` com `buffer_a`)
* **Conceito:** Filme magnético de granada sob luz polarizada (efeito Faraday) / cristal líquido nemático: faixas labirínticas que se repelem, nucleiam bolhas magnéticas e exibem cores de birrefringência iridescentes.

| Papel musical | Gesto |
|---|---|
| `subbands.bass` | Campo magnético externo $H_z$: em repouso, labirinto 50/50 de faixas; com grave forte, um domínio engole o outro até restarem ilhas cilíndricas ("bolhas magnéticas") pulsantes. |
| `flux` / `hits: {track: drums}` | Aquecimento local perto da temperatura crítica de Curie ($T_c$), gerando turbulência nas paredes de domínio. |
| `harmony:` | Gira o polarizador virtual, deslocando o espectro de birrefringência. |

---

## 10. [x] `vocal_cathedral_arc`: Arquitetura Acústica Esculpida pelos Formantes da Voz
* **Feito:** [`shaders/shadertoy/vocal_cathedral_arc/`](shaders/shadertoy/vocal_cathedral_arc/), cena `examples/uni_vocal_cathedral.yaml` (Uni). É shader, não camada nativa: os formantes chegam por um sinal novo, `mouth:`, que serve a qualquer efeito. A nave se afasta da câmera em vez de a câmera entrar nela, para a boca de agora estar sempre na frente.
* **Categoria:** `Stage` (Camada nativa GPU em `core/` usando [`core/voice.py`](core/voice.py))
* **Conceito:** Transforma o trato vocal numa galeria arquitetônica 3D por onde a câmera viaja: uma nave de arcos, abóbadas e colunas cuja seção transversal em cada profundidade $Z$ é a função de área do trato vocal ($F_1, F_2$) naquele instante da música.

| Papel musical | Gesto |
|---|---|
| Formantes $F_1, F_2$ (`core/voice.py`) | Vogais abertas ("a") erguem salões amplos com cúpulas altas; vogais fechadas ("i", "u") estreitam o corredor em colunatas góticas; silêncio vocal cria pontes sobre o vazio. |
| `grid` (tempo do compasso) | A câmera avança 1 arco arquitetônico por tempo (`beat`), solidificando a frase vocal recém-cantada no espaço. |
| `hits: {track: kick}` + `chord:` | Iluminação *uplighting* nas nervuras das colunas com a cor do acorde. |

---

# Referência: @uon.visuals (itens 11–18)

Motivos recorrentes do perfil: esferas de vidro e cromo com luz dentro, criaturas de tubo neon sobre xadrez, circuitos em camadas, caleidoscópio fractal com atraso por ramo, fitas de luz que se dobram, a cúpula do Sphere (Las Vegas), espirais de discos arco-íris, anéis de pontos LED. O traço comum: cor saturada em HDR, geometria raytraced, loops sem fim.

---

## 11. [x] `marbles_arc`: Pinball Óptico (bolas de gude de vidro e cromo)
→ [`shaders/shadertoy/marbles_arc.glsl`](shaders/shadertoy/marbles_arc.glsl), [`examples/me_diz_marbles.yaml`](examples/me_diz_marbles.yaml)
* **Categoria:** `Organic & particles` (`.glsl` com raytrace analítico de esferas, `takes_input=True`)
* **Referência:** [fótons batendo em bolas que quicam](https://www.instagram.com/uon.visuals/reel/DcADMqoNCba/), pilhas de bolhas, o coração de bolinhas.
* **Conceito:** Doze bolas num anel sobre um chão preto espelhado, uma por classe de nota na roda das quintas. A nota que soa acende a sua bola por dentro; a luz dela atravessa as de vidro e se reflete nas de cromo e no chão.

| Papel musical | Gesto |
|---|---|
| `voice:` (`u_p0..u_p3`, `u_l0..u_l3`) | A classe da nota escolhe a bola do anel (roda das quintas), a oitava dá o brilho; o nível acende a bola por dentro e a faz inchar e flutuar. Um acorde vira uma constelação de bolas acesas. |
| `before: {track: kick}` (`u_hop`) | As bolas saltam e **pousam no kick**: a parábola começa no chão e volta ao chão no instante do golpe. |
| `hits: {track: kick}` (`u_kick`) | O pouso: um clarão no chão e uma onda que corre pelo espelho. |
| `chord:` (`u_root`, `u_mode`, `u_tension`) | A tônica gira o anel para a frente da câmera; o modo troca o material (vidro claro no maior, cromo esfumaçado no menor); a tensão abre a dispersão cromática do vidro. |
| `u_video` | O clipe é o ambiente refletido e refratado nas bolas. |

---

## 12. [x] `squiggles_arc`: Bichinhos de Spline
* **Feito:** [`shaders/shadertoy/squiggles_arc/`](shaders/shadertoy/squiggles_arc/), cena `examples/uni_squiggles.yaml` (Uni). A melodia da voz e do baixo é lida dos stems por um sinal novo, `tune:`. **Falta:** esconder os bichos atrás das figuras (`mask`).
* **Categoria:** `Faces` (Layer GPU)
* **Referência:** ["squiggly creatures" feitas só com splines e `sin()`](https://www.instagram.com/uon.visuals/reel/DePbIBsRtLX/).
* **Conceito:** Vermes de tubo neon com carinha, deslizando sobre um chão xadrez espelhado.

| Papel musical | Gesto |
|---|---|
| `voice:` | Cada voz é um bicho; a melodia é a trajetória dele (pitch = altura no quadro). |
| `groove: {track: drums}` | A ondulação do corpo segue a levada (um gomo por semicolcheia com golpe). |
| `hits: {track: snare}` / `before:` | Pisca no golpe; se encolhe antes dele. |
| `mask` | Os bichos se escondem atrás das figuras. |

---

## 13. [x] `die_shot_arc`: O Silício que Toca
* **Feito:** [`shaders/shadertoy/die_shot_arc/`](shaders/shadertoy/die_shot_arc/), cena `examples/uni_die_shot.yaml` (Uni). É um túnel, como na referência, e não um chip plano; as trilhas são as 12 notas, e dentro de cada uma há um fio por instrumento.
* **Categoria:** `Stage` (`.glsl` com camadas de trilhas em profundidade)
* **Referência:** [6 camadas animadas a partir de diagramas de uma CPU AMD de 1982](https://www.instagram.com/uon.visuals/reel/Dd7oPxTh_g1/).
* **Conceito:** Trilhas de circuito procedurais em várias camadas de metal; pulsos de sinal correm pelas trilhas.

| Papel musical | Gesto |
|---|---|
| stems | Cada stem é um barramento; o nível dele é a corrente que passa. |
| `voice:` | Uma nota dispara um pulso pela trilha da sua classe de nota. |
| `groove:` | Os 16 bits da levada acendem um registrador de deslocamento. |
| `bar:` | Um "clock" varre o chip inteiro a cada compasso. |
| `chord:` | A cor de cada camada de metal. |

---

## 14. [x] `kaleido_canon`: Caleidoscópio em Cânone
→ [`core/video/kaleido_canon.py`](core/video/kaleido_canon.py), [`examples/me_diz_canon.yaml`](examples/me_diz_canon.yaml)
* **Categoria:** `Time & trails` (FX: post-op numpy + GPU com um anel de quadros). Saiu como FX, não como Generator: ele não existe sem a imagem de baixo, que é o que ele transforma.
* **Referência:** [caleidoscópio fractal que replica qualquer objeto, com atraso por transformação](https://www.instagram.com/uon.visuals/reel/DdFugYnsf9a/).
* **Conceito:** Cada nível da recursão mostra a imagem de baixo atrasada por uma subdivisão do tempo: os ramos de dentro ecoam o que aconteceu antes, como as entradas de um cânone.

| Papel musical | Gesto |
|---|---|
| `grid` | Os atrasos por ramo são valores de nota (ramo 1 = colcheia, ramo 2 = semínima…), em fase com o compasso. |
| `bar:` | A rotação do caleidoscópio avança uma figura por compasso. |
| `chord: size` / `mode` | O número de espelhos (3 na tríade, 4 na tétrade); o modo, a simetria. |

---

## 15. [x] `doyle_spiral_arc`: Espiral de Doyle
* **Feito:** [`shaders/shadertoy/doyle_spiral_arc/`](shaders/shadertoy/doyle_spiral_arc/), cena `examples/uni_doyle_spiral.yaml` (Uni). A espiral é (1, n), com n = semicolcheias do compasso: um braço só, uma volta por compasso. **Falta:** música que muda de fórmula no meio (o 6/4 do Deserto de lama): hoje o n vale para o render inteiro.
* **Categoria:** `Fractals` (`.glsl`, empacotamento de círculos autossimilar)
* **Referência:** as espirais de discos arco-íris do perfil.
* **Conceito:** Espiral de Doyle: cada círculo tangente a seis vizinhos, com zoom infinito que fecha o loop (como `mandelbox`).

| Papel musical | Gesto |
|---|---|
| `grid` | O par (p, q) da espiral vem da fórmula de compasso (3/4, 5/4, o 6/4 do Deserto de lama: braços diferentes). |
| `bar:` / beat | Um disco novo acende a cada tempo; o zoom fecha uma volta por compasso. |
| `chord:` | As cores dos anéis. |

---

## 16. [x] `moire_led_arc`: Moiré de Anéis de LED
→ [`shaders/shadertoy/moire_led_arc.glsl`](shaders/shadertoy/moire_led_arc.glsl), [`examples/me_diz_moire.yaml`](examples/me_diz_moire.yaml)
* **Categoria:** `Patterns & tunnels` (`.glsl`)
* **Referência:** os anéis de pontos LED do perfil.
* **Conceito:** Duas grades de pontos sobrepostas. A razão entre as grades é o intervalo entre duas vozes: consonância dá um moiré parado, dissonância faz o padrão "bater", como os batimentos acústicos, em pixels.

| Papel musical | Gesto |
|---|---|
| `voice:` (k = 0 e 1) | O intervalo entre as duas vozes escolhe a razão das grades. |
| `chord: tension` | Desafina as grades (o batimento acelera). |
| `hits:` | Um pulso de brilho que corre pelos anéis. |

---

## 17. [x] `fractal_ribbons_arc`: Fitas Fractais
* **Feito:** [`shaders/shadertoy/fractal_ribbons_arc/`](shaders/shadertoy/fractal_ribbons_arc/), cena `examples/uni_fractal_ribbons.yaml` (Uni). A dobra é por tempo (quatro por compasso em 4/4), não uma por compasso.
* **Categoria:** `Fractals` (`.glsl`, tubos de vidro luminoso em dobras KIFS)
* **Referência:** ["Fractal Ribbons" no Sphere](https://www.instagram.com/spherevegas/reel/DYFqFpwP5sA/).
* **Conceito:** Fitas de luz grossas, uma por stem, dobradas no espaço KIFS sem parar. Difere de `harmonograph_arc` (curvas de pêndulo, sem dobras).

| Papel musical | Gesto |
|---|---|
| stems (`level`) | A espessura e o brilho de cada fita. |
| `pitch:` | A torção da fita. |
| `bar:` | O ciclo de dobra, em fase com o compasso. |

---

## 18. [x] `sphere_stage_arc`: A Cúpula na Cidade
* **Feito:** [`shaders/shadertoy/sphere_stage_arc.glsl`](shaders/shadertoy/sphere_stage_arc.glsl), cena `examples/uni_sphere_stage.yaml` (Uni). Sem clipe, a cúpula é um olho com a íris do acorde. A cidade tem um gesto por peça da bateria: bumbo nas janelas e na água, caixa em janelas brancas e feixes, chimbal nos telhados, crash em fogos.
* **Categoria:** `Stage` (`.glsl`, `takes_input=True`)
* **Referência:** os posts fixados do perfil, na cúpula do Sphere em Las Vegas.
* **Conceito:** A camada de baixo projetada numa cúpula gigante de LED à noite, com reflexo na água e prédios em volta.

| Papel musical | Gesto |
|---|---|
| `u_video` | O clipe é o que a cúpula mostra (com a grade de LEDs aparente). |
| `bar:` | Uma varredura de scan pela cúpula a cada compasso. |
| `hits:` | A cidade pisca em resposta (janelas, reflexo na água). |
| `chord:` | O céu e a névoa tomam a cor do acorde. |

---

## 19. [x] `metaballs_arc`: Lava de Notas (metaballs)
→ [`shaders/shadertoy/metaballs_arc.glsl`](shaders/shadertoy/metaballs_arc.glsl), [`examples/me_diz_metaballs.yaml`](examples/me_diz_metaballs.yaml)
* **Categoria:** `Organic & particles` (`.glsl`, raymarch de um campo implícito, `takes_input=True`)
* **Origem:** pedido do Marco (07/12/2026), não do perfil.
* **Conceito:** Cada classe de nota que soa é uma gota de um líquido brilhante e espesso. As gotas ficam num anel na ordem da roda das quintas. Por isso as notas aparentadas (quinta, quarta) ficam vizinhas e se fundem numa massa só, enquanto as distantes (trítono, segunda) ficam separadas ou ligadas por um pescoço fino. Um acorde é uma escultura de gotas fundidas, e a condução de vozes é ver as gotas escorrendo de um lugar para o outro.
* **Movimento (da regra da referência):** a câmera orbita devagar e flutua em volta da massa, sem parar, e não há vista 2D parada. Quando a tônica muda, a câmera gira para encará-la.

| Papel musical | Gesto |
|---|---|
| `adsr:` (uma por classe de nota, `notes:` com todas as oitavas) | O tamanho da gota: o ataque a faz subir e inchar, o *release* a faz murchar e pingar para longe. Foi escolhido no lugar de `voice:` (uma gota por voz) porque a voz k troca de nota a cada acorde e a gota pularia de lugar; com uma gota fixa por classe, a troca de acorde é líquido escorrendo. |
| `chord: tension` | A tensão superficial: um acorde tenso deixa o líquido mais ralo e as gotas quase não se juntam; uma tríade limpa funde tudo numa massa redonda. |
| `chord: mode` | O material: maior é um vidro de cor clara; menor é óleo escuro com reflexo iridescente. |
| `chord: fifths` (`glide`) + `u_key` | Para onde a câmera olha: a gota da tônica do acorde. |
| `before:` + `hits:` (kick) | As gotas se encolhem um pouco antes do kick e se fundem de uma vez nele, com uma onda que percorre a superfície. |
| `hits:` (caixa) | Solta gotinhas da massa, que caem e voltam. |
| `u_video` | O clipe aparece no reflexo do líquido (e no fundo). |

**Técnica:** campo de influência $f(p) = \sum_i r_i^2 / |p - c_i|^2$ (ou o kernel polinomial de Wyvill, que tem suporte finito e é mais rápido), até 6 vozes mais as gotinhas soltas, com a superfície em $f = 1$. Raymarch com passo limitado pelo gradiente, normal pela diferença central e refração simples para o vidro. As cores vêm da mesma paleta FIFTHS de `marbles_arc` e `moire_led_arc`.

**Teste:** a mesma nota em duas vozes (ou uma quinta) funde numa massa só (um único componente na imagem), um trítono deixa duas massas separadas; `level` 0 apaga a gota; o kick muda a imagem.
