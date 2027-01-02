# Backlog: coleção de efeitos

Ideias de efeitos novos, para atacar um de cada vez. Cada um entra como
**layer source** (ou post-op) seguindo `docs/EFFECTS_GUIDELINES.md`.

A regra da coleção: o efeito é regido pela **partitura**, não só pelo volume.
Cada item diz o que cada papel musical (trilha MIDI, stem, acorde, forma)
faz com a imagem. Isso é o coração do efeito, e o resto é implementação.

Status: `[ ]` a fazer · `[~]` em andamento · `[x]` feito

---

## Definição de pronto (vale para todos)

- [ ] Roda na GPU (moderngl), com fallback só se for trivial; ≤ ~10 ms/frame em 720p
- [ ] Determinístico: mesma cena + seed ⇒ mesmo vídeo; movimento derivado de `t`, nunca de wall-clock
- [ ] Hits via `_layer_hits` (aceita `track:`, `notes:`, `audio:`); contínuos via `features_at` suavizados
- [ ] Registrado em `build_compositor()` com docstring de YAML no wrapper
- [ ] `tests/test_<efeito>.py`: shape/dtype, determinismo, um hit muda a imagem, gesto inválido levanta erro
- [ ] Cena de exemplo em `examples/` com o comando de render no cabeçalho
- [ ] Render de 8–9 compassos de uma música real revisado a olho (frames extraídos)

---

## Família orgânica (corpo)

A série começou com `eyes`. Tom: realista, úmido, perturbador.

### 0. [x] Base compartilhada "parede de carne" → `core/flesh.py`
Antes de bocas/colmeia, extrair do `core/eyes.py` o que é comum: Voronoi com
distância suave à borda, altura/normal da pele, poros, sulcos, SSS vermelho,
ACES. Vira um trecho GLSL incluído por vários efeitos.
- Deps: —
- Pronto quando: `eyes` usa a base e o render de `esfolado_olhos.yaml` não muda (comparar frames)
- Desde 28/12/2026 `eyes` tem desenho próprio, em três passadas (forma, luz, imagem), para ficar realista; a pele e a luz saíram para `core/skin.py`, que as bocas também usam. `core/flesh.py` ficou só com o `ossicone`

### 1. [x] `mouths`: parede de bocas → `core/mouths.py`, `core/voice.py`, `examples/esfolado_bocas.yaml`
Mesma parede, cada célula com lábios, dentes, língua e saliva.
| Papel musical | Gesto |
|---|---|
| stem de voz (volume) | abertura da boca |
| timbre da voz (formantes F1/F2) | formato: "a" aberto, "u" em bico, "i" esticado |
| caixa | dentes trincam (`clench`) |
| bumbo | lábios tremem |
| acorde | tom dos lábios / quão vermelho o interior |
- Tarefas: estimar F1/F2 do stem de voz (LPC por frame, cache como as outras features) · shader da boca (lábio com SSS, dentes com esmalte translúcido, cavidade escura, brilho de saliva) · wrapper `MouthsLayer`
- Deps: 0
- Música alvo: qualquer uma com voz forte; par natural com `eyes` numa mesma cena (alternar por `bars:`)

### 2. [cancelado em 27/12/2026] `flay`: esfolar
Superfície de pele que rasga a cada ataque, mostra músculo e fibras, e cicatriza.
| Papel musical | Gesto |
|---|---|
| bumbo | abre um rasgo (posição por hash, tamanho pela velocity) |
| caixa | rasgo mais raso e comprido (arranhão) |
| sustain dos pads / volume geral | velocidade de cicatrização |
| acorde | tom da carne exposta |
- Tarefas: campo de dano persistente em textura ping-pong (feridas acumulam e cicatrizam) · camadas pele → gordura → músculo fibroso, com borda de rasgo irregular · sangue escorrendo pela gravidade (opcional)
- Deps: 0
- Música alvo: **Esfolado**

### 3. [x] `hive_arc`: colmeia / casulos
- **Feito:** `shaders/shadertoy/hive_arc/`, cena `examples/enxame_hive.yaml` (Enxame). O favo é um mapa das notas (quinta à direita, terça maior acima), então o acorde são três células vizinhas. As abelhas seguem a gravação do enxame que há na música.
Favo hexagonal de cera com larvas se mexendo sob o opérculo.
| Papel musical | Gesto |
|---|---|
| notas do baixo | larvas pulsam (cada nota, uma região) |
| ataques (qualquer trilha escolhida) | um opérculo rompe |
| volume | quanto se mexem |
| acorde | tom da cera (âmbar → escuro) |
- Deps: 0 (a grade é hexagonal, mas pele/SSS são reaproveitados)
- Música alvo: **Enxame**

---

## Família física (realismo)

### 4. [x] `ferrofluid`: ferrofluido → `core/ferrofluid.py`, `examples/esfolado_ferrofluido.yaml`
Líquido preto espelhado que forma espinhos sob um campo magnético.
| Papel musical | Gesto |
|---|---|
| subgrave / stem de baixo | altura dos espinhos |
| bumbo | pulso do ímã: espinhos disparam e voltam com mola |
| acorde | rotação/rearranjo do padrão de espinhos |
| cada trilha MIDI escolhida (bumbo, caixa, baixo…) | o seu ímã: um pulso de mola a cada nota |
| forma da música (`bars:`) | número de ímãs (1 no verso, vários no refrão) — *ainda não: hoje os ímãs são fixos* |
- Tarefas: campo de altura com espinhos em arranjo hexagonal deformado pelo campo · raymarch do heightfield · material: reflexo de ambiente cromado quase preto, fresnel forte · física simples (mola amortecida por espinho) em Python, uniforms na GPU
- Deps: —
- Por que primeiro: maior impacto visual, fica fotorrealista, lê o grave de forma óbvia

### 5. [x] `ink`: tinta na água → `core/ink.py`, `core/video/ink.py`, `examples/uni_ink.yaml`
Simulação de fluido 2D; cada trilha injeta tinta da sua cor.
| Papel musical | Gesto |
|---|---|
| cada trilha MIDI | injeção de tinta na sua cor e posição (o arranjo fica visível) |
| velocity | quantidade e força do jato |
| volume geral | turbulência (vorticidade) |
| acorde | paleta das trilhas |
- Tarefas: Navier-Stokes estável (advecção semi-lagrangiana + projeção de pressão, Jacobi) em texturas float · tinta com absorção (Beer-Lambert) sobre fundo claro, para parecer tinta e não luz · mapeamento trilha → cor/posição no YAML
- Deps: —

### 6. [x] `mud`: lama rachando → `core/mud.py`, `core/video/mud.py`, `examples/deserto_mud.yaml` (Deserto de lama)
Feito sem simulação: o chão de cada instante sai dos golpes que levou, então qualquer quadro se desenha sozinho (a prévia pode pular). A mais: caixa = onda que faz as placas pularem, condução = pingos/furos, linha no chão a cada compasso, solo = rio que a guitarra desenha, órgão = cores. A umidade é `dries: [compasso, compasso]` ou um knob `dry`.
Crosta que seca e racha em polígonos; lama borbulha embaixo.
| Papel musical | Gesto |
|---|---|
| bumbo | rachaduras se propagam (fratura por Voronoi hierárquico) |
| stem de baixo | bolhas de lama sobem e estouram |
| forma da música | umidade: no início lama mole, no fim deserto seco |
- Deps: —
- Música alvo: **Deserto de lama** (lembrar do `--meter 22:6/4,27:5/4`)

### 6b. [x] `refracta`: fita de vidro iridescente → `core/refracta.py`, `core/video/refracta.py`, `examples/uni_refracta.yaml` (Uni)
Pedido do Marco (28/12/2026), a partir do primeiro vídeo do post "Refracta" (@marterium). Raios traçados de verdade dentro do vidro (BVH de forma fixa, refeita a cada quadro), 36 comprimentos de onda para a dispersão e a película calculada pela interferência (tabela espessura × ângulo). Qualquer quadro se desenha sozinho. Outros vídeos do mesmo post que a base alcança: vidro claro, fita de fios coloridos.

### 6c. [x] `jellyfish`: água-viva de vidro iridescente → `core/jellyfish.py`, `core/video/jellyfish.py`, `examples/uni_jellyfish.yaml` (Uni)
Pedido do Marco (28/12/2026): a casca é o vidro da `refracta`, e ela pulsa sempre, subindo. O traçador de raios comum às duas virou `core/glass.py`. Sino, 26 tentáculos e 6 braços são uma malha só, então os tentáculos se veem refratados pelo sino. A contração vai do topo à borda e segue pelos tentáculos; qualquer quadro se desenha sozinho.

### 6d. [x] `hex_city_arc`: cidade hexagonal de neon → `shaders/shadertoy/hex_city_arc/`, `examples/uni_hex_city.yaml` (Uni)
Pedido do Marco (28/12/2026), a partir de um reel do uon.visuals. O raio vai de coluna em coluna e cruza os tubos em ordem, então cada quina é uma linha exata. As dobras são deformações do espaço que valem o plano em 0 (inversão para a esfera, enrolar para o túnel, espelho para o teto), por isso uma vira a outra sem corte.

### 6e. [x] `spinor`: núcleo que gira preso por seis cabos de vidro → `core/spinor.py`, `core/video/spinor.py`, `examples/uni_spinor.yaml` (Uni)
Pedido do Marco (28/12/2026), a partir de um reel do uon.visuals. Sem física: o espaço em volta do núcleo é uma cebola de cascas, cada uma girada inteira por uma fórmula exata (truque do cinto), então os cabos nunca se tocam e tudo fecha em 720°. O vidro é o de `core/glass.py`, com refração calculada dentro de cada anel e as luzes compridas abertas em arco-íris. O que cada instrumento toca sai pelo cabo dele, um anel por semicolcheia.

### 6f. [x] `lotus_arc`: lótus de neon que nunca para de abrir → `shaders/shadertoy/lotus_arc/`, `examples/uni_lotus.yaml` (Uni)
Pedido do Marco (29/12/2026), a partir de um reel do planetzaza.art. Cada anel é uma taça com a mesma forma em outro tamanho; o raio é cortado por dois cones que contêm todas elas, e daí a conta sempre converge, mesmo com a câmera deitada. A memória dos anéis fica no Buffer A.

### 6g. [~] `liquid`: o que se mexe vira cromo líquido, fogo ou pontos (FX) → `core/liquid.py`, `core/video/liquid.py`, `examples/uni_liquid_chrome.yaml`, `examples/uni_liquid_fire.yaml`, `examples/uni_liquid_dots.yaml` (Uni)
Pedido do Marco (29/12/2026), a partir da demo do Photism ("Limitless Motion"). O fluxo óptico da imagem de baixo empurra o fluido da `ink`; os sulcos são desenhados no lugar de onde o metal veio, e por isso um gesto os arrasta em fios. Um corte é reconhecido pelo que o movimento não explica, e não empurra nada. `material: fire`: a matéria é calor, que sobe sozinho e esfria até acabar; a figura vira brasa, e as chamas nascem do que se mexe e dos contornos de cima. O acorde fica dentro das cores de fogo (`span`): com a roda inteira parecia neon. `material: dots`: 400 mil pontos, cada um com um lugar na figura e uma mola até ele; o gesto e as batidas soltam as molas, e no corte os pontos de uma figura voam e montam a outra. Falta outro material, na mesma base: tinta.

### 6h. [x] `crystal_heaven_arc`: voo por portais de cristal sobre dunas de lantejoulas → `shaders/shadertoy/crystal_heaven_arc/`, `examples/uni_crystal_heaven.yaml` (Uni)
Pedido do Marco (29/12/2026), a partir de um reel feito com IA; aqui é 3D de verdade (raymarching). Cada portal são duas trombetas de renda que se encontram em arco e nascem das dunas quando a câmera chega; as lantejoulas têm lugar fixo no chão e piscam conforme se passa por elas; as nuvens são volume; os raios do sol se abrem no espectro e somem quando algo passa na frente dele. A voz é o sol, a caixa redistribui os raios, o bumbo é uma onda de luz no chão, o acorde tinge o cristal.

### 6i. [x] `mandala_dive_arc`: mergulho sem fim por mundos emoldurados pelas pétalas do lótus → `shaders/shadertoy/mandala_dive_arc/`, `examples/uni_mandala_dive.yaml` (Uni)
Pedido do Marco (29/12/2026), a partir de um reel ("Infinite Zoom Nebula"). Cada mundo é um disco com uma porta redonda, e atrás dela está o próximo; as pétalas são as mesmas do `lotus_arc`, agora em `shaders/lib/petals.glsl`. Os rios de luz são as linhas de um escoamento com algumas nascentes (potencial complexo), com pérolas que correm por elas. Cada mundo guarda o acorde de quando apareceu no fundo, e o traz para a frente.

### 6j. [x] `cosmic_tube_arc`: voo por um tubo de estrelas, linhas e rastros, com mandalas coladas na parede → `shaders/shadertoy/cosmic_tube_arc/`, `examples/uni_cosmic_tube.yaml` (Uni)

É a leitura certa da referência do 6i (correção do Marco): não são portas dentro de portas, é a parede de um tubo curvo vista de dentro. Os anéis de pétalas são os mesmos do mergulho, em `shaders/lib/mandala.glsl`.

### 6k. [x] `bloom_garden_arc`: flores feitas de flores sob um filme de cores → `shaders/shadertoy/bloom_garden_arc/`, `examples/uni_bloom_garden.yaml` (Uni)

Pedido do Marco (31/12/2026), a partir de um reel feito no After Effects. A primeira versão (câmera voando, anéis concêntricos) não parecia com a referência e foi refeita a partir de medidas dos quadros: flores numa malha escalonada, a de baixo por cima da de cima; em volta de cada uma, anéis de 6 rosetas (razão 1,38), e em volta de cada roseta, anéis de 8 pontos (razão 1,33). O desenho fica parado. Todos os pontos tocam o mesmo filme de cores de 16 s, adiantados ou atrasados: pontos antes do fundo, miolo da roseta antes da borda, centro da imagem antes dos cantos, miolo da flor grande por último.

### 6l. [x] `burn`: papel fotográfico que queima e mostra o que está atrás → `core/burn/`, `core/video/burn.py`, `examples/uni_burn.yaml` (Uni)
Pedido do Marco (31/12/2026), a partir do site burn.nk412.com. O papel, as chamas, a fumaça e as cinzas são o código do autor (Nagarjuna Kumarappan, licença MIT), que roda num Chrome sem janela e fica intocado em `F:/workspace/vendor/burn`: as poucas linhas que mudam são trocadas ao servir (`PATCHES`). O ARC manda os passos de 1/60 s um a um, então nenhum quadro se perde e a mesma música queima sempre igual. O papel dura sempre `lasts` compassos: o fogo se apressa ou espera. Serve de transição (`repeat: false`), e pode queimar a própria imagem de baixo (`image: under`).

### 6m. [x] `star_dive_arc`: mergulho sem fim por anéis de estrelas → `shaders/shadertoy/star_dive_arc/`, `examples/uni_star_dive.yaml` (Uni)
Pedido do Marco (31/12/2026), a partir de um reel do planetzaza.art. Medido quadro a quadro: 8 pontas, cada anel 1,3 vez o de dentro, quatro recheios em sequência e três cores de moldura. Cada anel é uma estrela com a mesma forma em outro tamanho, girada meia peça, e o de fora cobre o de dentro. A onda gira um anel de cada vez, no intervalo em que passa de um ao outro: no meio dela dois anéis se alinham e viram zigue-zague. O Buffer A guarda 8 compassos do que tocou.

### 6n. [x] `foam`: espuma que desenha glifos → `core/foam_volume.py`, `core/foam.py` (poeira), `core/video/foam.py`, `examples/uni_foam.yaml` (Uni)
Pedido do Marco (31/12/2026), a partir de um reel do raul.visuals ("Spume", da série Atmoglyph, feito no EmberGen). Medido no original: a onda cruza do centro à borda em 0,3 a 0,5 s, de 2 a 4 vezes por segundo, leva uma borda clara e deixa um rastro de anéis que escorrega de volta. A 1ª versão era só de grãos e pareceu "uma fina camada de areia" (Marco): agora é um fluido 3D raso, com espessura, sombra própria e pressão, em compute shader (OpenGL 4.3); os grãos ficaram só para a poeira do crash. Os anéis e as paredes não são desenhados, só não deixam espuma ficar ali. Não usar `build_mipmaps` em textura 3D: custou 900 ms por passo, contra 1 ms da redução própria. Câmera parada, de cima, como no original. A tabela `GLYPHS` tem um glifo por passo do ciclo de quintas e evita de propósito sinais que já significam algo (triângulos cruzados, cruz em círculo).

### 6o. [x] `pin_tunnel_arc`: dentro de um túnel em anel feito de pinos → `shaders/shadertoy/pin_tunnel_arc/`, `examples/uni_pin_tunnel.yaml` (Uni)
Pedido do Marco (31/12/2026), a partir de um vídeo do r/Fractalish. Medido no original: a câmera e as dobras ficam paradas (a média de todos os quadros mostra a forma), a parede escorre de um polo ao outro e a cor dá a volta em 7,5 s, ou 4 compassos da Uni. O risco colorido é a lateral do pino, de outra cor que o topo.

### 6p. [x] `layer_dive_arc`: queda sem fim em poços de camadas finas em 3D → `shaders/shadertoy/layer_dive_arc/`, `examples/uni_layer_dive.yaml` (Uni)

Referência: um vídeo de r/psychedelicartwork, chapado e com os anéis andando para dentro. Medidas dele, seguidas aqui: 39 ciclos de vermelho, azul e verde na largura, todos iguais; lados de 30 em 30 graus; ondas de 1,27 ciclo; poucos centros, a meia tela um do outro. A primeira versão era um fractal (poço dentro de poço, anéis largos na frente e minúsculos no fundo) e foi recusada pelas proporções.

### 6q. [x] `still_bloom_arc`: flor trançada que parece crescer e não sai do lugar → `shaders/shadertoy/still_bloom_arc.glsl`, `examples/uni_still_bloom.yaml` (Uni)
Pedido do Marco (01/01/2027), a partir de um vídeo enviado por ele. Medido no original: a forma não se mexe; dez espirais logarítmicas para cada lado (0,552 rad por e-vez de raio), por cima e por baixo alternadas; uma volta de cor por segundo; as três cores são a mesma onda defasada em um terço; fundo 126. O perfil da fita (força, cor, contorno) foi copiado em 29 pontos. Diferença média para o original: 4,6 em 255.

### 6r. [x] `zonohedron_arc`: cristal dentro de uma casca de placas de vidro → `shaders/shadertoy/zonohedron_arc.glsl`, `examples/uni_zonohedron.yaml` (Uni)

Referência: joe_ryba, "Zonohedron" (Instagram DhpD7rBln_N), que traz também a versão em linhas. As placas da frente foram medidas nela; as de trás são as mesmas giradas meia volta.

### 6s. [x] `filament_arc`: nuvem de fitas de luz, cada uma de uma parte da música → `shaders/shadertoy/filament_arc/`, `examples/uni_filament.yaml` (Uni)

Referência: bryan_the_coleman, "Displacement XI — Filament" (Instagram DhqLqW1NT2Z): 76 fitas; a nota acende uma delas em um ou dois quadros, ela escorrega pelo trilho e a luz passa para as vizinhas; verde quando entra a voz.

### 6t. [x] `lamp_tunnel_arc`: tubo de espelhos com anéis de lâmpadas → `shaders/shadertoy/lamp_tunnel_arc.glsl`, `examples/uni_lamp_tunnel.yaml` (Uni)

Referência: mesmerizeapp (Instagram De5XrehRlYJ). Medido no original: 12 lâmpadas por anel, anéis alternados, um anel por segundo; 120 tiras de espelho, e cada conta é o reflexo da lâmpada do lado oposto cortado pela tira; o tubo afunila ao longe.

### 7. [x] `murmuration`: revoada de estorninhos → `core/flock.py`, `core/video/murmuration.py`, `examples/uni_murmuration.yaml` (Uni)
Feito com 110 mil pássaros: a vizinhança é uma grade 3D de densidade e direção média (campo médio), não pares. A caixa é um falcão que atravessa o bando. A mais: bumbo = onda escura de virada, chimbal = sol nas asas, crash = o bando estoura, céu com as cores do acorde, água embaixo. O lugar no céu muda a cada `place:` compassos, não por seção.
Centenas de milhares de pássaros com comportamento de bando.
| Papel musical | Gesto |
|---|---|
| contorno da melodia (altura das notas do lead) | altura/forma da nuvem |
| caixa | o bando se parte e volta a se juntar |
| volume | densidade / velocidade |
| forma da música | ponto de atração muda por seção |
- Tarefas: boids na GPU (compute shader ou ping-pong de texturas, grade espacial para vizinhança) · render como pontos pequenos escuros com desfoque de profundidade sobre céu de fim de tarde
- Deps: — (não estender `core/particles*.py`, que é legado congelado)
- Música alvo: **Enxame**

---

## Família "a partitura vira objeto"

### 8. [x] `strings`: cordas vibrando → `shaders/shadertoy/strings_arc/`, `examples/uni_strings.yaml` (Uni)
Feito como shader. A altura vem dos stems (`tune:`) e do acorde (`struck:`), então a força do golpe é o volume do stem, não a velocity. O material muda pelo grave e agudo (as 20 mais graves são encapadas), não por trilha.
Um instrumento imaginário com uma corda física para cada nota tocada.
| Papel musical | Gesto |
|---|---|
| cada nota MIDI (altura) | qual corda (posição/espessura) |
| velocity | amplitude do golpe |
| duração da nota | quanto tempo vibra antes de abafar |
| trilha | material da corda (aço, nylon, tripa) |
- Tarefas: onda 1D por corda com harmônicos e decaimento (analítico, sem simulação) · render 3D com reflexo metálico e desfoque de movimento na parte que vibra
- Deps: —

### 9. [x] `slitscan` (post-op): atraso de tempo por linha → `core/slitscan.py`, `examples/esfolado_olhos_slitscan.yaml`
Cada linha da tela mostra um instante diferente do passado.
| Papel musical | Gesto |
|---|---|
| volume | quanto atraso (0 = imagem normal) |
| bumbo | onda de atraso atravessa a tela |
| forma da música | direção (vertical, horizontal, radial) — *hoje: uma camada `slitscan` por direção, cada uma com seu `bars:`* |
- Tarefas: ring buffer de frames na GPU (textura 3D ou array) · `process(frame, t)` lê cada linha no frame certo
- Deps: — (funciona sobre qualquer camada, inclusive `eyes`)

---

## Família "o vídeo como matéria" (lê os frames dos `--clips`)

Efeitos que analisam o quadro composto até ali (os clipes, ou qualquer camada
abaixo) e extraem dele algo para brincar: os **contornos** ou um **mapa de alturas**
(brilho do pixel = altura). Entram como post-op (`process`) ou como camada que se
pinta com o que está embaixo (`frame_at_over`, como a chama com `paint: under`).
Pensados primeiro para clipes cartoon, cujo traço limpo dá contornos fechados.

### 10. [~] Base compartilhada "leitura do quadro" → `core/frame_read.py` (contornos: feito; regiões e altura: a fazer)
Um passe de GPU que recebe o frame e devolve, em texturas: contornos (Sobel ou
diferença de gaussianas, com limiar e engrossamento opcional), máscara de regiões
fechadas, e altura suavizada (luminância com blur). Os itens abaixo leem daqui.
- Tarefas: `core/frame_read.py` sobre o `ShaderPass` (upload do frame, passes em ping-pong) · parâmetros de limiar/espessura no YAML · testes com imagens sintéticas (quadrado desenhado, gradiente)
- Deps: —
- Pronto quando: um desenho sintético dá contornos fechados, e um gradiente dá uma rampa de altura

### 11. [x] `drops`: gota que se espalha até os contornos → `core/drops.py`, `examples/esfolado_gotas_curadoria.yaml`
A cada ataque cai uma gota num ponto; ela pega a cor do pixel onde caiu e se
espalha, como um balde de tinta lento, até bater nos contornos do desenho.
| Papel musical | Gesto |
|---|---|
| caixa (ou trilha escolhida) | solta uma gota (posição por hash, ou no ponto mais claro/escuro) |
| velocity | velocidade de espalhamento |
| duração da nota / envelope | quanto tempo a mancha fica antes de secar e sumir |
| acorde | cor da gota: a do pixel onde caiu, ou a da paleta do acorde |
- Tarefas: crescimento de região na GPU (a mancha dilata alguns pixels por frame e para na máscara de contornos) · várias manchas vivas ao mesmo tempo, cada uma com cor e idade · borda da mancha com leve brilho/umidade · o contorno pode deixar vazar um pouco (limiar), para gotas atravessarem traços finos
- Variação `shape: spiral` (`examples/esfolado_gotas_espiral_curadoria.yaml`): a tinta enche a região do mesmo jeito, mas só aparece num braço de espiral que se enrola para fora do ponto da gota (`pitch`, `turns`, `arm`, `spin`)
- Deps: 10

### 12. [ ] `neon_lines`: só os contornos, em neon
| Papel musical | Gesto |
|---|---|
| acorde | cor do neon |
| compasso (fase) | o traço vai sendo desenhado ao longo do compasso |
| bumbo | pulso de brilho (glow) |
- Deps: 10

### 13. [ ] `recolor`: recolorir o cartoon por regiões
Cada região fechada pelos contornos ganha uma cor chapada; a paleta troca a cada acorde.
| Papel musical | Gesto |
|---|---|
| acorde | paleta (a região mantém o "índice" de cor, a paleta muda) |
| caixa | embaralha quais regiões ficam com qual cor |
- Tarefas: rotular regiões (componentes conexos na GPU por propagação de rótulo, ou na CPU em baixa resolução) · manter o rótulo estável entre frames (casar regiões pelo centroide)
- Deps: 10

### 14. [x] `disintegrate`: o desenho vira poeira → `core/sandlines.py` (`source: sandlines`), `examples/esfolado_areia_curadoria.yaml`
Partículas nascem sobre os contornos, com a cor do traço; o bumbo as sopra para longe e o desenho se refaz.
- Feito como areia branca: o primeiro frame do clipe de cada compasso é invertido, o contraste esticado, e o quase branco (o traço) vira areia; a imagem some. A cada compasso a areia escorre para as linhas do desenho novo. A onda de choque do item 20 colore a areia e a arremessa para fora e para cima (física: voo com gravidade, quique, atrito de Coulomb no chão); a vibração da placa traz de volta ao traço (`pull`). Um kick faz a placa inteira pular (`jump`). Simulação na GPU, 200 mil grãos, ~3 ms/frame
- A fazer: grãos com a cor do traço original (hoje brancos) como opção
- Deps: 10 (as partículas na GPU; não estender `core/particles*.py`, legado congelado)

### 15. [ ] `relief`: o vídeo esculpido
O frame vira superfície 3D (barro, metal batido); a luz gira no ritmo; a câmera inclina com o grave.
- Deps: 10 (altura)

### 16. [ ] `pinscreen`: brinquedo de pinos
Uma grade de pinos empurrados pelo brilho do vídeo; o bumbo empurra todos de uma vez.
- Deps: 10 (altura)

### 17. [ ] `ferrofluid` pintado pelo vídeo
Extensão do item 4: o campo magnético vem do brilho do vídeo (os espinhos crescem onde é claro) e o reflexo usa as cores do quadro.
- Deps: 4, 10 · o que menos dá trabalho: o motor já existe

### 18. [ ] `ripples`: superfície de água sobre o vídeo
Cada batida cai uma gota; as ondulações (equação de onda de verdade, ping-pong na GPU) entortam o vídeo por refração e dão brilho especular.
- Deps: — (combina com 11: a mesma gota pode espalhar cor e ondular)

### 19. [ ] `topo`: mapa topográfico
Curvas de nível do brilho do vídeo; as linhas sobem e descem com o grave.
- Deps: 10 (altura)

### 20. [x] `shockwave` (post-op): onda de choque nos contornos → `core/shockwave.py`, `examples/esfolado_onda_curadoria.yaml`
Vem do gesto `ring` da areia (`core/chladni.py`, `_gesture`), que ficou ótimo no trecho
de piano do `esfolado.mp4` (compassos 22–35): a cada nota um anel nasce e se expande
(~0,6 s), dobra a imagem por onde passa como uma lente e tinge **só as linhas** da
figura (a areia branca vira rosa), deixando o fundo escuro como está. Aqui o mesmo,
sobre qualquer imagem, pensado para cartoons: as cores do cartoon são **invertidas**,
então o traço preto vira linha branca sobre fundo escuro, como a areia, e a onda
atravessa o desenho.
| Papel musical | Gesto |
|---|---|
| trilha escolhida (no esfolado era o piano, `track: 7`) | cada nota solta um anel; acordes soltam anéis sobrepostos |
| velocity | força do empurrão e do brilho do anel |
| acorde | cor que a onda dá às linhas |
| bumbo (opcional, como o `punch` do `kick-2`) | a imagem toda incha um pouco e dá um flash |
- Tarefas: inversão opcional (`invert: true`) antes de tudo · anel gaussiano como na areia (velocidade, largura, vida, empurrão radial) virando deslocamento de pixels (lente) na GPU · tingir só onde há linha: máscara pelo brilho (linhas claras depois da inversão) ou pelos contornos do item 10 · vários anéis vivos ao mesmo tempo · centro do anel: meio da tela (como na areia), ponto por hash, ou onde caiu a gota do item 11
- Referência dos números da areia: `RING_SPEED = 3.2`, `RING_WIDTH = 0.12`, `RING_PUSH = 0.06`, `RING_LIFE = 0.6` (unidades de campo: a tela tem 2 de altura)
- Deps: — (máscara por brilho); 10 melhora a máscara em vídeos que não são cartoon

---

## Família "as figuras do vídeo" (máscaras SAM2)

O render base vira uma **trilha de máscaras**: o SAM2 separa cada plano em objetos
(as figuras) e grava isso uma vez só, quadro a quadro. Os efeitos leem as máscaras pelo
tempo da música. As figuras viram a banda: cada instrumento ganha um corpo na tela.

Pipeline (o comando completo fica no cabeçalho de cada cena):

```
clip_generator.py (só "- source: clips")  →  render base + <stem>_cuts.json (os cortes)
segment_video.py --video <base>           →  <base>_segments/ (máscaras; --preview pra ver)
clip_generator.py --scene <cena> --masks <base>_segments
```

As máscaras são PNGs de 16 bits com o id de cada objeto. Num visualizador de imagem
parecem pretas; para vê-las, use o `_segments_preview.mp4`. Os cortes vêm do
`_cuts.json` que o render grava. Detectar cortes pela imagem confunde clipes que
piscam com cortes.

### 21. [x] Trilha de máscaras → `core/segment/mask_track.py`, `segment_video.py`
SAM2 por plano: objetos acompanhados pelo plano inteiro. Cada objeto tem id, tamanho
médio e posição.

### 22. [x] `mask:` em qualquer camada → `core/video/matte.py`, `examples/esfolado_world_melts.yaml`
`where: inside | outside`, `objects`, `grow`, `feather`. O mundo derrete (feedback,
shader, slitscan `outside`) e as figuras ficam nítidas, ou o contrário.

### 23. [x] `cast`: elenco por papel → `core/video/cast.py` (GPU + numpy)
Os papéis são preenchidos de novo em cada plano. `who` aceita:
- tamanho: `largest`, `second`, `third`, `fourth`;
- posição: `leftmost`, `rightmost`, `topmost`, `bottommost`;
- `all`, `background` ou uma lista de ids.

O papel toca com `plays`, que é um trigger comum (`track`, `notes`, `audio`, `score`).

| Ato | Gesto | Cena |
|---|---|---|
| `punch` | salta do papel na batida, maior, com sombra | `esfolado_cast` |
| `shake` | tranco lateral, deixa o fantasma | `esfolado_cast` |
| `tint` | ganha cor mantendo o sombreado (acorde ou cor fixa) | `esfolado_cast` |
| `glow` | halo no contorno | `esfolado_cast` |
| `presence` | silhueta chapada até o instrumento tocar | `esfolado_cast` |
| `rings` | anéis saem do contorno como sonar (grave grosso, forte brilhante) | `esfolado_melodia` |
| `echo` | fantasmas enquanto a nota soa, rastro proporcional à duração | `esfolado_melodia` |
| `carry` | atravessa o corte como adesivo até a próxima batida | `esfolado_colagem` |
| `wake` | rastro temporal: onde a figura passou fica e se apaga | `esfolado_rastro*` |
| `sing` | sobe e desce com a melodia, voltando ao lugar entre as frases | `me_diz_canto` |
| `clock` | só anda enquanto o instrumento toca; congela entre as notas | `me_diz_canto` |
| `scope` | osciloscópio no contorno: as notas que soam viram ondas em volta | `me_diz_scope` |

Detalhes do `wake`:
- **`hold`**: quanto tempo o rastro fica ligado. `note` = enquanto a nota soa; `bar` = até o fim do compasso; um número = segundos.
- **`length`**: segundos até o rastro cair a ~5%.
- **`every`**: amostragem, em segundos ou como valor de nota na grade (`1/16`). Vira um estroboscópio de cópias; sem ele, o rastro carimba todo quadro.
- **`shift` + `direction`**: o rastro deriva em pixels/s, e a cada clipe a direção gira pelo ângulo áureo.
- **`amount`**: opacidade. **`color`**: tinge o rastro.
- Um corte apaga o rastro.

Todas as cenas juntas: `esfolado_completo`, `carrossel_completo`, `carrossel_retrato`,
`carrossel_abstrato` e `me_diz_capa`.

### 24. [ ] Próximos atos e ideias
- [ ] `stutter`: a figura engasga (repete alguns quadros) na batida. É o mais barato.
- [ ] O acorde escolhe quem acende (cada figura com uma nota do acorde).
- [ ] Wipe pela silhueta: a troca de clipe acontece através do contorno da figura.
- [ ] Parallax 2.5D: figuras e fundo em planos que se deslocam na batida.
- [ ] Partículas que saem do contorno.
- [ ] Repintura mascarada no ComfyUI (só o fundo, ou só as figuras; ver `esfolado_repaint`).
- [ ] Filtro de balões de fala, que hoje às vezes viram personagens.
- [ ] Escolher figuras por classe (`who: person`): caixas do YOLO como prompts do SAM2. Fica para quando houver vídeo com pessoas.
- [ ] `wake` atravessando o corte (como o `carry`), para rastros mais longos que o plano.

---

## Da pesquisa de out/2026: outros visualizadores e fractais

Três levantamentos foram feitos:
- visualizadores audio-reactive: MilkDrop/Butterchurn, Hydra, Synesthesia, parseq e TouchDesigner;
- fractais 2D: flames, Julia/Newton/Lyapunov, Droste e Kleinianos;
- fractais 3D: Mandelbulber, Fragmentarium, KIFS e Marble Marcher.

As ideias abaixo são as que **não** estavam no backlog. Elas estão agrupadas pelo papel
da música, e não pela técnica.

**Licenças.**
- Mandelbulber, Fragmentarium, Marble Marcher, flam3/Fractorium e XaoS são GPL.
- A Hydra é AGPL.
- Os shaders do Shadertoy são CC BY-NC-SA por padrão.

Em todos esses casos, escrever do zero a partir da matemática. Butterchurn (MIT) e
jsexp (BSD) podem ser aproveitados com atribuição.

**Caminho rápido.** A maioria cabe num `.glsl` nosso (`_arc`) no adaptador shadertoy,
ligado à música por `uniforms:`, sem Python novo. Depois vira camada própria, se valer.

### 25. A base: como a música vira número
- [x] Knob `chord:` → `core/video/layers.py`. É o acorde que soa agora: `root`, `tone` (terça, quinta…), `size`, `mode` (maior/menor/sus) e `tension`, com `glide`.
- [x] Knob `groove:` → `layers.py`. É a levada do compasso como número: o bit k acende quando a semicolcheia k tem batida (`ago: 1` dá o compasso anterior, `part: steps` o tamanho).
- [x] Knob `cut:` → `layers.py` + `ClipComposer.cut_times`. É o corte de clipe, conhecido **antes** de chegar: `count`, `since`, `until` e `phase`.
- [x] `channel: mask` / `mask_distance` no shadertoy → `core/shadertoy.py` + `ShadertoyLayer` (`examples/me_diz_julia.yaml`): as figuras, ou a distância com sinal até o contorno, como textura do shader.
- [x] **Intensidade relativa** → knob `relative:` (`examples/me_diz_envelopes.yaml`): uma banda contra a própria média recente (1 = como de costume), com ataque e soltura; a estrofe se mexe e o refrão não satura. ("Presença" e "intensidade" do Synesthesia ficam por fazer.)
- [x] **Envelope ADSR com note-off** → knob `adsr:` (`examples/me_diz_envelopes.yaml`): sobe, cai até o sustain enquanto a nota soa e solta no fim dela; a velocity escala o pico. E `voice:` dá a k-ésima nota soando (altura e nível).
- [x] **Antecipação** → knob `before:` (sobe de 0 a 1 antes de cada batida) e `cut: until` (o tempo até o próximo corte).
- [~] **Moduladores** → knobs `lfo:` (seno, triângulo, serra, quadrada, pulso; período em valor de nota, na grade) e `random_on:`, e `gain`/`bias` em todo knob (`examples/me_diz_lfo.yaml`). Valem nos `uniforms:` do shadertoy e nos parâmetros que aceitam knob (`chord_color`, `flame_lens`, `time_map`, `pixel_sort`, `nebulabrot`, `deep_zoom`, `flythrough`, os `weights:` do `flame`). Falta: qualquer parâmetro de qualquer camada (cada camada lê os seus na criação).

### 26. O corte como gesto (transições)
Hoje o corte é seco. O knob `cut:` dá ao efeito o tempo até o corte. Para misturar dois
clipes, o efeito precisa segurar o último quadro do plano que sai, como o `carry` faz.
- [x] **Padrões do MilkDrop** → `core/video/transition.py` (`source: transition`, `examples/me_diz_transicao.yaml`; padrões `sweep`, `radial`, `iris`, `plasma` e `figures`; o plano velho fica parado durante a troca): o clipe novo entra por uma frente que varre num ângulo, sai do centro ou vem em manchas de plasma. Fórmula: `clamp(p*(1+b)/b - (1-t)/b, 0, 1)` (Butterchurn `blendPattern.js`, MIT). O avanço segue o último tempo antes do corte, e a bateria escolhe o padrão. Variante ARC: o campo é a distância às figuras, então elas trocam primeiro e o mundo depois. É mais geral que o wipe pela silhueta do item 24.
- [x] **Portal Menger** → padrão `menger` da `transition` (`examples/me_diz_portais.yaml`): os buracos do tapete abrem nível por nível, os maiores primeiro.
- [x] **Wipe pelas curvas de nível de um Julia** → padrão `julia` da `transition` (`examples/me_diz_portais.yaml`; um `c` novo por corte, ainda não o do acorde).
- [~] **Droste como transição** → padrão `spiral` da `transition` (`examples/me_diz_espiral.yaml`): o plano novo entra pelos braços de uma espiral logarítmica. A versão inteira (o clipe novo dentro da cópia interna antes do corte) precisa do compositor entregar o próximo clipe antes da hora.
- [x] **Datamosh** → `core/video/datamosh.py` (`source: datamosh`, `examples/me_diz_datamosh.yaml`; CPU): no corte, os pixels do plano velho são arrastados pelo fluxo ótico (OpenCV DIS) do novo, em macroblocos, até `length` ou a batida de `until`.

### 27. A harmonia como cor e forma
- [x] **Paleta pelo acorde** → `core/video/chord_color.py` (`source: chord_color`, `examples/me_diz_paleta.yaml`): a luminância do quadro passa por uma rampa feita das notas do acorde. A qualidade define luz e saturação: maior mais claro, saturado e amarelo; menor mais escuro e azul (Palmer et al., PNAS 2013). A rampa troca em um tempo. Usar a cor do baixo no fundo e a do acorde nas figuras, via `mask:`.
- [x] **Newton cujas raízes são as notas do acorde** → `shaders/shadertoy/newton_acorde_arc.glsl` (`examples/me_diz_newton.yaml`; Nova fica para depois), nos ângulos da roda de 12. Numa troca de acorde as raízes deslizam e as bordas se retrançam. Cada bacia ganha a cor da sua nota. Variante: cada bacia mostra o clipe girado (um caleidoscópio do acorde).
- [x] **KIFS 3D com simetria pelo acorde** → `shaders/shadertoy/kifs_acorde_arc.glsl` (`examples/me_diz_kifs.yaml`; os orbit traps já pintam com tônica, terça e quinta): icosaédrica para maior, octaédrica para menor, tetraédrica para dim/aug. A tônica gira as dobras e o kick infla a escala.
- [~] **Orbit traps harmônicos**: feitos no KIFS (tônica, terça e quinta) e no Julia 4D; falta virar um include GLSL comum, inclusive para `mandelbulb` e `mandelbox`.
- [x] **Notas como luzes dentro do fractal** → `u_p0..3`/`u_l0..3` do `kifs_acorde_arc.glsl` + knob `voice:` (`examples/me_diz_luzes.yaml`): cada nota do órgão é uma luz no espaço do cristal (ângulo pela roda das quintas, altura pela oitava) e ilumina as dobras perto dela enquanto soa.
- [x] **Julia quaterniônico** → `shaders/shadertoy/julia4d_arc.glsl` (`examples/me_diz_julia4d.yaml`): o acorde move `c`, a melodia percorre a fatia 4D, o kick faz a superfície ferver.

### 28. A bateria como estrutura
- [x] **Lyapunov** → `shaders/shadertoy/lyapunov_bateria_arc.glsl` + knob `groove` (`examples/me_diz_lyapunov.yaml`): a sequência A/B é a bateria do compasso em semicolcheias (bumbo = A, caixa = B). Cada levada tem a sua paisagem, e uma virada a muda. Num compasso de outro tamanho a sequência muda (Deserto: 5/4 → 6/4).
- [x] **Fractal 3D híbrido** → `shaders/shadertoy/hibrido_arc.glsl` (`examples/me_diz_hibrido.yaml`): cada iteração olha uma semicolcheia: bumbo = dobra Mandelbox, caixa = dobra octaédrica, prato = dobra tetraédrica com giro, nada = Menger. Cada levada vira uma espécie, derretendo de um compasso para o outro.

### 29. O fractal deformando o clipe
- [x] **Variações do flame como lente sobre o vídeo** → `core/video/flame_lens.py` (`source: flame_lens`, `examples/me_diz_lente.yaml`): swirl, bubble, spherical e outras, cada peso vindo de um stem. Reaproveita `core/flame.py`.
- [x] **Droste** → `shaders/shadertoy/droste_arc.glsl` (`examples/me_diz_droste.yaml`): o quadro contém a si mesmo na espiral de Escher, um nível por compasso.
- [x] **Julia com orbit trap feita da figura** → `shaders/shadertoy/julia_figuras_arc.glsl` (`examples/me_diz_julia.yaml`): as figuras se repetem pelos filamentos do Julia; o acorde move `c`.
- [x] **MRCM, a "copiadora"** → `shaders/shadertoy/copiadora_arc` (`examples/me_diz_copiadora.yaml`): quatro lentes, cada uma de um instrumento.
- [x] **Ladrilhamento hiperbólico {p,q}** → `shaders/shadertoy/hiperbolico_arc.glsl` (`examples/me_diz_hiperbolico.yaml`): `q` pelo tamanho do acorde, um ladrilho por tempo.
- [x] **Pérolas de Indra** → `shaders/shadertoy/perolas_arc.glsl` (`examples/me_diz_perolas.yaml`): a gaxeta apoloniana 2D por inversões (não a fatia de Maskit), o clipe dentro de cada pérola, a melodia na força da inversão.
- [x] **Domain warp** → `shaders/shadertoy/domain_warp_arc.glsl` (`examples/me_diz_marmore.yaml`): grave e presença relativos nos dois estágios.
- [~] **Modulação cruzada** → `shaders/shadertoy/fluxo_cromatico_arc.glsl` (`examples/me_diz_fluxo.yaml`): o modulateHue (as cores empurram a imagem, acumulando). "O clipe que entra entorta o que sai" precisa do próximo clipe antes do corte.
- [x] **Campo de warp do MilkDrop** → `shaders/shadertoy/milkdrop_arc` + knob `figure:` (`examples/me_diz_milkdrop.yaml`): o vórtice segue a maior figura; eco espelhado que troca a cada corte.
- [x] **Fractal 3D com o clipe como textura** → `u_video` do `kifs_acorde_arc.glsl` (`examples/me_diz_kifs_video.yaml`): projeção triplanar.

### 30. Mundos de fundo (atrás das figuras, com `mask: outside`)
- [x] **Nebulosa (kaliset)** → `shaders/shadertoy/nebulosa_arc.glsl` (`examples/me_diz_nebulosa.yaml`; escrita do zero a partir da fórmula de Kali).
- [x] **Fatiador** → `u_slice`/`u_tilt` do `kifs_acorde_arc.glsl` (`examples/me_diz_fatiador.yaml`).
- [x] **"Fases"** → `shaders/shadertoy/fases_arc.glsl` (`examples/me_diz_fases.yaml`): seis formas, uma nova a cada corte.
- [x] **Voo** → `core/video/flythrough.py` (`source: flythrough`, `examples/me_diz_voo.yaml`): pseudo-kleiniano; a câmera (numpy, o mesmo DE) anda um passo por compasso e se guia pelos corredores; outro galho a cada corte.
- [x] **Bolhas apolonianas** → `shaders/shadertoy/bolhas_arc.glsl` (`examples/me_diz_bolhas.yaml`): o kick infla, a melodia acende as cascas da sua classe de nota.
- [x] **Nebulabrot** → `core/video/nebulabrot.py` (`source: nebulabrot`, `examples/me_diz_nebulabrot.yaml`; compute shader): grave, médios e presença relativos nos três canais.
- [x] **Zoom profundo** → `core/video/deep_zoom.py` (`source: deep_zoom`, `examples/me_diz_mergulho.yaml`): perturbação (referência float64 na CPU, diferenças float32 na GPU, rebase de Zhuoran) até ~1e-13. Escolher o caminho para cair em marcos nas seções fica por fazer.
- [x] **Gray-Scott** → `shaders/shadertoy/reacao_arc` (`examples/me_diz_reacao.yaml`): quatro passos por quadro, semeado pelas bordas do quadro; o modo do acorde escolhe o regime.
- [x] **Melhorias no flame** → `weights:` (um knob por xform: `examples/me_diz_chama.yaml`) e `estimator:` (a estimativa de densidade do flam3, GPU: `examples/me_diz_chama_suave.yaml`).
- [~] **Desfoque de movimento por subquadros** → `subframes:`/`shutter:` em qualquer camada shadertoy (`examples/me_diz_desfoque.yaml`). Profundidade de campo fica por fazer.

Também desta rodada, fora da lista original:
- [x] **Figuras no cenário fractal** → `shaders/shadertoy/cenario_arc.glsl` (`examples/me_diz_cenario.yaml`): as
  figuras viram um recorte em pé dentro do pseudo-kleiniano, escondidas pelo que passa na frente e com a sombra
  do fractal. (A composição com profundidade real, via um modelo de profundidade, fica por fazer: pede um modelo
  novo e um job na GPU.)
- [x] **Nova** → `u_nova`/`u_bass` do `newton_acorde_arc.glsl` (`examples/me_diz_nova.yaml`).

### 31. Pós-efeitos musicais
- [x] **Mapa de deslocamento no tempo** → `core/video/time_map.py` (`source: time_map`, `examples/me_diz_tempo.yaml`; CPU): figuras, luminância ou ruído; `rgb: true` para o split no tempo.
- [x] **Bloom musical** → `shaders/shadertoy/bloom_arc` (`examples/me_diz_bloom.yaml`).
- [x] **Pixel sorting** → `core/video/pixel_sort.py` (`source: pixel_sort`, `examples/me_diz_pixelsort.yaml`; CPU): o envelope do órgão abre o limiar; a direção troca a cada corte.

Novos atos do elenco, pelo item 24:
- [x] `clock` → `core/video/cast.py` (`examples/me_diz_canto.yaml`): a figura congela entre as notas do seu instrumento.
- [x] `sing` → `core/video/cast.py` (`examples/me_diz_canto.yaml`): sobe e desce com a melodia.
- [x] `scope` → `core/video/cast.py` (`examples/me_diz_scope.yaml`): uma linha em volta do contorno, empurrada pelas ondas das notas que soam.
- [~] Reação-difusão dentro da figura → `reacao_arc` com `mask: inside` (`examples/me_diz_reacao_figuras.yaml`): cresce das linhas da própria figura; cada nota do órgão semeia de novo nas bordas (não num ponto sorteado dentro dela).

---

## Ordem sugerida

```
4 ferrofluid                 (impacto rápido, independente)
0 base carne → 1 mouths      (série do corpo, par com eyes)
            → 2 flay         (Esfolado)
9 slitscan                   (post-op barato, multiplica tudo o que já existe)
5 ink, 6 mud, 7 murmuration  (conforme a próxima música pedir)
3 hive, 8 strings

10 leitura do quadro → 11 drops   (vídeo como matéria: a gota primeiro)
                    → 12 neon_lines, 13 recolor, 14 disintegrate
                    → 15 relief, 16 pinscreen, 19 topo
4 + 10 → 17 ferrofluid pintado  (resultado rápido: o motor já existe)
18 ripples                      (independente; par natural da 11)
20 shockwave                    (independente; cartoon invertido + a onda da areia)

21 máscaras → 22 mask: → 23 cast (feitos) → 24 stutter primeiro

25–31 (pesquisa de out/2026): quase tudo feito, um render de cada em examples/me_diz_*.yaml.
Pendentes: moduladores em qualquer parâmetro · include de orbit traps · profundidade de campo ·
modelo de profundidade real · transições que veem o próximo clipe antes do corte (Droste inteiro,
modulação cruzada) · deep zoom guiado pelas seções.
```

A ordem cede à próxima música: se o clipe da vez for **Deserto de lama**,
`mud` passa na frente.
