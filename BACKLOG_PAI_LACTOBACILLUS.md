# Backlog: ideias a partir de Pai Lactobacillus

Ideias de Generators, FX e atos do elenco tiradas da obra de **Pai Lactobacillus** ("Visual Therapist", Bangkok): [Behance](https://www.behance.net/pailactobacillus), [YouTube](https://www.youtube.com/@Pailactobacillus). O material foi amostrado em 02/11/2026:
* os 12 projetos do Behance, com cerca de 350 imagens;
* 5 vídeos: *Visual Therapy* 14.2, 15, 16 e 17, de cerca de 1 h cada, e *EUCLID MOON*.

Este arquivo fica separado de [`BACKLOG_GENERATORS.md`](BACKLOG_GENERATORS.md) e segue as mesmas regras de [`docs/EFFECTS_GUIDELINES.md`](docs/EFFECTS_GUIDELINES.md): **o efeito é regido pela partitura, não só pelo volume**. Os nomes dos sinais (`voice:`, `chord:`, `groove:`, `hits:`, `before:`, `adsr:`, `bar:`, `cut:`, `figure:`, `grid`) são os de `_knob` em [`core/video/layers.py`](core/video/layers.py).

Da obra tiramos o motivo visual; o que a música faz com ele é nosso. Não se copia peça nenhuma, nem a fonte de glifos: desenhamos as nossas.

Status: `[ ]` a fazer · `[~]` em andamento · `[x]` feito

---

## O que tem na obra

| Série | O que se vê |
|---|---|
| *Visual Therapy* 11–14 e a de 2026 (Behance), vídeos 14.2–17 (YouTube) | Op-art preto e branco: xadrez, listras, bolinhas, zigue-zague, anéis concêntricos, quadrados aninhados, meandro, ruído de QR code. Por cima, um único acento: o gradiente arco-íris iridescente, como papel holográfico.<br>A simetria é sempre espelhada: em 4 ou 6 nos túneis, bilateral nos pôsteres. Os pôsteres são verticais (9:16), com faixas de glifos geométricos nas bordas, marcas de registro e QR codes. |
| Vídeos *Visual Therapy* | Uma hora de voo contínuo em C4D/After Effects:<br>• corredores retangulares de faixas arco-íris ([VT17 2:00](https://www.youtube.com/watch?v=cBB-uREiqqI&t=120));<br>• túnel caleidoscópico hexagonal ([VT17 15:00](https://www.youtube.com/watch?v=cBB-uREiqqI&t=900));<br>• reator de anéis giratórios ([VT16 23:20](https://www.youtube.com/watch?v=sPzZ8qeEKqs&t=1400));<br>• enxame de cubos com faces de QR ([VT15 3:20](https://www.youtube.com/watch?v=vZTaaj7Bz54&t=200));<br>• esferas de op-art ligadas por bastões arco-íris ([VT14.2 6:40](https://www.youtube.com/watch?v=a0bYxayYdR4&t=400)).<br>**Nada disso segue música:** a câmera anda em velocidade constante. É exatamente o que falta e o que o ARC faz. |
| [BEATiTUDE *Parallel Universes*](https://www.behance.net/gallery/247964007/BEATiTUDE-Parallel-Universes) ([parte 2](https://www.behance.net/gallery/247966971/BEATiTUDE-Parallel-Universes)) | Capas de faixas (SoundCloud), cada faixa um mundo 3D: jardim-templo com esferas zebradas, lajes de vidro que refratam arco-íris, ornamentos de placa de circuito, cânion laranja com agulhas de cristal, céu com bolhas.<br>Os mesmos objetos aparecem em universos diferentes. |
| ATLANTIS Festival 2023 ([jun](https://www.behance.net/gallery/174504001/ATLANTIS-Festival-Thailand-June-2023), [jul](https://www.behance.net/gallery/177603221/ATLANTIS-Festival-Thailand-July-2023), [ago](https://www.behance.net/gallery/179110901/ATLANTIS-Festival-Thailand-August-2023), [set](https://www.behance.net/gallery/179145855/ATLANTIS-Festival-Thailand-September-2023)) | Key visual de máscara ou criatura ornamental, bilateral, com volutas em chama e olhos.<br>É sempre em duotom neon sobre preto, um par por edição: vermelho com ciano, magenta com violeta, azul com verde-água.<br>O desenho é recortado num palco de LED em pedaços (asas, cabeceira, cabine), com lasers. |
| [*Painting with Sound*](https://www.behance.net/gallery/172942885/Painting-with-Sound) (Genelec, BACC) | Sala imersiva com projeção nas quatro paredes e painéis de pé, cada um diante de uma caixa de som.<br>Uma performer (drag) em figurino inflável rosa, com hexágonos projetados sobre o corpo.<br>Fluxos de linhas paralelas como papel marmorizado. |
| [*EUCLID MOON*](https://www.youtube.com/watch?v=L4YXUdqd0sY) | Ornamento art déco dourado e simétrico, com olho no triângulo. A câmera mergulha num labirinto circular de meandros ([0:13](https://www.youtube.com/watch?v=L4YXUdqd0sY&t=13)). |

### A regra desta coleção

**Preto e branco é o ritmo; o arco-íris é a harmonia.**
* O op-art (padrões, polaridade, giros, passos) obedece à bateria: `groove:`, `hits:`, `before:`.
* O acento iridescente obedece ao acorde: o matiz vem da fundamental, a largura da faixa vem de `chord: tension`, e quantas faixas aparecem vem de `chord: size`.

**A simetria é o compasso.** A ordem do espelho sai dos tempos do compasso (`grid.bar_beats`): 4/4 dá 4 ou 8, 3/4 e 6/8 dão 6, 5/4 dá 5 ou 10. Numa música que muda de compasso, como deserto de lama (5/4 com trechos em 6/4), o caleidoscópio muda de ordem junto.

---

## Resumo e encaixe no catálogo (`core/catalog.py`)

| # | Status | Key no catálogo | Categoria | Seam / tecnologia | Sinais principais |
|---|---|---|---|---|---|
| 0 | `[x]` | `opart.glsl` (include) | — | Biblioteca GLSL compartilhada | — |
| 1 | `[ ]` | `polarity_flip` | `Colour & light` (FX) | Post-op numpy + GPU | `hits:`, `groove:` |
| 2 | `[x]` | `shadertoy:opart_corridor_arc` | `Patterns & tunnels` | `.glsl` corredor espelhado | `grid`, `groove:`, `hits:`, `chord:` |
| 3 | `[x]` | `shadertoy:ring_maze_arc` | `Patterns & tunnels` | `.glsl` 3D, mergulho | `progress:`, `chord: fifths`, `before:`, `hits:` |
| 4 | `[x]` | `shadertoy:iris_reactor_arc` | `Patterns & tunnels` | `.glsl` 2D polar | `count:` e `since:` por peça, stems, `struck:` |
| 5 | `[x]` | `shadertoy:chord_molecule_arc` | `Organic & particles` | `.glsl` esferas + cilindros | `struck:`, `chord:`, `hits:` |
| 6 | `[x]` | `voxel_glyph` | `Stage` | Layer GPU (base do `cubes`) | `chord:`, `before:`, `groove:` |
| 7 | `[x]` | `glyph_ticker` | `Stage` | Layer numpy, com alfa | `grid`, `chord:`, `hits:` |
| 8 | `[x]` | `shadertoy:opart_room_arc` | `Patterns & tunnels` | `.glsl` sala + anel torcido | `bar:`, `hits:`, `count:`, `struck:`, stems |
| 9 | `[x]` | `shadertoy:ornament_mask_arc` | `Faces` | `.glsl` com um buffer (volutas) | `adsr:`, `voice:`, `cut:`, `hits:` |
| 10 | `[x]` | `shadertoy:led_stage_arc` | `Stage` | `.glsl` (`takes_input=True`) | `groove:`, `since:`, `bar:`, `struck:`, stems |
| 11 | `[x]` | `shadertoy:stem_totems_arc` | `Stage` | `.glsl`, uma tela por stem | stems (`level`, `flux`), `bar:` |
| 12 | `[ ]` | ato `project` do `cast` | `Figures` | Ato do elenco (máscaras SAM2) | `figure:`, `hits:`, `chord:` |
| 13 | `[x]` | `shadertoy:comb_marbling_arc` | `Organic & particles` | Multipass `.glsl` (`takes_input=True`) | `since:` por peça, `tune:`, `struck:`, `bar:` |

**Ordem sugerida:**
1. 0 e 1: são baratos e servem a tudo.
2. 3 e 2: a ideia harmônica mais forte e a cara da obra.
3. 7: útil já nos cortes 9:16 para o TikTok.
4. 5, 4 e 11.
5. O resto.

---

## 0. [x] `opart.glsl`: o vocabulário de padrões
* **Feito:** [`shaders/lib/opart.glsl`](shaders/lib/opart.glsl), com os 9 padrões, `foil` e `mirror`; `#include "opart.glsl"` é resolvido em `core/shadertoy.py` (vale no render e no Live). O mapa trilha → padrão do kit fica em cada shader. O espelho numpy fica para quando uma camada que não é shader precisar dele.
* **Seam:** um include GLSL lido pelos shaders da coleção, como um `#include` resolvido pelo carregador de shaders. Quem não lê shader usa o espelho numpy dele, para a referência CPU.
* **Conceito:** Uma função `opart(id, uv, phase)` com os padrões da obra:
  0. xadrez;
  1. listras;
  2. bolinhas;
  3. zigue-zague;
  4. anéis concêntricos;
  5. quadrados aninhados;
  6. meandro (grega);
  7. ruído de QR (blocos de 1 bit com os três "olhos" nos cantos);
  8. hexágonos aninhados.

  Além dela:
  * `foil(x, hue, spread)`, o arco-íris iridescente: uma rampa de espectro que dá a volta com brilho especular, como filme fino;
  * `mirror(uv, n)`, a dobra em n.
* **O kit de texturas:** cada peça da bateria tem o seu padrão, como um kit tem os seus timbres. Um mapa no YAML liga trilha e padrão (`kick: rings`, `snare: checker`, `hat: dots`, `tom: zigzag`). Os itens 2, 4, 6 e 8 leem esse mapa para decidir *que* padrão aparece onde e quando.

---

## 1. [ ] `polarity_flip`: o estrobo do op-art
* **Categoria:** `Colour & light` (FX: post-op numpy + GPU)
* **Referência:** o pulso da obra inteira. O op-art "vibra" quando o preto vira branco no mesmo lugar.
* **Conceito:** Inverte a luminância da imagem de baixo e preserva o matiz. O preto e o branco trocam de lugar, mas o arco-íris continua arco-íris. Fica em qualquer pilha, sobre qualquer gerador, e ganha força com padrões de alto contraste.

| Papel musical | Gesto |
|---|---|
| `hits: {track: snare}` | A troca de polaridade no contratempo: o quadro inteiro "pisca" para o negativo e volta. |
| `groove: {track: hat, division: 16}` | Em vez do quadro todo, inverte faixas: o quadro dividido em 16 colunas (ou anéis, com `shape: rings`), cada uma invertida quando o seu passo tem golpe. |
| `mask` | Só dentro ou só fora das figuras: as pessoas no negativo e o fundo no positivo. |

---

## 2. [x] `opart_corridor_arc`: o corredor que anda no tempo
* **Feito:** [`shaders/shadertoy/opart_corridor_arc.glsl`](shaders/shadertoy/opart_corridor_arc.glsl), cena `examples/me_diz_opart_corridor.yaml`. O chão tem três pistas (bumbo, caixa, chimbal). A esquina vem a cada `u_corner` compassos (a partir de `u_corner_at`), não de `cut: count`: assim ela já aparece ao longe e funciona em cena sem clipes. Sinal novo: `{bar: {steady: true}}`, a posição contínua na música em compassos.
* **Categoria:** `Patterns & tunnels` (`.glsl`)
* **Referência:** os corredores de [VT17 2:00](https://www.youtube.com/watch?v=cBB-uREiqqI&t=120) e o túnel hexagonal de [15:00](https://www.youtube.com/watch?v=cBB-uREiqqI&t=900).
* **Conceito:** Um voo sem fim por um corredor retangular espelhado. As paredes são de faixas arco-íris com painéis de op-art, o chão é de xadrez, e há molduras (portais) a intervalos regulares. A diferença para o original é que **a distância entre portais é um tempo**: a câmera passa um portal por batida e uma sala por compasso. O corredor é a grade da música vista em perspectiva.
* **Difere de:**
  * `tunel_arc`: mandelbulbs, sem grade;
  * `kaleidoscope_arc`: anéis de luz no kick, túnel redondo.

| Papel musical | Gesto |
|---|---|
| `grid` | Velocidade travada no andamento: portal a cada tempo, portal maior e mais claro no tempo 1. A seção transversal tem a ordem do compasso (quadrada em 4/4, hexagonal em 3/4 e 6/8). |
| `groove: {track: drums, division: 16}` | **O chão é um sequenciador:** cada sala tem 16 lajes, acesas segundo os bits da levada do compasso. A levada fica escrita no chão e passa por baixo da câmera. |
| `hits: {track: snare}` | Paredes trocam de polaridade (item 1 embutido). |
| `chord:` (`root`, `tension`, `size`) | Matiz e fase das faixas arco-íris; a tensão aperta as faixas, até dar moiré. |
| `cut: count` | Na troca de seção a câmera dobra 90° numa esquina e entra num corredor de outra textura do kit. |

---

## 3. [x] `ring_maze_arc`: o labirinto que se abre na cadência
→ [`shaders/shadertoy/ring_maze_arc.glsl`](shaders/shadertoy/ring_maze_arc.glsl), [`examples/me_diz_ring_maze.yaml`](examples/me_diz_ring_maze.yaml). Knobs novos em [`core/video/layers.py`](core/video/layers.py): `chord: {part: fifths}`, a opção `ahead:` e `progress:`. Evento novo de partitura: `events: root_changes`.
* **Categoria:** `Patterns & tunnels` (`.glsl` 3D por raymarching)
* **Referência:** o labirinto circular dourado de [*EUCLID MOON*](https://www.youtube.com/watch?v=L4YXUdqd0sY&t=13), onde a câmera mergulha no labirinto.
* **Conceito:** Um mergulho sem fim em labirintos de ouro. Cada labirinto tem paredes concêntricas em volta de um olho, uma porta em cada parede. Entre elas ficam canais escuros com meandro (grega), e raios de bloqueio fecham uma câmara em volta de cada porta. **Na pupila do olho está o labirinto seguinte**, e na pupila dele o próximo.
  * **A viagem:** a câmera atravessa um labirinto a cada volta à tônica e pousa no seguinte no instante do acorde, por mais longe que uma volta caia da outra.
  * **A distância harmônica** entre o acorde e a tônica, contada na roda das quintas, gira as paredes umas contra as outras, as de dentro mais:
    * Na tônica, todas as portas se alinham e um caminho reto vai da borda ao olho.
    * A uma quinta (dominante ou subdominante), o caminho ainda serpenteia até perto do olho e para dois anéis antes.
    * A duas quintas, para no meio. A cinco ou seis, para logo na borda.

  Em volta de cada labirinto, um mostrador é a roda das quintas: a tônica fica na entrada e uma conta marca o acorde. O resultado: **tensão e repouso harmônicos vistos como um labirinto que se tranca e se resolve, e cada resolução leva um labirinto mais fundo.**

| Papel musical | Gesto |
|---|---|
| `progress:` nas chegadas à tônica, com `events: root_changes` e `ease:` (`u_travel`) | A câmera mergulha um labirinto por volta à tônica e desacelera para pousar no próximo exatamente no acorde. `root_changes` faz com que Mi:m7 → Mi:m6 não conte como chegada. |
| `chord: {part: fifths, glide, ahead}` (`u_fifths`) | A distância até a tônica (−6..5; o tom vem do `key.lab` ou de `key:`) gira as paredes. Com `ahead:`, elas começam a girar antes de o acorde soar. |
| `before:` na chegada da tônica (`u_light`) | Uma luz corre pelo caminho do labirinto à frente (o da pupila, onde a câmera vai pousar), até onde ele estiver aberto, e chega ao olho exatamente no acorde. Numa porta fechada, ela para e brilha contra a parede. |
| `hits:` na chegada da tônica (`u_arrive`) | O caminho e o olho do labirinto onde a câmera acabou de pousar se acendem. |
| `hits: {track: kick}` (`u_kick`) | As íris piscam; um anel de luz sai de cada olho para fora. |
| `chord: tension` (`u_tension`) | Os meandros ficam mais finos e mais densos. |
| `harmony:` (`u_hue`) | A cor dos meandros, das íris e da conta. |

A primeira versão era 2D, vista de cima e parada, girando só um pouco por compasso. Contrariava a própria referência e a regra desta coleção: a câmera tem que viajar, no tempo da música.

---

## 4. [x] `iris_reactor_arc`: a íris de catraca
* **Feito:** [`shaders/shadertoy/iris_reactor_arc.glsl`](shaders/shadertoy/iris_reactor_arc.glsl), cena `examples/uni_iris_reactor.yaml` (Uni). A pupila segue o stem do baixo, e não `subbands.bass`; os arcos vêm do acorde (`struck:`), com o comprimento pelo volume do violão, porque Uni não tem MIDI de acordes. A mais: a voz no aro da pupila, o crash em negativo e o campo de fora colorido na direção das notas. Opção nova: `{count: ..., per: song}`, os golpes desde o começo da música.
* **Categoria:** `Patterns & tunnels` (`.glsl` 2D polar, bom em 9:16)
* **Referência:** os pôsteres verticais de [*Visual Therapy* (2026)](https://www.behance.net/gallery/247968841/Visual-Therapy) e o reator de [VT16 23:20](https://www.youtube.com/watch?v=sPzZ8qeEKqs&t=1400). São anéis de dentes de engrenagem, blocos de QR em coordenadas polares, arcos arco-íris e uma pupila no centro.
* **Conceito:** Cada anel é uma peça da bateria e gira **um dente por golpe**, como catraca, nunca deslizando:
  * kick: anel de fora, dentes largos;
  * caixa: anel do meio;
  * chimbal: anel de dentro, dentes finos.

  Depois de um compasso, o desenho dos anéis é a soma dos golpes. Os arcos arco-íris marcam as notas do acorde, nos ângulos da roda das quintas.
* **Difere de:** `orbiters` e `orrery_arc`. Lá as engrenagens são de latão, giram continuamente e seguem a fase do compasso; aqui são planas, de op-art, e andam aos saltos com os golpes.

| Papel musical | Gesto |
|---|---|
| `hits:` por trilha (`kick`, `snare`, `hat`) | Cada golpe avança o seu anel um dente, com um tranco curto (a mola da catraca). |
| `subbands.bass` (com `relative:`) | A pupila dilata e contrai. |
| `voice:` (k = 0..3) | Um arco arco-íris por nota soando, no ângulo da sua classe na roda das quintas; o nível dá o comprimento. |
| `bar:` | O padrão do kit troca de anel a cada compasso (de xadrez para QR, para meandro...). |

---

## 5. [x] `chord_molecule_arc`: a molécula do acorde
* **Feito:** [`shaders/shadertoy/chord_molecule_arc.glsl`](shaders/shadertoy/chord_molecule_arc.glsl), cena `examples/me_diz_chord_molecule.yaml`. Os átomos vêm de um sinal novo, `struck:` (o último acorde tocado e os anteriores, com `ago:`), e não de `voice:`: com `voice:` as notas trocam de lugar quando uma entra ou sai, e não há histórico. O comprimento do bastão é a raiz dos semitons, a única medida em que os seis intervalos de uma tétrade cabem juntos no espaço. A câmera dá uma volta a cada 4 compassos (`u_lap`): uma por compasso passava rápido demais.
* **Categoria:** `Organic & particles` (`.glsl`, esferas e cilindros analíticos)
* **Referência:** as esferas de op-art ligadas por bastões arco-íris de [VT14.2 6:40](https://www.youtube.com/watch?v=a0bYxayYdR4&t=400) e de [*Visual Therapy 14*](https://www.behance.net/gallery/214117419/Visual-Therapy-14).
* **Conceito:** Cada nota que soa é um átomo: uma esfera com o padrão da sua classe de nota. As notas tocando juntas se ligam por bastões, e **cada bastão é um intervalo**:
  * a cor do bastão é a classe do intervalo, das consonâncias às dissonâncias (a terça de um jeito, o trítono de outro);
  * o comprimento é o tamanho do intervalo em semitons.

  Uma tríade é um triângulo e uma tétrade é um tetraedro. Na troca de acorde, as ligações se partem e se refazem. As moléculas dos acordes anteriores ficam ao fundo, à deriva, como um histórico.
* **Difere de:** `marbles_arc`. Lá são bolas num anel, uma por classe de nota, de vidro e cromo. Aqui o que importa é a estrutura entre as notas.

| Papel musical | Gesto |
|---|---|
| `voice:` (k = 0..3, `pitch` e `level`) | Os átomos: a classe da nota escolhe o padrão, a oitava escolhe o tamanho, e o nível acende o átomo e o deixa entrar ou sair. |
| `chord:` (`size`, `tension`) | A forma da molécula e o quanto ela treme: acorde tenso, ligações vibrando. |
| `hits: {track: kick}` | Um pulso de luz corre por todos os bastões a partir da fundamental. |
| `bar:` | A câmera dá uma volta em torno da molécula por compasso. |

---

## 6. [x] `voxel_glyph`: o enxame que escreve o acorde
* **Feito:** [`shaders/shadertoy/voxel_glyph_arc/`](shaders/shadertoy/voxel_glyph_arc/), cena `examples/uni_voxel_glyph.yaml` (Uni). É um shader próprio, não um modo do `cubes`. São 360 cubos; o nome sai na escrita brasileira (`D7M`, `C#m`), com a letra grande e o resto menor à direita. A palavra se desfaz pouco antes do acorde seguinte, e não no compasso seguinte, para ficar mais tempo legível. Além do plano: caixa gira os cubos, voz é uma faixa de cor na altura da nota, baixo e órgão acendem a parede de pixels do fundo, violão acende os cubos soltos. Sinal novo: `struck` com `ago: -1`, o acorde que vem.
* **Categoria:** `Stage` (Layer GPU; pode nascer como modo do [`cubes`](core/video/layers.py), que já desenha cubos na GPU com MSAA)
* **Referência:** os enxames de cubos com faces de QR e quadrados aninhados de [VT15 3:20](https://www.youtube.com/watch?v=vZTaaj7Bz54&t=200) e dos pôsteres de 2026.
* **Conceito:** Centenas de cubos com faces de op-art flutuam soltos e, a cada troca de acorde, **se juntam para escrever o nome do acorde** (`E`, `A`, `Dmaj7`, `B7`) numa fonte de glifos geométricos nossa, a mesma do item 7. A partitura sabe o próximo acorde antes de ele chegar, então a montagem começa antes e fecha exatamente na troca. No primeiro tempo do compasso seguinte, a palavra explode de novo em enxame.

| Papel musical | Gesto |
|---|---|
| `chord:` (a partitura do SheetSage2) | A palavra que o enxame escreve. |
| `before:` na troca de acorde | Os cubos voam para a forma durante a janela antes da troca e pousam nela. |
| `groove: {track: drums}` | Enquanto a palavra está montada, os cubos de cada coluna saltam conforme os passos da levada. |
| `hits: {track: crash}` | Explosão e recomeço. |
| `chord: root` | O matiz do arco-íris nas faces. |

---

## 7. [x] `glyph_ticker`: faixas de glifos e marcas de registro
* **Feito:** [`core/video/glyph_ticker.py`](core/video/glyph_ticker.py) (`source: glyph_ticker`), cena `examples/uni_glyph_ticker.yaml` (Uni, sobre as quatro capas). Coluna do texto (um glifo por tempo, em negativo onde há caixa, linha a cada compasso), coluna dos acordes, o acorde de agora em tamanho grande e arco-íris, compasso e tempo no alto, marcas de registro que fecham no bumbo. Além do plano: as sequências `0101` são a levada de verdade, uma linha por peça. O QR é lido por qualquer leitor. A seção não entrou.
* **Categoria:** `Stage` (Layer numpy com alfa, sobreposição)
* **Referência:** as bordas dos pôsteres de *Visual Therapy 14* e de 2026: colunas de letras geométricas, marcas de corte, QR codes, sequências `0101`.
* **Conceito:** Moldura tipográfica para vídeos verticais. Faixas nas bordas rolam **um glifo por tempo** e quebram a linha no compasso. O texto vem da música:
  * o acorde que soa;
  * o compasso e o tempo (`12.3`);
  * a seção;
  * o título da música.

  Nos cantos ficam marcas de registro. Os QR codes são **de verdade**: codificam o título, ou o link, e podem ser lidos. A fonte é de glifos 5×5 desenhados por nós, inspirados na lógica geométrica da obra, não na fonte que ela usa.

| Papel musical | Gesto |
|---|---|
| `grid` | Um glifo novo por tempo; linha nova por compasso. |
| `chord:` | O nome do acorde entra destacado em arco-íris quando muda. |
| `hits: {track: snare}` | O glifo do tempo vira (troca de polaridade). |
| `cut: count` | Nos cortes de clipe, as faixas trocam de lado. |

---

## 8. [x] `opart_room_arc`: a sala de xadrez com o toro torcido
* **Feito:** [`shaders/shadertoy/opart_room_arc.glsl`](shaders/shadertoy/opart_room_arc.glsl), cena `examples/uni_opart_room.yaml` (Uni). O anel tem seção quadrada, para a torção se ver na forma e não só no desenho, e um fecho, onde uma ponta gira contra a outra. A câmera não fica parada: balança devagar.
* **Categoria:** `Patterns & tunnels` (`.glsl`, sala vista por dentro e um toro SDF)
* **Referência:** [*Visual Therapy 11*](https://www.behance.net/gallery/179181853/Visual-Therapy-11), [12](https://www.behance.net/gallery/179182583/Visual-Therapy-12) e [13](https://www.behance.net/gallery/179183373/Visual-Therapy-13). São salas de xadrez em perspectiva com um toro de listras zebradas torcido no meio, tubos de neon em triângulo, ladrilhos hexagonais e malhas de fio branco.
* **Conceito:** A câmera fica parada numa sala de op-art. No meio, um toro que se **torce uma volta a mais a cada compasso** e se desfaz no fim da frase. Os tubos de neon são as vozes.

| Papel musical | Gesto |
|---|---|
| `bar: {step: 1, morph: 0.4}` | Mais uma torção por compasso; na frase seguinte, volta a zero. |
| `hits: {track: snare}` | As paredes trocam de polaridade; o xadrez "pula". |
| `hits: {track: kick}` | A sala respira: a perspectiva abre e fecha num golpe de FOV. |
| `voice:` | Um triângulo de neon por nota; a altura da nota dá o tamanho, e o arco-íris do tubo vem do acorde. |

---

## 9. [x] `ornament_mask_arc`: a máscara ornamental em duotom
* **Feito:** [`shaders/shadertoy/ornament_mask_arc/`](shaders/shadertoy/ornament_mask_arc/), cena `examples/uni_ornament_mask.yaml` (Uni). Ficou um shader, e não uma layer. Cada instrumento tem a sua parte da máscara, e não só a voz; o par de cores segue o acorde, e o que troca a cada 4 compassos é o desenho.
* **Categoria:** `Faces` (Layer GPU: volutas em SDF espelhadas; os olhos podem reaproveitar o [`eyes`](core/video/layers.py))
* **Referência:** os key visuals do ATLANTIS e da série BOYONIC. São criaturas e máscaras bilaterais de volutas em chama, com olhos, num duotom neon sobre preto.
* **Conceito:** Uma máscara procedural espelhada: volutas que crescem de um eixo central e se enrolam em espirais, e olhos. A paleta é sempre de **duas cores**, e o par muda por seção, como mudava por edição do festival.

| Papel musical | Gesto |
|---|---|
| `adsr: {track: pad}` (ou a voz que sustenta) | As volutas crescem no ataque, se mantêm no sustain e recolhem no release. |
| `voice:` (`pitch`) | Quanto as volutas se enrolam: nota aguda, espiral fechada. |
| `cut: count` | O par de cores troca a cada seção (vermelho e ciano, magenta e violeta, azul e verde-água). |
| `hits: {track: snare}` | O contorno pisca; os olhos se abrem com `before:` no kick. |

---

## 10. [x] `led_stage_arc`: o palco de LED em pedaços
* **Feito:** [`shaders/shadertoy/led_stage_arc.glsl`](shaders/shadertoy/led_stage_arc.glsl), cena `examples/uni_led_stage.yaml` (Uni). Cada passo é um par de telas espelhadas, em ordem da cabine ao teto. Sem clipe, as telas passam um desenho próprio que muda a cada 4 compassos. A câmera troca a cada 2 compassos (`u_cut`), não a cada um.
* **Categoria:** `Stage` (`.glsl`, `takes_input=True`)
* **Referência:** as fotos de palco do ATLANTIS na Spaceplus Bangkok. Um único desenho é recortado em dezenas de painéis de LED (asas, cabeceira, frente da cabine, torres), com fumaça e lasers.
* **Conceito:** A camada de baixo é projetada num palco de clube feito de painéis de LED soltos em perspectiva, com vãos escuros entre eles, grade de pixels aparente e público em silhueta. **Cada painel é um passo da levada:** o palco faz a perseguição de luz que um operador faria.
* **Difere de:** `sphere_stage_arc` (a cúpula numa cidade: um painel só, sem coreografia).

| Papel musical | Gesto |
|---|---|
| `u_video` | O que os painéis mostram (ou uma cópia espelhada por painel). |
| `groove: {track: drums, division: 16}` | Os 16 painéis acendem e apagam segundo os passos da levada. |
| `hits: {track: kick}` | Leque de lasers e um clarão na fumaça. |
| `bar:` | O ponto de vista do "fotógrafo" muda a cada compasso (frente, lateral, de baixo). |
| `chord:` | A cor da fumaça e dos lasers. |

---

## 11. [x] `stem_totems_arc`: a galeria de totens
* **Feito:** [`shaders/shadertoy/stem_totems_arc.glsl`](shaders/shadertoy/stem_totems_arc.glsl), cena `examples/uni_stem_totems.yaml` (Uni). Ficou um shader, e não uma layer: o nível de cada stem entra por um knob, e o desenho só anda enquanto ele toca (`rate:`). Depois da visita, uma tela por compasso, a câmera mostra todas por dois compassos, para o arranjo aparecer inteiro.
* **Categoria:** `Stage` (Layer GPU)
* **Referência:** [*Painting with Sound*](https://www.behance.net/gallery/172942885/Painting-with-Sound), com painéis de pé numa sala escura, cada um diante de uma caixa de som.
* **Conceito:** Uma galeria com um totem por stem: bateria, baixo, voz, guitarra, piano e outros. São os seis que o passo 1 do pipeline do cosseno já separa. Cada totem mostra o seu padrão do kit, e o padrão anda **só com o seu stem**. Diante de cada totem há uma caixa cujo cone bombeia. Um totem cujo stem está em silêncio fica apagado, então **o arranjo fica visível**: dá para ver quem entra e quem sai.

| Papel musical | Gesto |
|---|---|
| stems (`level`, `flux`, por `audio: stems/<x>.wav`) | O brilho e o movimento de cada totem; o cone da caixa segue o nível. |
| `bar:` | A câmera desliza um totem por compasso ao longo da galeria. |
| `chord:` | O arco-íris de todos os totens ao mesmo tempo: a harmonia é o que eles têm em comum. |

---

## 12. [ ] ato `project` do `cast`: projeção mapeada no corpo
* **Categoria:** `Figures` (Ato do elenco em [`core/video/cast.py`](core/video/cast.py), que hoje tem `punch`, `glow`, `rings`, `wake`, `scope`...)
* **Referência:** a performer de *Painting with Sound*, com hexágonos de op-art projetados sobre o figurino.
* **Conceito:** Um padrão do kit "projetado" sobre a figura escolhida, como num mapping:
  * a transformada de distância da máscara faz de altura falsa;
  * o gradiente dela deforma o padrão, que parece abraçar um corpo em 3D;
  * a mesma altura dá um sombreado leve.

  Fora da figura, nada muda.

| Papel musical | Gesto |
|---|---|
| `who:` / `figure:` | Quem recebe a projeção. |
| `hits:` | Troca de padrão no golpe (kick: anéis, caixa: xadrez...). |
| `adsr:` | A escala do padrão respira com a nota. |
| `chord:` | O acento arco-íris sobre o preto e branco. |

---

## 13. [x] `comb_marbling_arc`: marmorizado de pente
* **Feito:** [`shaders/shadertoy/comb_marbling_arc/`](shaders/shadertoy/comb_marbling_arc/), cena `examples/uni_comb_marbling.yaml` (Uni). Não guarda o campo deformado, e sim a lista de golpes: cada pixel desfaz um por um de forma exata, então as linhas não borram. As linhas correm (a tinta nasce no meio, com a cor da nota cantada), para a imagem não ficar parada entre os golpes. A direção vem de um ponteiro que dá uma volta a cada 4 compassos, e não do passo da levada: em Uni a caixa cai sempre no mesmo passo e o pente iria sempre para o mesmo lado. A bandeja é penteada de volta a cada `u_clear` compassos (4), não por `cut:`: com 8, as linhas ficavam finas demais e viravam cinza.
* **Categoria:** `Organic & particles` (Multipass `.glsl`, `buffer_a` guarda o campo deformado; `takes_input=True`)
* **Referência:** as projeções de *Painting with Sound*: fluxos de linhas paralelas pretas, brancas e arco-íris, como papel marmorizado.
* **Conceito:** Um campo de linhas paralelas (curvas de nível). Cada golpe passa **um pente** pelo campo, e a deformação **fica**, como no marmorizado de verdade: o desenho é a soma da música até ali. Com `u_video`, o clipe é marmorizado em vez das linhas.
* **Difere de:** `domain_warp_arc`. Lá é ruído contínuo derretendo o clipe; aqui são traços discretos e permanentes, um por golpe.

| Papel musical | Gesto |
|---|---|
| `hits: {track: snare}` | Uma passada de pente atravessa o quadro. |
| `groove: {track: hat, division: 16}` | A direção de cada passada (o passo da levada escolhe o ângulo). |
| `hits: {track: kick}` | Uma gota no centro, que empurra as linhas em anel. |
| `chord:` (`root`, `size`) | Quantas linhas são arco-íris e com que matiz; o resto é preto e branco. |
| `cut: count` | Na troca de seção, o campo é penteado de volta para linhas retas. |

---

## Extensões do que já existe
* **[`marbles_arc`](shaders/shadertoy/marbles_arc.glsl):** um terceiro material, **zebra**, com listras pretas e brancas que giram com a bola, ao lado do vidro e do cromo. E lajes de vidro que refratam arco-íris, como nas capas de BEATiTUDE.
* **[`cubes`](core/video/layers.py):** faces procedurais do `opart.glsl` (QR, quadrados aninhados) em vez de clipe. É a base do item 6.
* **[`octagrams_arc`](shaders/shadertoy/octagrams_arc.glsl) e [`kaleidoscope_arc`](shaders/shadertoy/kaleidoscope_arc.glsl):** textura de op-art nas formas e ordem de simetria tirada do compasso (`grid.bar_beats`).
* **`pixel_sort`:** opção de rampa arco-íris nas colunas ordenadas, como no glitch de *Visual Therapy 12*.
* **Cenas por seção ("universos paralelos"):** a ideia de BEATiTUDE, com os mesmos objetos num mundo diferente por faixa, já cabe nos blocos `bars:` da timeline. Basta um exemplo em `examples/` que troque o fundo (`cenario_arc`, `bolhas_arc`, `fases_arc`) por seção e mantenha as figuras e o kit de texturas.
