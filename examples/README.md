# Exemplos — cenas prontas do ARC

Cada `.yaml` é uma cena completa; o `.md` ao lado traz o comando CLI e o
passo a passo pra replicar na GUI (`arc_studio.py`).

| Cena | O que faz |
|------|-----------|
| [`deserto_kick_reverse`](deserto_kick_reverse.md) | Clipe por compasso (5/4), bumbo inverte o playback + gravity warp |
| [`enxame_clips_handover`](enxame_clips_handover.md) | Bumbo troca clipes até a caixa gravada entrar e assumir (`until`/`exclude`) |
| [`enxame_cells`](enxame_cells.md) | Células 8-bit sobre os clipes; harmonia pinta, caixa dispara mitose |
| [`enxame_julia_solo`](enxame_julia_solo.md) | Julia 8-bit navegando a cardioide; kick = zoom, caixa = inversão |
| [`enxame_voo`](enxame_voo.md) | Voo infinito por corredor fractal 3D (GPU); kick = surto de velocidade |
| [`enxame_cubos`](enxame_cubos.md) | Palco 3D (GPU): clipes reativos nas faces de cubos que a câmera atravessa; kick inverte/avança |
| [`enxame_orbiters`](enxame_orbiters.md) | Mandala de órbitas aninhadas e satélites; centroid/flux guiam raios |
| [`enxame_particles`](enxame_particles.md) | Partículas em órbita; batidas de caixa disparam jatos de faíscas nos vértices |
| [`enxame_feedback`](enxame_feedback.md) | Túnel psicodélico de feedback com zoom reativo a bumbo e rotação espectral |
| [`enxame_echoes`](enxame_echoes.md) | Ecos de vídeo dinâmicos com redução progressiva de escala (Doppler) e hue shift |

## Cenas com as figuras do vídeo (máscaras SAM2)

Estas cenas precisam da trilha de máscaras do render base. O comando de três
passos está no cabeçalho de cada `.yaml`: render só com os clipes, depois
`segment_video.py`, depois a cena com `--masks`. Os atos estão descritos em
`core/video/cast.py` e em `docs/EFFECTS_BACKLOG.md` (família 21–24).

| Cena | O que faz |
|------|-----------|
| `esfolado_world_melts` | `mask: outside`: atrás das figuras o papel vira o túnel de octagramas; só elas levam a aberração da caixa |
| `esfolado_cast` | Elenco: bumbo = salto, caixa = tranco, chimbal = halo, baixo tinge o fundo |
| `esfolado_melodia` | Melodia no corpo: `echo` (fantasmas enquanto a nota soa) e `rings` (sonar no contorno) |
| `esfolado_colagem` | `carry`: as figuras atravessam o corte como adesivo até a próxima batida |
| `esfolado_completo` | Tudo junto: túnel de octagramas fora, aberração dentro, sete papéis |
| `esfolado_rastro` | `wake`: rastro temporal ligado pela nota (`hold: note`) e pelo compasso (`hold: bar`) |
| `esfolado_rastro_longo` | O mesmo com rastro 4× mais longo e carimbado a cada semicolcheia (`every: 1/16`) |
| `esfolado_rastro_deriva` | O longo com o rastro derivando numa direção nova a cada clipe (`shift`) |
| `carrossel_completo` | Os efeitos do `esfolado_completo` orquestrados numa valsa (3/4), clipe a cada 2 compassos |
| `carrossel_retrato` | Retrato 480×854 sobre visualizers (clipes largos girados 90°, `clip_end: loop`) |
| `carrossel_abstrato` | Retrato sobre clipes abstratos quadrados cortados (`--clip-fit cover`) |
| `me_diz_capa` | A capa do single virou seis movimentos de câmera; a cena do carrossel sobre ela |

As cenas `me_diz_*` abaixo são demonstrações de um efeito só: cada uma tem o efeito sozinho
sobre os clipes (ou em tela cheia, quando ele gera a imagem) e, por cima, a camada `meters`:
um título no alto e, embaixo, uma faixa que rola a música pela agulha (um traço por knob, o
piano-roll das notas, os acordes, as linhas de compasso e os cortes em vermelho). Elas
começam no compasso 18.3 da DAW (35.993 s do master), onde só tocam `drums (midi)` e `organ`.

| Cena | O que faz |
|------|-----------|
| `me_diz_acorde` | Knobs `chord`/`cut`: o túnel muda de forma a cada corte; cinza em acorde menor, colorido em maior |
| `me_diz_paleta` | `chord_color`: o acorde que soa recolore o quadro (rampa das notas do acorde; maior claro, menor escuro) |
| `me_diz_transicao` | `transition`: o clipe novo entra pelas figuras, por varredura, por manchas ou do centro |
| `me_diz_lente` | `flame_lens`: o clipe passa pelas variações do flame (swirl na caixa, bubble no órgão), liso entre as batidas |
| `me_diz_kifs` | O caleidoscópio 3D do acorde (KIFS): octaédrico no menor, icosaédrico no maior |
| `me_diz_newton` | Fractal de Newton cujas raízes são as notas do acorde; cada bacia mostra o clipe girado pela sua nota |
| `me_diz_lyapunov` | A levada do bumbo em cada compasso desenha uma paisagem de Lyapunov (knob `groove`) |
| `me_diz_julia` | Julia cuja armadilha de órbita são as figuras (`channel: mask_distance`): elas se repetem pelo fractal |
| `me_diz_droste` | O quadro dentro de si mesmo na espiral de Escher, um nível por compasso |
| `me_diz_datamosh` | `datamosh`: no corte, o plano velho é arrastado pelo movimento do novo, em blocos |
| `me_diz_envelopes` | Knobs `adsr` (órgão), `relative` (grave contra a média recente) e `before` (antes da caixa) |
| `me_diz_lfo` | Knobs `lfo` e `random_on` dirigindo a lente do flame |
| `me_diz_marmore` | Domain warp: o mundo derrete como mármore (grave e presença relativos) |
| `me_diz_fluxo` | Fluxo cromático (modulateHue da Hydra): as cores escorrem como tinta |
| `me_diz_hiperbolico` | *Circle Limit*: o quadro ladrilhado no disco de Poincaré, um ladrilho por tempo |
| `me_diz_copiadora` | MRCM: quatro lentes de cópias, uma por instrumento |
| `me_diz_perolas` | Pérolas de Indra com o clipe dentro; a nota do órgão muda o tamanho das pérolas |
| `me_diz_milkdrop` | Campo de warp do MilkDrop com o vórtice na maior figura (knob `figure`) |
| `me_diz_kifs_video` | O KIFS do acorde pintado com o clipe (projeção triplanar) |
| `me_diz_fatiador` | O KIFS cortado por um plano que atravessa uma vez por compasso |
| `me_diz_nebulosa` | Nebulosa volumétrica (kaliset); o kick acelera a viagem |
| `me_diz_fases` | Um fractal de dobras que muda de forma a cada corte |
| `me_diz_bolhas` | Espuma de bolhas apolonianas; os acordes do órgão acendem as cascas |
| `me_diz_reacao` | Gray-Scott crescendo das bordas; o modo do acorde escolhe o regime |
| `me_diz_reacao_figuras` | O mesmo coral crescendo só nas figuras (`mask: inside`), semeado pelas notas do órgão |
| `me_diz_tempo` | `time_map`: as figuras no agora, o mundo atrasando em semicolcheias |
| `me_diz_pixelsort` | `pixel_sort`: as faixas crescem enquanto o órgão soa |
| `me_diz_bloom` | Bloom: o kick baixa o limiar, os pratos sobem o ganho |
| `me_diz_canto` | Atos `sing` (a maior figura sobe com o órgão) e `clock` (a segunda só se mexe no bumbo) |
| `me_diz_scope` | Ato `scope`: osciloscópio no contorno com os acordes do órgão |
| `me_diz_portais` | Transições `menger` e `julia` |
| `me_diz_espiral` | Transição `spiral` |
| `me_diz_julia4d` | Julia quaterniônico: o acorde move c, a nota do órgão percorre a 4ª dimensão |
| `me_diz_luzes` | As notas do órgão como luzes dentro do KIFS (knob `voice`) |
| `me_diz_hibrido` | A levada escolhe a fórmula de cada iteração de um fractal 3D |
| `me_diz_desfoque` | Desfoque de movimento no túnel (`subframes`) |
| `me_diz_nova` | Newton em modo Nova, girando com o baixo do órgão |
| `me_diz_chama` | Mandala de flame com um xform por instrumento (`weights`) |
| `me_diz_chama_suave` | A mesma, com a estimativa de densidade do flam3 (`estimator`) |
| `me_diz_nebulabrot` | `nebulabrot`: as órbitas que escapam, cada canal numa banda |
| `me_diz_mergulho` | `deep_zoom`: um mergulho de onze décadas no Mandelbrot (perturbação) |
| `me_diz_voo` | `flythrough`: um voo pelos corredores do pseudo-kleiniano, um passo por compasso |
| `me_diz_cenario` | As figuras em pé num salão fractal, com a sombra dele sobre elas |
| `me_diz_causticas` | Cáusticas cimáticas de piscina: cada nota do órgão é uma fonte de onda na água, com dispersão pelo acorde |
| `me_diz_ossicone` | Coluna vertebral e costelas biomecânicas na parede de carne: a levada define as vértebras e o órgão abre a caixa torácica |
| `me_diz_marbles` | Pinball óptico: cada nota do órgão acende a sua bola de gude no anel, e as bolas pousam no kick |
| `me_diz_canon` | Caleidoscópio em cânone: cada geração de ramos é o clipe uma colcheia depois; o acorde dá o número de ramos |
| `me_diz_moire` | Túnel de LEDs em moiré: as duas vozes graves do órgão são duas grades; o intervalo entre elas faz o moiré parar ou bater |
| `me_diz_metaballs` | Lava de notas: a harmonia (órgão, pads, e-piano, baixo) vira gotas que se fundem quando as notas são aparentadas; a câmera encara a tônica do acorde |
| `me_diz_mandelbox` | Mandelbox: a tônica muda a escala da caixa, a nota do órgão infla as esferas, o kick abre as dobras |
| `me_diz_mandelbulb` | Mandelbulb: a tônica dá a potência (os lobos), o órgão soando o leva a um Julia bulb |
| `me_diz_menger` | Esponja de Menger: cada kick do compasso escava um nível novo, a tônica torce os níveis |
| `me_diz_escape` | Um fractal 2D por compasso; o órgão segurando o acorde vira Julia, a tônica escolhe qual, a caixa acende os fios |
| `me_diz_tunel` | Voo pelo túnel de Mandelbulbs: o kick empurra, o acorde dá os bulbs por anel e a potência, o órgão torce |
| `me_diz_orrery` | Planetário mecânico: o chimbal destrava a âncora do escapamento, o kick pulsa a mola espiral e as notas do acorde alinham as lentes e feixes |
| `me_diz_mycelium` | Micélio bioluminescente (*Physarum*): o acorde e o órgão alimentam colônias na roda das quintas, o kick dispara pulsos pelas veias e a caixa abre a malha rendada |
| `me_diz_lightning` | Bobina de Tesla e gaiola de Faraday: cada voz do órgão aciona seu eletrodo (graves = plasma grosso, agudos = filamento fino), e a caixa dispara arcos disruptivos |
| `me_diz_ring_maze` | Mergulho em labirintos de ouro: a cada volta ao Mi a câmera pousa no labirinto seguinte, o da pupila; a distância do acorde até Mi na roda das quintas desalinha as portas, e antes de cada chegada uma luz corre pelo caminho do labirinto à frente |
| `me_diz_opart_corridor` | Corredor de op-art que é o próprio compasso: um portal por tempo e a bateria escrita no chão, cada laje acendendo na linha branca quando soa; o bumbo empurra as paredes, a caixa manda uma onda de negativo, o acorde dá a cor, a finura e o número de molduras; a cada 8 compassos, uma esquina |
| `uni_iris_reactor` | Uni: um olho de engrenagens de op-art, uma por peça da bateria, que pula um dente por golpe; o acorde são arcos na roda das quintas (dó♯ no alto) e colore o campo em volta; o baixo abre a pupila, a voz acende o aro dela, o crash inverte preto e branco. Usa a harmonia lida dos stems (`input/uni/harmony`) |
| `uni_opart_room` | Uni: uma sala de xadrez com um anel que se torce uma volta a mais por compasso e se solta a cada 4 compassos; três triângulos de luz são as notas do acorde; o bumbo faz a sala avançar, a caixa troca o preto e o branco, o crash inunda tudo com a cor do acorde |
| `uni_stained_glass` | Uni: um vitral de doze pétalas, uma por nota; as do acorde deixam o sol entrar e jogam feixes coloridos na igreja; o bumbo acende o meio, o chimbal anda pela borda, a caixa quebra o vidro em cacos menores |
| `uni_harmonograph` | Uni: um fio desenhado no ar por três pêndulos afinados nas notas do acorde, com a sombra de cada intervalo numa parede; o bumbo o faz saltar, a caixa o belisca, o chimbal move as contas |
| `uni_magnetic_domains` | Uni: um labirinto magnético vivo; as notas do acorde são ímãs que o fecham em anéis coloridos, um por tempo; o baixo o derrete em bolhas, a caixa o quebra em grãos |
| `uni_vocal_cathedral` | Uni: uma catedral esculpida pela voz; a porta é a boca que canta (vogal aberta, alta; fechada, estreita) e a nave atrás é a frase recém-cantada, com o acorde nos vitrais e a bateria no chão, nos arcos e nas velas |
| `uni_squiggles` | Uni: bichinhos de neon, um por voz (voz, baixo e riff), cada corpo é a melodia recém-cantada; três pequenos seguram o acorde, e a bateria incha, anela e faz piscar |
| `uni_die_shot` | Uni: voo por um túnel de chip; cada nota da voz, do baixo, do riff e do acorde corre pela sua trilha, e um registrador na frente mostra a bateria do compasso |
| `uni_doyle_spiral` | Uni: a música enrolada numa espiral de discos, um por semicolcheia e um compasso por volta; cada disco guarda voz, acorde, baixo e bateria |
| `uni_fractal_ribbons` | Uni: cinco fitas de luz (voz, baixo, violão, órgão, bateria) num espaço que se dobra mais uma vez a cada tempo |
| `uni_comb_marbling` | Uni: papel marmorizado; cada golpe da bateria passa uma ferramenta pelas linhas e a marca fica até o fim da frase de 4 compassos |
| `uni_strings` | Uni: um instrumento com uma corda por semitom; baixo dedilha, voz passa o arco, violão rasga o acorde |
| `uni_voxel_glyph` | Uni: cubos soltos que se juntam e escrevem o nome de cada acorde bem na hora em que ele soa |
| `uni_glyph_ticker` | Uni: moldura de pôster em letras geométricas sobre as capas; o texto anda uma letra por tempo, os acordes descem do outro lado, a levada sai em binário e o QR pode ser lido |
| `uni_ink` | Uni: tinta na água, um fluido simulado; cada instrumento solta a sua tinta de um lado, com a cor da nota; o bumbo é uma gota preta que empurra o resto e a caixa corta com água limpa |
| `uni_murmuration` | Uni: revoada de estorninhos ao entardecer; a nuvem sobe e desce com a voz, o bumbo é uma onda escura que corre pelo bando, a caixa é um falcão que o parte, e o céu tem as cores do acorde |
| `deserto_mud` | Deserto de lama: uma planície de lama mole que seca até virar deserto; o bumbo racha o chão, a caixa levanta uma onda, o baixo borbulha e acende as fendas, cada compasso deixa uma linha (em 6/4 mais longe uma da outra) e o solo da guitarra desenha um rio |
| `uni_eyes` | Uni: a parede de olhos realista; a caixa joga o olhar para outro ponto, o bumbo abre as pupilas, o crash fecha todos; o acorde dá a cor da íris e a voz abre as pupilas devagar. `variety` diz quantos tons de pele a parede tem |
| `uni_mouths` | Uni: a parede de bocas realista, par dos olhos; cantam a voz (volume e vogal abrem a mandíbula e moldam os lábios), a caixa mostra os dentes, o bumbo faz os lábios tremerem, o crash abre todas; o acorde muda a cor dos lábios |
| `uni_refracta` | Uni: uma fita de vidro preto iridescente que gira num estúdio; o acorde dá as cores da película e do neon, a voz abre as dobras e corre como um brilho pela borda, o baixo engrossa o vidro, o violão balança os riscos pretos, o bumbo percorre o neon, a caixa é uma lâmpada que varre a peça e o crash acende tudo; a cada 4 compassos ela se torce em outra forma |
| `uni_hex_city` | Uni: um voo sobre uma cidade sem fim de colunas hexagonais ocas com quinas de neon, e o mundo se dobra a cada 4 compassos: chão, teto, túnel e uma esfera vista de dentro; as três notas do acorde são três colunas que se encostam, a voz desenha um rastro de colunas acesas, o baixo dá o relevo, o violão desliza os tubos, o bumbo é uma onda de luz, a caixa uma coluna que estoura, o chimbal janelas que piscam e o crash acende tudo |
| `uni_lotus` | Uni: um lótus de neon que nunca para de abrir, a partir de uma centelha (compassos 95–102): a cada tempo nasce no centro um anel de oito pétalas, meio passo girado; os contornos são as notas do acorde, e o recheio é a peça da bateria com que o anel nasceu (bumbo, pétalas em pétalas; caixa, penas; nenhuma, escamas ou folha); a caixa é também uma onda de luz, o chimbal um brilho nas pontas, o crash solta quatro anéis de uma vez, o violão é o brilho, a voz a luz do miolo e o baixo abre as taças; a câmera dá a volta e mergulha no centro |
| `uni_crystal_heaven` | Uni: um voo por portais de cristal rendado, sobre dunas de lantejoulas e entre nuvens, até um sol de raios prismáticos (compassos 95–102): a voz é o sol, a caixa redistribui os raios, o bumbo corre como luz pelo chão, o chimbal faz as lantejoulas piscarem, o violão sobe pelas nervuras, o acorde tinge o cristal, o baixo levanta as dunas |
| `uni_mandala_dive` | Uni: um mergulho sem fim, uma porta por compasso, por mundos emoldurados pelas pétalas do lótus (compassos 103–110): o acorde dá as cores do mundo que aparece no fundo, o violão acende os rios de luz, o baixo os engrossa, o bumbo solta um anel de luz de cada porta, a caixa acende as pétalas, o chimbal as pérolas, a voz é a luz do fundo |
| `uni_foam` | Uni: espuma vista de cima, um fluido 3D com altura e sombra que formas invisíveis empurram (compassos 57–64). O bumbo solta um anel largo do centro, a caixa um fino e rápido, o chimbal uma ondinha; cada acorde tem o seu glifo; o baixo é o disco do meio, a voz a luz e o tamanho, o violão gira. O crash desfaz tudo em poeira, e a espuma renasce do centro. Sem os anéis da bateria: `scenes/uni_foam_calm.yaml` |
| `uni_pin_tunnel` | Uni: dentro de um túnel em anel com a parede de pinos, que sai pela boca de cima, passa por nós e entra na de baixo, uma volta a cada 4 compassos (compassos 72–79). O acorde dá as cores do trecho que nasce, o baixo o tamanho dos pinos dele, o bumbo faz todos saltarem, a caixa corre um anel de pinos pelo túnel, a voz é a luz, o violão as ondulações; o crash tira a cor, que volta pelo túnel. Deitado: `u_roll: 0` |
| `uni_layer_dive` | Uni: queda sem fim em poços de camadas finas em 3D, vermelhas, azuis e verdes, quatro voltas de cor por compasso (compassos 67–74). O acorde dá o tom das camadas que saem dos poços, o baixo a fundura das ondas, a voz a luz, o violão o brilho das beiradas; o bumbo bate a luz, a caixa acende as camadas de uma cor; o crash tira a cor, que volta de dentro dos poços |
| `uni_still_bloom` | Uni: flor trançada de arco-íris que parece crescer sem parar e não sai do lugar, só as cores andam, duas voltas por compasso (compassos 67–74). O acorde empurra as cores, o bumbo manda um anel de luz para fora, a caixa acende os contornos, a voz é a força da cor e o baixo a largura das fitas; o crash troca crescer por encolher |
| `uni_filament` | Uni: nuvem de 76 fitas de luz, laranja e azul, cada uma de uma parte da música (compassos 67–74). Bumbo, baixo, violão, voz, caixa e chimbal, de baixo para cima: cada nota acende uma fita e a faz escorregar, e a luz corre para as vizinhas. A voz deixa as dela verdes, o crash acende todas |
| `uni_lamp_tunnel` | Uni: voo por um tubo de espelhos com anéis de lâmpadas coloridas, dois anéis por compasso (compassos 67–74). O bumbo acende um anel sim, um não, a caixa os outros, o chimbal os reflexos; o baixo aumenta as lâmpadas, o violão inclina os espelhos, o acorde gira as cores, o crash manda uma onda branca do fundo |
| `uni_zonohedron` | Uni: cristal de vidro dentro de uma casca giratória de 24 placas de vidro e 6 lâminas, em estúdio preto, uma volta a cada 4 compassos (compassos 67–74). O bumbo faz as placas saltarem, a caixa acende as luzes de trás através do vidro, o chimbal brilha nas bordas, a voz é a luz de trás e o baixo o tamanho do cristal; o crash abre a casca e ela se fecha |
| `uni_star_dive` | Uni: mergulho sem fim por anéis de estrelas de neon e op-art (compassos 55–62, a entrada da voz). Abre de um ponto, em contornos, depois em preto e branco, e a cor nasce com o crash do compasso 56. Um anel por tempo, com o acorde e o baixo da hora; a caixa solta do centro uma onda que torce as estrelas, o bumbo empurra, a voz é a luz do neon, o violão gira os redemoinhos, o chimbal acende as luzes que correm |
| `uni_burn` | Uni: a capa do EP impressa em papel fotográfico queima na frente do tubo cósmico, que o fogo ilumina e que sobra sozinho quando o papel acaba: uma transição de 8 compassos (65–76). O primeiro bumbo de cada compasso acende um lugar novo e os outros sopram o fogo, a caixa solta fagulhas, o crash rasga o papel, o baixo é a altura das chamas, a voz é o vento e o brilho do tubo. Precisa do Chrome e de um clone de [nk412/burn](https://github.com/nk412/burn) (MIT) em `F:/workspace/vendor/burn`, ou em `ARC_BURN` |
| `uni_cosmic_tube` | Uni: voo por um tubo que serpenteia no espaço (compassos 103–110), com mandalas de pétalas do lótus, galáxias e planetas colados na parede, coroas de pétalas em volta, rios de luz e cometas ao longo dele: o acorde dá as cores do trecho que aparece, o violão acende os rios, o baixo os alarga, o bumbo corre um anel de luz, a caixa acende as pétalas, a voz acende o miolo das mandalas e o fim do tubo, e o crash arremessa a câmera |
| `uni_bloom_garden` | Uni: um jardim de flores feitas de flores, sobrepostas como escamas (compassos 63–78). O desenho fica parado, e um filme de cores de 8 compassos corre por ele, com os pontos e os miolos adiantados: pontos no preto, pétalas, marfim, cobalto, creme, azul-petróleo e preto de novo; depois renda e raios. Cada crash cai no preto e solta uma onda de luz; o bumbo incha os pontos, a caixa os adianta, o baixo os aumenta, o violão acende os fios entre eles, a voz dá a claridade e o chimbal faz piscar |
| `uni_liquid_chrome` | Uni: as duas capivaras viram cromo líquido enquanto tocam (compassos 19–22). FX (`liquid`): o que se mexe arrasta o metal em ondas e fios; o bumbo o joga para fora, a caixa rasga, o baixo engrossa, o acorde dá a cor, a voz traz as cores delas de volta e o chimbal acende os sulcos |
| `uni_liquid_fire` | Uni: as mesmas capivaras em brasa (`liquid`, `material: fire`): o que se mexe alimenta as chamas; o bumbo inflama tudo, a caixa solta faíscas, o baixo aumenta o fogo, o acorde vai do vermelho (tom) ao dourado, a voz traz as cores delas |
| `uni_liquid_dots` | Uni: as mesmas capivaras feitas de 400 mil pontos (`liquid`, `material: dots`): o bumbo sopra a nuvem, a caixa a espalha, e ela volta à figura; no corte os pontos do baterista voam e montam o violonista; o baixo dá o tamanho dos pontos, o acorde a cor, a voz traz as cores delas, o chimbal faz alguns piscarem |
| `uni_jellyfish` | Uni: uma água-viva com a casca de vidro iridescente da `refracta`, que nada para cima sem parar, uma contração por compasso; o baixo dá a força da contração, o bumbo é um anel de luz que desce do topo pelos tentáculos, a caixa é uma lâmpada que varre o sino, o chimbal é plâncton que pisca, o crash acende tudo, e a voz é a luz nos tentáculos e no coração |
| `uni_led_stage` | Uni: um palco de telas de LED visto da plateia; a luz sobe as 16 telas uma vez por compasso e a bateria as acende; lasers no bumbo, feixes brancos na caixa, jatos de fumaça no crash; o desenho tem as cores do acorde. Com as duas capivaras tocando nele: `scenes/uni_capivaras_led_stage.yaml` |
| `uni_spinor` | Uni: um núcleo branco que gira sem parar, preso por seis cabos de vidro iridescente que nunca se embaraçam e só voltam ao início depois de duas voltas (4 compassos); cada cabo toca um instrumento, e a luz dele sai do núcleo um anel por semicolcheia, então o cabo mostra o compasso que acabou de passar; o bumbo incha os anéis de dentro para fora, a caixa é um clarão do núcleo, o chimbal faíscas nas quinas, o crash abre a iridescência, a voz é também o brilho do núcleo e o acorde dá as cores |
| `uni_stem_totems` | Uni: uma galeria escura com uma tela e uma caixa de som para cada instrumento; cada uma só vive com o próprio stem e se apaga quando ele para; as cores do acorde correm por todas; a câmera visita uma por compasso |
| `uni_sphere_stage` | Uni: uma cúpula de LEDs numa cidade à noite que passa o clipe animado da capivara (`render_output/uni/uni_capivara.mp4`, da cena `scenes/uni_capivara.yaml`) em sincronia; nos compassos 25 a 28 ela vira um olho nas cores do acorde; a cidade responde à bateria e o crash são fogos |
| `uni_ornament_mask` | Uni: uma máscara espelhada em duas cores neon; cada instrumento faz crescer a sua parte (voz nos bigodes e na boca, acorde e violão na coroa, baixo na barba, órgão nas asas, riff na crista) e a nota diz o quanto as volutas se enrolam |
| `enxame_hive` | Enxame: um favo em que cada acorde são três células que se encostam; as abelhas andam nele enquanto soa a gravação do enxame e vão embora quando a banda entra; a caixa gravada rasga as tampas |
| `me_diz_chord_molecule` | O acorde do órgão como molécula: cada nota é um átomo, cada intervalo é um bastão com a cor do seu tipo; ao trocar de acorde, as ligações se partem e a molécula antiga fica à deriva no fundo; o bumbo corre como luz da fundamental pelas ligações, a caixa troca preto e branco (começa em 48,564 s, onde o órgão toca) |
| `me_diz_capivaras` | Cena do Blender (`source: blender`): a capivara baterista da KHAPIWARA toca a bateria do MIDI, cada nota um golpe com a baqueta descendo no quadro da nota; o bumbo pisa o pedal, o prato balança e assenta; o painel atrás da banda mostra o ring maze, pintado depois do render |
| `me_diz_capivaras_trilhas` | A mesma cena em duas trilhas pelos view layers do Blender: a floresta (`fundo`) no BG e a banda (`personagens`, transparente) no FG; cada bumbo manda um anel pela floresta e pelo painel, e a banda toca na frente sem ser tocada pelo efeito |
| `me_diz_origami` | Dobradura cinética (*Miura-ori* / *Ron Resch*): a folha de papel respira ao longo do compasso, troca de tesselação com o modo/tamanho/tensão do acorde e inverte o relevo bistável no kick |

Opções de clipe usadas nessas cenas:
- `bars_per_clip: N`: troca de clipe a cada N compassos;
- `clip_order: shuffle`: embaralha os clipes;
- `clip_end: loop`: o clipe curto recomeça em vez de voltar de trás pra frente;
- `--clip-turn-wide` (CLI): gira em 90° os clipes largos, para render retrato.

O render grava `<stem>_cuts.json`, e o `segment_video.py` usa esses cortes em vez
de adivinhá-los pela imagem.

## Fontes de camada

Disponíveis (combináveis nas cenas acima), lista em `LAYER_SOURCES`
(`core/video/layers.py`):
- `solid` (flash por trigger), `cells` (células 8-bit com mitose), `mandelbulb` (fractal 3D orbital em GPU);
- `shadertoy` (shaders do Shadertoy, ver `shaders/shadertoy/README.md`), `rgb_split` (aberração cromática na batida);
- `cast` (o elenco sobre as máscaras);
- `chord_color` (o acorde recolore o quadro), `transition` (o corte como gesto), `flame_lens` (o clipe pelas variações do flame).
- `datamosh` (o corte como glitch de codec), `time_map` (cada pixel do seu momento), `pixel_sort` (faixas de pixels ordenados);
- `nebulabrot`, `deep_zoom` (mergulho no Mandelbrot), `flythrough` (voo por um fractal);
- `meters` (a faixa que mostra o que move a cena: knobs, notas, acordes, compassos e cortes; para avaliar um efeito).

Blend modes: `normal`, `add`, `screen`, `multiply`. `opacity` pode ser estática ou
por envelope de trigger. `mask:` (dentro/fora das figuras) vale em qualquer camada.
