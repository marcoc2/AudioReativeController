# Shaders do Shadertoy

Shaders de [shadertoy.com](https://www.shadertoy.com) para rodar no ARC como camada
(`source: shadertoy`, adaptador em `core/shadertoy.py`).

## Um arquivo por shader (ou uma pasta, se tiver buffers)

- Só a aba **Image**: `<nome>.glsl`.
- Com **Buffer A..D** e/ou **Common**: uma pasta `<nome>/` com `image.glsl`,
  `buffer_a.glsl` … `buffer_d.glsl` e `common.glsl` (cada aba num arquivo, com o
  nome da aba). Exemplo: `sombras_2d/`.

O código fica **como está no Shadertoy** (não edite o original; se precisar mudar,
salve uma cópia `<nome>_arc` e anote o que mudou). No topo de cada arquivo, o
cabeçalho em linhas `// chave: valor`:

```glsl
// title: Nome do shader
// url: https://www.shadertoy.com/view/XXXXXX
// author: usuario_no_shadertoy
// license: CC BY-NC-SA 3.0
// iChannel0: frame
// notes: o que ele faz, o que foi mudado (se for cópia _arc)

void mainImage(out vec4 fragColor, in vec2 fragCoord) { ... }
```

- **Canais**: `// iChannel0: ...` a `// iChannel3: ...` dizem o que cada canal daquela aba
  lê (o que no Shadertoy fica nos quadradinhos embaixo do código):
  - `buffer_a` … `buffer_d`: um buffer. Como no Shadertoy, os buffers rodam antes da Image,
    em ordem, em textura float (valores negativos e acima de 1 ficam); um buffer que lê a
    si mesmo recebe o próprio quadro anterior (feedback).
  - `frame`: o quadro de baixo (o clipe). A camada vira pós-processamento.
  - `previous`: a última saída da própria Image.
  - `sound`: a música como a entrada de som do Shadertoy (espectro na linha de cima,
    forma de onda na de baixo), calculada dos recursos de áudio do quadro.
  - `mask`: as figuras da trilha de máscaras (`--masks`, ou `track:` na camada), brancas
    sobre preto.
  - `mask_distance`: a distância com sinal até o contorno das figuras: 0.5 no contorno,
    um nível (1/255) por pixel a 720p, mais claro dentro.
  - o caminho de uma imagem (textura fixa).
  Na cena, `channel0..3` sobrescrevem os canais da aba Image.
- **Código compartilhado**: `#include "opart.glsl"` traz `shaders/lib/opart.glsl` (padrões de op-art em
  preto e branco, `foil` e `mirror`); vale para qualquer arquivo de `shaders/lib/`.
  As pétalas do lótus estão em `petals.glsl`, e os anéis delas nas cores do acorde em `mandala.glsl`.
- **Câmera que viaja**: `#include "fly.glsl"` dá ao shader a câmera do bloco `camera:` da camada
  (`core/flight.py`): `flying()`, `flyEye()`, `flyTo()` e `flyUv(uv, lente)`. Um efeito plano voa com
  `source: flight` (`core/video/flight.py`).
- Não suportados: cube maps, teclado. `iMouse` fica parado em (0, 0); se o shader
  usa o mouse, dá para ligar a posição na música numa cópia `_arc`.

## Licença: leia antes de publicar

Todo shader do Shadertoy é, **por padrão, CC BY-NC-SA 3.0**, a menos que o autor diga
outra coisa no código:

| | |
|---|---|
| **BY** | crédito ao autor (nome + link) na descrição do vídeo |
| **NC** | **sem uso comercial**: vídeo monetizado ou trabalho pago já esbarra |
| **SA** | o que derivar herda a mesma licença |

Muitos autores liberam em MIT, CC0 ou domínio público no próprio código: confira e
anote em `license:`. Sem licença clara, trate como CC BY-NC-SA 3.0 (estudo e
referência; não vai para vídeo publicado sem autorização do autor).

## Na cena

```yaml
- source: shadertoy
  file: shaders/shadertoy/nome.glsl
  channel0: frame                  # o clipe entra no shader
  speed: 1.0                       # o relógio do shader (iTime)
  rush: {hits: {track: kick}, amount: 3.0, envelope: 0.3}   # o relógio dispara no kick
  uniforms:                        # botões próprios (float), declarados se o shader não declarar
    u_bass: subbands.bass          # um recurso do áudio
    u_kick: {hits: {track: kick}, envelope: 0.25}           # pulso 1 -> 0 a cada batida
    u_count: {count: {track: kick}, per: bar}               # batidas já tocadas no compasso (0 no início)
    u_n: {count: {track: kick}, per: song}                  # ... desde o começo da música
    u_note: {pitch: {track: bass}, low: 48, high: 53, glide: 0.08}   # altura da última nota, 0..1
    u_spin: {rate: 4.0, base: 0.3, from: {hits: {track: bass}, envelope: 0.2}}
                                   # um ângulo que não para: base + rate * (outro botão) por segundo
    u_bar: {bar: {step: 1, morph: 0.35}}                    # sobe 1 a cada compasso, derretendo
    u_since: {since: {track: snare}}                        # segundos desde a última caixa
    u_trip: {progress: {track: snare}, ease: 0.5}           # caixas já tocadas + o caminho até a próxima
    u_hue: {harmony: {score: input/musica/sheetsage}, glide: 1.2}   # matiz da tônica do acorde
    u_third: {chord: {score: input/musica/sheetsage}, part: tone, tone: 1, glide: 0.5}
                                   # a terça do acorde, 0..11 (C = 0)
    u_mode: {chord: {score: input/musica/sheetsage}, part: mode}    # 1 maior, 0 menor, 0.5 sus
    u_cut: {cut: until}            # segundos até o próximo corte de clipe
    u_seq: {groove: {track: kick}}                          # a levada do compasso (bits)
    u_grave: {relative: subbands.bass, window: 6}           # o grave contra a média recente
    u_nota: {adsr: {track: pad}, release: 0.6}              # o envelope das notas, com note-off
    u_antes: {before: {track: snare}, window: 0.4}          # sobe antes de cada caixa
    u_onda: {lfo: tri, period: 2/1, gain: 0.5, bias: 0.2}   # um oscilador na grade
    u_sorteio: {random_on: {track: snare}, ease: 0.2}       # um valor novo a cada caixa
    u_voz: {voice: {track: organ}, k: 0, part: pitch}       # a nota mais grave soando
    u_now: {struck: {track: organ}, ago: 0}                 # o último acorde tocado, até 4 notas num número
    u_x: {figure: largest, part: x}                         # o centro da maior figura
```

Todo knob aceita `gain` e `bias` (o valor vira `bias + gain * valor`).
Lista completa, com as opções de cada um: a docstring de `_knob` em
`core/video/layers.py`.

Uma camada shadertoy também aceita `subframes: N` e `shutter: 0..1`: renderiza N
vezes dentro do quadro e tira a média, o que dá desfoque de movimento.

**`chord:`** lê o acorde que soa agora na transcrição do SheetSage. Nos trechos sem
acorde, ele mantém o último. Cada `part` dá um número:

| `part` | o que vale |
|---|---|
| `root` | a tônica, 0..11 (C = 0) |
| `tone` | a nota `tone` do acorde (0 tônica, 1 terça, 2 quinta, 3 sétima…); num acorde menor que isso, dá a volta |
| `size` | quantas notas (3 tríade, 4 tétrade…) |
| `mode` | 1 com terça maior, 0 com terça menor, 0.5 sem terça (sus, power chord) |
| `tension` | 0 numa tríade simples, até 1 (diminuto/aumentado, sus, notas acrescentadas) |
| `fifths` | a distância da tônica do acorde até a tônica do tom, contada na roda das quintas: -6..5 (0 o acorde do tom, 1 a dominante, -1 a subdominante); o tom vem do `key.lab` da transcrição, ou de `key: E` no knob |

`glide` desliza até o valor novo em segundos. `root`, `tone` e `fifths` deslizam pelo caminho
mais curto da roda de 12. Com `glide: 0` (o padrão), o valor salta. `ahead: 0.6` olha o
acorde 0.6 s adiante: o valor começa a ir para o acorde novo antes de ele soar.

**`progress:`** conta os golpes e desliza entre eles: vale 2.5 no meio do caminho entre o 2º e
o 3º e um número inteiro em cada golpe, por mais longe que um caia do outro. Serve para uma
viagem que chega a cada golpe (uma sala, um labirinto). `ease: 0..1` freia ao chegar e ao
partir (1 para em cada golpe). Num trigger de partitura, `events: root_changes` conta só as
trocas que mudam a tônica do acorde: com `notes: [4]`, E:min7 -> E:min6 não é uma chegada em Mi.

**`cut:`** segue os cortes de clipe. O compositor sabe de antemão onde eles caem: nos
compassos de `bars_per_clip`, nos compassos fixados em `overrides` e nos triggers com
`next_clip` ou `random_clip`. Por isso dá para começar uma mudança antes do corte.

| `cut:` | o que vale |
|---|---|
| `count` | cortes até agora (0 no primeiro plano); `morph: s` sobe suave |
| `since` | segundos desde o último corte (1000 antes do primeiro) |
| `until` | segundos até o próximo (1000 se não houver) |
| `phase` | 0 → 1 ao longo do plano |

`cut:` precisa de uma cena com `- source: clips`.

**`groove:`** é a levada do compasso como um número. O bit k acende quando a
semicolcheia k do compasso (contando do tempo 1) tem batida. Exemplo:
`u_seq: {groove: {track: kick}}`. Opções:
- `division: 16`: quantos passos cabem numa semibreve (16 dá 16 passos em 4/4, 12 em 3/4, 20 em 5/4);
- `ago: 1`: a levada do compasso anterior;
- `part: steps`: quantos passos o compasso tem.

**`struck:`** é o último acorde tocado por uma trilha (notas que começam juntas, mais as
que continuam soando), ou o da transcrição (`{score: ...}`). Exemplo:
`u_now: {struck: {track: organ}}`. Opções:
- `ago: 1`: o acorde anterior a ele (2, 3, ...);
- `part: notes` (padrão): até 4 notas num número só: a mais grave + 128 × o passo até a
  segunda + 4096 × o passo seguinte + 131072 × o último, em semitons; 0 é nenhum acorde;
- `part: size | since | count | level`: quantas notas tem, segundos desde que foi tocado,
  quantos acordes já foram, e 1 enquanto soa (some em `release: 0.3` segundos);
- `within: 0.1`: até quantos segundos de diferença ainda é o mesmo acorde (dedilhado).

## Shaders do ARC (MIT, escritos do zero)

Os comentários no topo de cada arquivo explicam os uniforms. A cena de exemplo de cada
um está em `examples/me_diz_*.yaml`.

| Arquivo | O que é |
|---|---|
| `kifs_acorde_arc.glsl` | KIFS 3D com simetria pelo acorde; orbit traps nas notas; clipe como textura, fatiador e notas como luzes |
| `newton_acorde_arc.glsl` | Newton com as raízes nas notas do acorde; modo Nova |
| `lyapunov_bateria_arc.glsl` | Lyapunov escrito pela levada do compasso |
| `julia_figuras_arc.glsl` | Julia com as figuras como armadilha de órbita |
| `julia4d_arc.glsl` | Julia quaterniônico |
| `droste_arc.glsl` | A espiral de Escher sobre o quadro |
| `hiperbolico_arc.glsl` | Ladrilhos {p,q} no disco de Poincaré |
| `perolas_arc.glsl` | Pérolas de Indra (inversões) |
| `domain_warp_arc.glsl` | Mármore (domain warp) sobre o clipe |
| `fluxo_cromatico_arc.glsl` | As cores empurram a imagem (modulateHue) |
| `copiadora_arc/` | MRCM: quatro lentes de cópias realimentadas |
| `milkdrop_arc/` | Campo de warp e eco espelhado à moda do MilkDrop |
| `reacao_arc/` | Gray-Scott, quatro passos por quadro |
| `bloom_arc/` | Bloom com limiar e ganho musicais |
| `nebulosa_arc.glsl` | Nebulosa volumétrica (kaliset) |
| `fases_arc.glsl` | Fractal de dobras com seis formas |
| `bolhas_arc.glsl` | Espuma apoloniana |
| `hibrido_arc.glsl` | Fórmula por semicolcheia, pela levada |
| `cenario_arc.glsl` | As figuras em pé num salão fractal |
| `cymatic_caustics_arc.glsl` | Cáusticas cimáticas de piscina com fontes nas notas, dispersão na tensão e refração do clipe |
| `marbles_arc.glsl` | Bolas de gude de vidro, uma por classe de nota, acesas pelas vozes, que pousam no kick |
| `moire_led_arc.glsl` | Voo por um túnel de duas grades de LEDs, uma por voz: o intervalo entre elas dá a razão das grades; consonância = moiré parado, dissonância = franjas que batem; a tensão acelera o batimento, o kick manda um anel de luz
| `metaballs_arc.glsl` | Lava de notas: uma gota de líquido por classe de nota soando, num anel na roda das quintas; notas aparentadas se fundem, distantes ficam separadas; óleo no menor, vidro no maior; o kick incha e ondula, a caixa solta gotinhas |
| `pop_wall_arc.glsl` | Parede pop (serigrafia): o mesmo desenho em quatro cores (canais 0–3) em ladrilhos; a cada passo (compasso) as cores novas varrem cada ladrilho, a parede desliza, respira e dá um soco no kick, a caixa pisca todos numa cor. O desenho nunca é deformado. Cena: `scenes/uni_capivara.yaml` |
| `metaball_lens_arc.glsl` | Lente de metaball: uma gota de vidro feita de metaballs passeia sobre o quadro de baixo, sempre mudando de forma; a luz que a atravessa refrata na superfície e sai invertida (negativo). No kick ela incha, as bolas se espalham e uma onda corre na superfície. Cena: `scenes/uni_capivara.yaml` |
| `mandelbox_arc.glsl` | Mandelbox: cidade de cubos (escala positiva) ou cápsulas e arcos (negativa); o kick abre as dobras |
| `mandelbulb_arc.glsl` | Mandelbulb: a potência dá o número de lobos; `u_julia` o leva a um Julia bulb |
| `menger_arc.glsl` | Esponja de Menger com níveis fracionários (o túnel novo vai se abrindo) e torção entre os níveis |
| `escape_arc.glsl` | Mandelbrot, Phoenix, Burning Ship e Multibrot z⁴; a trama leva cada um a um Julia; contagem suave, fios de orbit trap e relevo metálico |
| `tunel_arc.glsl` | Voo por um túnel forrado de Mandelbulbs, anel após anel; setores, potência e torção pela música |
| `harmonograph_arc.glsl` | Um fio desenhado no ar por três pêndulos, um por nota do acorde, nas proporções justas das notas (maior 4:5:6, menor 10:12:15); as três paredes mostram o fio de frente, de lado e de cima, cada uma com o desenho do intervalo entre duas notas. A cor é a da nota que mais puxa o fio ali, pelo lugar dela na roda das quintas. Na troca de acorde o fio gira até a figura seguinte. O bumbo empurra os pêndulos, a caixa belisca o fio, o chimbal anda com as contas, o crash desafina tudo, o baixo engrossa o fio, o violão o acende, a voz acende as paredes. `u_tension` (opcional): a figura não fecha. Cena: `examples/uni_harmonograph.yaml` |
| `ising_domains_arc/` | Um filme magnético sob luz polarizada, simulado: ele se divide sozinho em domínios claros e escuros que formam um labirinto. As notas do acorde são ímãs embaixo dele, no relógio da roda das quintas com a tônica no alto; em volta de cada uma as faixas viram anéis (um novo por tempo) com a cor da nota. O baixo faz o claro engolir o escuro até sobrarem bolhas, o bumbo solta um anel que inverte tudo, a caixa esquenta e quebra as faixas em grãos, o chimbal acende as paredes e gira a luz, o crash derrete o filme, o violão é a força dos ímãs, a voz é o arco-íris de óleo. A simulação roda numa grade própria, igual em qualquer resolução. Cena: `examples/uni_magnetic_domains.yaml` |
| `vocal_cathedral_arc/` | Uma nave gótica com a forma da boca que canta (`{mouth: voz.mp3}`): a porta é a boca agora ("a" alta, "i" larga e redonda, "u" estreita e pontuda), e a cada meio tempo ela vira pedra e se afasta, então a nave atrás é a frase que acabou de ser cantada. Onde ninguém cantou não há parede, só arcos e água sob as estrelas. Os vitrais são o acorde que soava ali; o bumbo deixa uma barra de luz no chão, a caixa um arco branco, o chimbal duas velas; o baixo faz ondas na água, o violão acende os vitrais, o crash põe o sol em todos. Cena: `examples/uni_vocal_cathedral.yaml` |
| `squiggles_arc/` | Bichinhos de neon num chão xadrez espelhado, um por voz, e cada um é a melodia que canta: a cabeça sobe e desce com a nota e o corpo é o caminho dela, colorido nota a nota (`{tune: baixo.mp3}` lê a melodia de um stem). Em silêncio o corpo vira vidro escuro e, depois de um segundo, ele dorme. Atrás, três pequenos seguram as notas do acorde. O bumbo incha os corpos e o chimbal põe um anel branco, e os dois andam até o rabo; antes da caixa eles se encolhem, e nela piscam; no crash o chão acende em todas as cores. Cena: `examples/uni_squiggles.yaml` |
| `die_shot_arc/` | Um voo por dentro de um túnel feito de chip, folha sob folha de circuito. Na parede correm 12 trilhas, uma por nota, no relógio das quintas (a tônica no alto); cada nota manda uma corrente pela sua trilha, e ela foge para o fundo enquanto dura: a profundidade é o que acabou de ser tocado. Na trilha, o meio é a voz, o par largo o baixo, o par fino o riff e os fios de fora o acorde. Na frente, um registrador guarda a levada do compasso (16 células, uma fila para bumbo, caixa e chimbal). As folhas têm as cores do acorde; o bumbo incha as paredes, a caixa manda um anel branco, o chimbal pisca as memórias. Cena: `examples/uni_die_shot.yaml` |
| `doyle_spiral_arc/` | A música enrolada: uma espiral de discos encostados (cada um em seis outros) que afunda no centro sem fim. Cada disco é uma semicolcheia e cada volta é um compasso, então o tempo 1 fica sempre no alto, a fórmula de compasso define quantos discos há na volta e o que a bateria repete vira raios. O disco tocado salta na borda e guarda o que ouviu: a lâmpada é a voz, as três listras o acorde, a borda o baixo, o branco entre as listras o bumbo, as fatias a caixa, as luzinhas o chimbal. Fora, os discos escuros mostram de leve a bateria que vem. Cena: `examples/uni_doyle_spiral.yaml` |
| `fractal_ribbons_arc/` | Cinco fitas de luz, uma por instrumento, num espaço que se dobra sem parar: a cada tempo entra um espelho novo que dobra tudo mais uma vez, e o mais antigo sai. O som nasce no começo da fita e corre por ela, larga e clara conforme o volume, com a cor da nota; nota aguda torce mais. Voz com miolo branco, baixo com dois trilhos, violão com as três notas do acorde lado a lado, órgão com elas em tiras, bateria em preto e branco. O bumbo manda uma luz por todas. Cena: `examples/uni_fractal_ribbons.yaml` |
| `comb_marbling_arc/` | Papel marmorizado feito pela banda: a tinta sai do meio da bandeja em linhas, um feixe por colcheia, e corre para cima e para baixo. A linha larga é a nota cantada (cor pela nota, largura pelo volume), a fina é uma nota do acorde. Cada golpe passa uma ferramenta e a marca fica: bumbo pinga uma gota da cor do baixo, caixa passa um pente, chimbal uma agulha, crash gira o meio. A cada `u_clear` compassos um pente largo endireita tudo. Com `u_video` e `channel1: frame` na cena, marmoriza o clipe. Cena: `examples/uni_comb_marbling.yaml` |
| `strings_arc/` | Instrumento com uma corda por semitom (56), graves embaixo, diante da boca de um violão. Só se move o que é tocado: o baixo dedilha as graves, a voz passa o arco nas do meio enquanto canta, o violão rasga o acorde em seis agudas, uma depois da outra. O desfoque é o de uma corda de verdade (mais claro nas bordas) e o fio dentro dele é mostrado em câmera lenta. Cor pela nota. A roseta é o compasso, uma célula por passo; o órgão são três anéis no fundo da boca; o crash passa a mão em todas as cordas. Cena: `examples/uni_strings.yaml` |
| `voxel_glyph_arc/` | Centenas de cubos com faces de op-art que se juntam para escrever o nome do acorde (`A`, `F#m`, `D7M`) e o têm pronto no instante em que ele soa: a partitura diz qual vem (`struck` com `ago: -1`). O bumbo abre a palavra, a caixa gira cada cubo um quarto de volta, as colunas saltam nos passos do compasso, o crash espalha tudo. A voz é uma faixa de cor na altura da nota; o baixo sobe pela parede de pixels do fundo e o órgão desce. |
| `wah_lens_arc.glsl` | O que um solo faz com a imagem de baixo (`channel0: frame`): o pedal de wah abre e fecha o detalhe dela, o bend a empurra como corda na altura da nota, o vibrato ondula, a nota segurada brilha, a pausa escurece. Botões de `lead:` (`core/lead.py`), com a gravação do solo sozinho. |
| `led_stage_arc.glsl` | Um palco de clube visto da plateia: um desenho só, recortado em dezenas de telas de LED (cabine, parede, torres, asas, teto). As telas são o compasso: 16 passos que sobem da cabine ao teto, e a tela cujo passo tem golpe acende (bumbo na cor do acorde, caixa branca, chimbal na borda). O bumbo também abre os lasers e faz a plateia pular, a caixa acende feixes brancos, o crash solta jatos de fumaça. Voz: os olhos do desenho; violão: torres e asas; baixo: anéis da cabine; órgão: fumaça. A câmera muda a cada `u_cut` compassos. Com `u_video`, as telas passam o clipe. Com `u_band`, uma banda do Blender entra entre duas cópias dele (1: o que fica atrás; 2: lasers, fumaça e plateia na frente), as duas filmadas pela mesma câmera (`{shot: ..}`). |
| `stem_totems_arc.glsl` | Uma galeria escura com uma tela alta e uma caixa de som para cada instrumento (3 a 6, em ferradura). Cada tela só acende, se move e bombeia a caixa com o próprio stem (`u_level1..6`, `u_run1..6`) e se apaga quando ele descansa: a sala é o arranjo. Na ordem: xadrez (bateria), anéis (baixo), lábios (voz), cordas (violão), hexágonos (órgão), pontos (percussão). As cores que correm por todas ao mesmo tempo são o acorde. Na bateria, o bumbo incha o xadrez, a caixa troca preto e branco e o chimbal acende uma fileira; o crash acende o teto. A câmera visita uma tela por compasso e depois mostra todas por dois (`u_tour: 0` deixa só o plano geral). |
| `sphere_stage_arc.glsl` | Uma cúpula gigante de LEDs à beira da água, numa cidade à noite. Com `channel0: frame` e `u_video`, ela passa o quadrado do meio do clipe, sempre virado para a câmera; sem clipe, é um olho com a íris nas cores do acorde, que olha para onde a voz vai e pisca na caixa. Uma linha de luz sobe a cúpula uma vez por compasso. O bumbo corre pelas janelas na cor do acorde e faz ondas na água, a caixa acende outras janelas em branco e solta feixes, o chimbal pisca nos telhados, o crash são fogos. Voz: brilho da cúpula; violão: quantas janelas estão acesas; baixo: ondas; órgão: nuvens. A câmera muda a cada `u_cut` compassos. |
| `ornament_mask_arc/` | Uma máscara espelhada de volutas em duas cores neon sobre preto. Cada instrumento faz crescer a sua parte enquanto toca, e ela se recolhe quando ele para: a voz são os bigodes e a boca; o acorde, a coroa, com um par de chifres por nota e o tamanho no volume do violão; o baixo, a barba; o órgão, as asas de trás; um riff, a crista. Nota aguda enrola as volutas, nota grave abre. As duas cores são a da fundamental do acorde e a oposta. Os olhos se abrem para o bumbo, a caixa deixa os contornos brancos, o chimbal acende as contas e o crash troca as cores de lugar. A máscara muda a cada `u_cut` compassos. Cena: `examples/uni_ornament_mask.yaml` |
| `hex_city_arc/` | Uma cidade sem fim de colunas hexagonais ocas, tubos dentro de tubos, metal escuro com quinas de neon. O mundo se dobra sem corte: chão (0), teto (1), túnel (2) e esfera (3), um a cada `u_cut` compassos, ou à mão com `u_form`. As colunas são o mapa de notas da colmeia: `u_chord` sobe e acende três vizinhas; `u_voice` e `u_note` desenham o rastro da voz; `u_relief`, `u_rings`, `u_kick_t`, `u_snare_t`, `u_hat_t` e `u_crash_t` são o resto da banda. Referência: uon.visuals |
| `lotus_arc/` | Um lótus de pétalas de neon que nunca para de abrir. Cada anel guarda o que tocava quando nasceu (`u_chord`, `u_play`, `u_level`, `u_kick_t`, `u_snare_t`); `u_rings` anéis por compasso, `u_rush_n` e `u_rush_t` soltam `u_rush` de uma vez, `u_begin: 1` começa de uma centelha, `u_open` abre as taças, `u_fill` escolhe o recheio à mão. As pétalas têm relevo de verdade: aceita `camera:`. Referência: planetzaza.art |
| `crystal_heaven_arc/` | Um voo por portais de cristal rendado sobre dunas de lantejoulas, entre nuvens, até um sol de raios prismáticos (3D, raymarching) |
| `mandala_dive_arc/` | Um mergulho sem fim por portas redondas emolduradas pelas pétalas do lótus; cada mundo guarda o acorde com que apareceu |
| `cosmic_tube_arc/` | Um voo por um tubo que serpenteia, com mandalas, galáxias, planetas, rios de linhas e cometas na parede; `u_pace` é a velocidade, `u_bend` a curva, e a câmera é a do bloco `camera:` |
| `pin_tunnel_arc/` | Dentro de um túnel em anel, com a parede dobrada em estrela torcida e feita de pinos: sai de trás do miolo por uma boca, passa por nós e entra na outra. A parede dá uma volta em `u_turn` compassos e leva a cor junto; cada trecho guarda o acorde e o baixo de quando saiu; o bumbo faz os pinos saltarem, a caixa corre um anel de pinos longos pelo túnel, o crash tira a cor, que volta pelo túnel; `u_roll: 0.25` para vídeo em pé |
| `layer_dive_arc/` | Queda sem fim em poços de camadas finas em 3D: anéis ondulados de lados retos, em vermelho, azul e verde, todos da mesma largura (`u_rings` ciclos no lado curto), cada um um degrau com parede e sombra. Camadas novas sobem do fundo de cada poço, os poços vão para fora e outros se abrem entre eles. Cada camada guarda o acorde de quando saiu; o baixo é a fundura das ondas, a voz a luz, o violão o brilho das beiradas; o bumbo bate a luz, a caixa acende as camadas de uma cor, o chimbal faísca; o crash tira a cor, que volta de dentro dos poços |
| `still_bloom_arc.glsl` | Ilusão de movimento: dez fitas em espiral para cada lado, trançadas, sobre cinza. O desenho fica parado e só a cor corre de dentro para fora de cada fita, entre um contorno claro e um escuro, e a flor parece crescer sem parar; `u_way: -1` ou um crash (`u_flips`) inverte e ela encolhe. O acorde empurra as cores, o bumbo é um anel de luz, a caixa acende os contornos, a voz a força da cor, o baixo a largura das fitas |
| `filament_arc/` | Nuvem de 76 fitas de luz verticais de pontas redondas sobre preto, laranja de um lado e azul do outro. Cada fita é de uma parte da música, do bumbo embaixo ao chimbal em cima: uma nota acende uma delas e a faz escorregar pelo trilho, e a luz corre para as vizinhas. A voz deixa as dela verdes (`u_green`) e o acorde move a divisa das cores. Tem memória (buffer A) |
| `lamp_tunnel_arc.glsl` | Voo pelo meio de um tubo de tiras de espelho com anéis de lâmpadas coloridas (`u_lamps` por anel, `u_mirrors` espelhos por lâmpada), anéis alternados meio passo. As contas e meias-luas entre os anéis são os reflexos das lâmpadas do lado oposto, seguidos de espelho em espelho. Bumbo e caixa acendem anéis alternados, o chimbal os reflexos |
| `zonohedron_arc.glsl` | Vidro com raios seguidos de verdade: icosaedro maciço dentro de uma casca de 24 placas soltas e 6 lâminas, com refração, reflexão interna e separação de cores (`u_rainbow`), luz de estúdio fora do quadro. Uma volta em 4 compassos, sem emenda. Bumbo e crash afastam as placas (`u_open` segura abertas), caixa e voz acendem as luzes de trás, chimbal as bordas, baixo o cristal; `u_tint`/`u_hue` dão cor às luzes |
| `star_dive_arc/` | Mergulho sem fim por anéis de estrelas de 8 pontas, encaixados como escamas: redemoinhos, neon, xadrez dobrado e uma luz que corre. Nasce um anel por tempo (`u_rings`), que guarda o acorde e o baixo daquele instante; a caixa solta do centro um giro que afia as estrelas (`u_snare_t`, `u_snare_n`); o crash tira a cor, que volta do centro; `u_from` e `u_colour`: a abertura (ponto, contornos, preto e branco, cor); `u_drift`: o centro passeia |
| `bloom_garden_arc/` | Flores feitas de flores, sobrepostas como escamas, com o desenho parado: um filme de cores (`u_from`, `u_bars`) corre por todas, do centro para fora (`u_memory`), com os pontos e os miolos adiantados; `u_form` estica os pontos em raios na segunda metade |
| `hive_arc/` | Uma câmera viaja sobre um favo de cera com larvas, mel e tampas. O favo é um mapa das notas: a célula da direita é a quinta, a de cima à direita é a terça maior, então todo acorde maior ou menor são três células que se encostam, acesas por dentro na cor de cada nota. As teclas dão o brilho, o baixo incha as larvas da sua nota, o violão faz todas se mexerem. O bumbo empurra o favo e manda uma luz quente pela cera, a caixa rasga tampas (a cera cresce de volta), a condução brilha no mel, da esquerda para a direita com o compasso, e os tons batem por baixo. `u_bees` traz abelhas e `u_smoke` a fumaça do apicultor. A câmera muda a cada `u_cut` compassos. Cena: `examples/enxame_hive.yaml` |
| `orrery_arc.glsl` | Planetário mecânico em latão, cobre e rubis: dentes pela métrica do compasso, escapamento no chimbal, mola no kick e lentes nos ângulos do acorde |
| `mycelium_arc/` | Micélio bioluminescente (*Physarum* por Reintegration Tracking): colônias nas notas do acorde na roda das quintas, pulso conduzido pelas veias no kick e malha rendada na caixa |
| `lightning_cage_arc.glsl` | Bobina de Tesla e gaiola de Faraday: 12 eletrodos pelas notas (oitava = espessura e frequência do arco), flashover na caixa e blindagem na gaiola ou nas figuras SAM2 |
| `ring_maze_arc.glsl` | Mergulho em labirintos de anéis de ouro, cada um na pupila do anterior: a câmera atravessa um a cada `u_travel` (`progress:` nas voltas à tônica); a distância do acorde até a tônica (roda das quintas) desalinha as portas, e na tônica um caminho reto vai da borda ao olho |
| `opart_corridor_arc.glsl` | Voo por um corredor de op-art que é o compasso visto em perspectiva: um portal por tempo (o do tempo 1 maior e listrado), o chão é uma bateria eletrônica (bumbo, caixa e chimbal, uma laje por semicolcheia) com este compasso e o próximo escritos à frente (`groove:`, `ago: -1`), e cada laje chega à linha branca quando soa; a seção tem a simetria do compasso, e de tempos em tempos o corredor dobra uma esquina. Preto e branco é o ritmo, o arco-íris é o acorde. Cena: `examples/me_diz_opart_corridor.yaml` |
| `iris_reactor_arc.glsl` | Um olho de op-art feito de engrenagens, uma por peça da bateria. Cada anel é uma catraca: fica parado e pula um dente por golpe (bumbo no anel de fora, caixa no do meio e ao contrário, chimbal no de dentro); o dente que chega ao ponteiro, no alto, é pintado, e os últimos ficam atrás dele, apagando. Entre os anéis corre a roda das quintas, com a tônica (`u_key`) no alto: as notas do acorde são arcos nos seus lugares e colorem o campo de fora na direção delas. O baixo abre a pupila, a voz acende o aro em volta dela, o crash manda uma onda de negativo para fora, e a cada compasso os padrões passam para o anel seguinte. Cena: `examples/uni_iris_reactor.yaml` |
| `opart_room_arc.glsl` | Uma sala de op-art com um anel de seção quadrada pendurado no meio, preso por um fecho arco-íris. O fecho torce o anel uma volta a mais a cada compasso e solta tudo quando começa outra frase (`u_phrase`, `u_phrase_at`): o quanto ele está torcido é o ponto da frase em que a música está. Atrás dele, um triângulo de luz por nota do acorde (mais grave, maior; a cor é o lugar dela na roda das quintas, como na íris), que vai até a nota seguinte na troca. O bumbo faz a sala avançar (o anel não muda de tamanho), a caixa troca o preto e o branco das paredes do fundo para a frente, o chimbal acende as quinas, o crash inunda a sala com a cor do acorde, o baixo engrossa o anel, a voz acende a parede do fundo. Cena: `examples/uni_opart_room.yaml` |
| `stained_glass_arc.glsl` | Uma rosácea gótica numa igreja escura, com o sol atrás. As doze pétalas são as doze notas, na roda das quintas, com a tônica no alto. As notas do acorde deixam o sol passar e jogam feixes da sua cor pela nave; as pétalas pequenas guardam o acorde anterior. O bumbo acende o olho do meio, o chimbal anda pela borda, a caixa quebra o vidro em cacos menores até o fim do compasso, o crash põe o sol inteiro na janela, a voz é a poeira que mostra os feixes. Com `u_video` e `channel0: frame`, o clipe é o céu visto pelos vidros. Cena: `examples/uni_stained_glass.yaml` |
| `chord_molecule_arc.glsl` | O acorde como molécula: cada nota que soa é um átomo com o padrão preto e branco da sua classe (maior quanto mais grave), e cada par de notas é ligado por um bastão, o intervalo entre elas. A cor é o tipo do intervalo (oitava branca, quinta e quarta verde-azul, terça maior amarela, terça menor violeta, segunda maior laranja, segunda menor rosa, trítono vermelho) e o comprimento é a raiz dos semitons, o que deixa quatro notas de pé no espaço com as seis medidas certas e a altura de cada átomo na proporção da nota. Acorde maior e menor são imagens espelhadas. Quando se toca outro acorde (`struck:`), as ligações se partem e a molécula velha vai para o fundo, com as duas anteriores; o bumbo faz uma luz correr da fundamental por todos os bastões, a caixa troca preto e branco de dentro para fora e a tensão faz as ligações tremerem. Cena: `examples/me_diz_chord_molecule.yaml` |
| `painting_flight_arc.glsl` | Voo 2.5D por uma pintura parada, pela profundidade dela (canal 1 a pintura, canal 2 o mapa de profundidade, branco perto): a câmera passa por três poses, a pintura nasce do fundo para a frente sobre o quadro de baixo. Cada parte da música mexe numa coisa diferente: um ataque (violão) faz o que está perto saltar e tremer e a câmera mergulhar um pouco; cada nota (piano) manda um anel de luz para dentro e solta vaga-lumes; as cordas trazem a cor (sem elas, `u_pale` a deixa pálida). Cena: `scenes/cerne_lalasha.yaml` |
| `blacklight_cover_arc.glsl` | Uma capa parada sob luz negra, atrás das seis cordas de um violão (canal 1 a capa, canal 2 o mapa de profundidade, branco perto; a câmera de três poses do `painting_flight_arc`). Cada parte da banda mexe numa coisa: o bumbo faz a figura saltar (`u_k0`, `u_k1`), a caixa acende a tinta neon e separa as cores (`u_s0`, `u_s1`), a condução solta purpurina na figura (`u_r0`, `u_r1`), o crash é um clarão (`u_flash`) e o violão acende e ondula as cordas (`u_strum`, o nível dele). Com a luz baixa (`u_light_a`, `u_light_b`) só a tinta neon e as cordas aparecem. Onde a vista é mais larga que a capa, ela continua como o próprio reflexo, borrado (`u_blur`, `u_dim`); o título, tirado da capa com `tools/lift_lettering.py`, fica fixo num canto (canal 3, `u_title_x`, `u_title_y`, `u_title_w`). Cena: `scenes/as_vezes_eh_tarde_capa.yaml` |
| `origami_arc.glsl` | Dobradura cinética em papel *washi* sob luz rasante: respiração auxética por compasso, Miura-ori no maior, Ron Resch no menor, dobras reversas em tétrades, torção quiral na tensão e inversão bistável no kick |

Um shader só responde a um `uniforms:` se o usar: para ligar um botão num shader
baixado, salve a cópia `_arc` e troque uma constante pelo uniform.
