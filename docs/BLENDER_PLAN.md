# Plano: o ARC dirige uma cena do Blender

**Objetivo:** montar a cena em 3D no Blender (personagens, cenário, câmera e as telas onde os shaders desenham). A música move a cena, e o vídeo que sai do Blender vira uma camada do clipe no ARC.

**Projeto de teste:** o mini clipe da Khapiwara, com a capivara baterista tocando as notas do MIDI da bateria. Ele mora em `F:/workspace/labs/capybara-drummer/capybara_drummer.blend` (Blender 5.2.4, toon, Rigify).

---

## Como funciona, em três passos

1. **No Blender** você monta a cena: a capivara, a bateria, a floresta e a câmera. As telas onde o ARC vai desenhar levam no nome do material o prefixo `ARC_screen_`.
2. **O ARC ouve a música e calcula o movimento.**
   - O relógio é a música. O quadro *f* do Blender corresponde ao segundo `início + f/fps` da canção.
   - A mão sobe antes da nota e desce no quadro exato dela. Num render a música já é conhecida inteira, então dá para preparar o golpe antes.
   - O ARC escreve isso numa trilha de animação própria dentro do `.blend` e põe lá também o áudio do trecho e marcadores de compasso, seção e acorde.
   - Ao abrir o Blender, a capivara já está tocando. Dá para animar a câmera ouvindo a música e vendo os compassos na linha do tempo.
3. **O ARC manda o Blender gerar os quadros do trecho** e usa o resultado como camada. A camada vai normalmente no BG, com as camadas do ARC por cima.

## O que o ARC já tem e serve

- **Trilhas:** por dentro, o ARC já empilha quantos grupos quiser (`source: group`, `core/video/track_fx.py`). O BG e o FG são só os dois que a janela Arrange mostra (`core/arrangement.py`).
  - O Blender pode gerar a capivara separada da floresta, cada uma num *view layer*. Isso já entrega a ideia de trilhas: floresta no BG, capivara no FG e efeitos do ARC entre as duas.
  - Não precisa refatorar o BG agora. Se o mini clipe pedir mais de duas trilhas, a mudança fica na janela Arrange, porque o motor já aceita.
- **Sinais da música (`_knob` em `core/video/layers.py`):**
  - `hits:` e `before:` dão a antecipação do golpe.
  - `adsr:`, `progress:`, `chord:` e `bar:` também servem.
  - Cada um é uma curva `tempo → valor`. Basta amostrar a curva a cada quadro e entregá-la ao Blender.
- **Vídeo externo como camada:** o `source: footage` já lê vídeo e imagem com alpha e recorte. A camada do Blender reaproveita essa leitura.
- **Render externo com cache:** o `repaint` (ComfyUI) já roda fora do ARC e guarda o resultado. O Blender segue o mesmo padrão.

## Decisões que assumi (é só dizer se quiser outra)

| Pergunta | Assumi | Alternativa |
|---|---|---|
| Música do teste | Um trecho da **Me diz** (Marco confirmou), que já tem o MIDI da bateria e a transcrição. Troca pelo single novo quando os stems estiverem prontos. | — |
| Ver a capivara tocando no Blender | **Sim** (Marco confirmou). O ARC grava uma trilha "ARC" no `.blend`, com som e marcadores, e só regrava essa trilha, nunca a sua animação. | — |
| Shader nas telas | **Colado depois do render** (Marco confirmou): o Blender diz onde está a tela em cada quadro e o ARC pinta o shader ali. Trocar o shader aparece na hora, mas a luz da tela não ilumina a cena. Podem ser várias telas, cada uma com a sua camada do ARC. | Dentro do Blender, como textura que ilumina (cada mudança exige gerar o vídeo de novo) |
| Personagens | **A baterista e a capivara do violão** (Marco decidiu; violão em `assets/guitar/guitar.glb`). O lado do Blender fica com a sessão "Blender MCP server setup", pelo contrato de nomes abaixo. | — |

## Contrato de nomes (o que o ARC procura no `.blend`)

| Nome | O que é |
|---|---|
| `ARC_hit_<peça>` | Empty onde a **ponta da baqueta** toca cada peça: `snare`, `tom1`, `tom2`, `floor_tom`, `hihat`, `ride`, `crash`; `kick` é onde o batedor toca a pele |
| `ARC_cymbal_crash`, `ARC_cymbal_ride`, `ARC_hihat_top`, `ARC_kick_beater` | As peças que balançam, com origem no pivô, girando no **X local**. Num prato, X negativo baixa a borda do lado de quem toca; no batedor, X positivo o leva à pele |
| `ARC_strum_top`, `ARC_strum_bottom` | Onde fica o **pulso** (o controle `hand_ik`) no começo e no fim da batida, de cima da 6ª corda até abaixo da 1ª |
| `ARC_fret_nut`, `ARC_fret_12` | Onde fica o pulso na pestana e na casa 12; o ARC interpola as casas entre os dois |
| `Camera_9x16` | A câmera vertical dos clipes |
| material `ARC_screen_<nome>` | Uma tela onde o ARC pinta, com UV de 0 a 1 |
| Rigs (Rigify): `hand_ik.X`, `chest`, `torso`, `head`, `foot_fk.X`; na guitarrista também `foot_ik.X` e `foot_heel_ik.X` | O que o ARC anima. **Sem constraints em `chest`, `torso`, `head` e `shoulder.X`**: o ARC gira e inclina o `chest` em torno da cabeça dele, e na guitarrista desloca o `torso` (metros nos eixos do rig: o lado esquerdo dela é +X, a frente é −Y) |
| `thigh_parent.X` da guitarrista: `IK_FK = 0`, `IK_Stretch = 0` | **Pernas em IK, sem esticar:** o pé fica onde o `foot_ik` está quando o quadril se desloca. `foot_heel_ik` girando + no X local ergue o calcanhar, com o pé apoiado na ponta |
| `ORG-upper_arm.X`, `ORG-forearm.X` | O ARC lê os dois: a cabeça do primeiro é o ombro, e a soma dos comprimentos é o braço |
| `upper_arm_ik_target.X` (o polo) e a pose de repouso das patas | O ARC mantém a pata virada contra o `ORG-forearm.X` como ela está no repouso, e calcula o cotovelo pelo ombro, pulso e polo. **O repouso tem que ser uma pata natural:** perto do bind em relação ao antebraço, segurando a baqueta ou o violão com a pata fechada |
| shape key `ARC_blink` nas malhas do rig (o rosto pendurado num osso conta) | 0 = olhos abertos, 1 = fechados. O ARC pisca ao acaso |
| shape keys `ARC_ear_L` e `ARC_ear_R` nas malhas do rig (opcional) | 1 = orelha dobrada para baixo, −1 = para cima. O ARC as balança com a cabeça (`life:`) |
| `upper_arm_parent.X`: `IK_Stretch = 0`, `pole_vector` ligado | **O braço não estica.** O ARC mantém o pulso a ~0,8 do braço do ombro e o cotovelo dobra para o polo. Na baterista as mãos têm pai Root (`IK_parent = 1`); na guitarrista, Chest (`4`), para acompanhar o violão quando o tronco balança |

---

## Fases

Status em 05/11/2026, madrugada. Tudo testado na cena real (tag `v2-arc-f0` do lab) com 8 compassos da Me diz.

### F0 · Preparação ✅
- [x] **A cena (sessão "Blender MCP server setup", commit 35f1397, tag `v2-arc-f0`):**
  - pontos de batida;
  - pratos e batedor separados, com pivô;
  - capivara do violão (`Capybara_guitar_rig`, canhota como a baterista);
  - `Camera_9x16`;
  - painel `Screen_painel` com o material `ARC_screen_painel`.
  - O passo a passo está em `tools/prepare_arc.py`, no lab.
- [x] **Blender sem janela a partir do ARC** (`core/blender/run.py`):
  - **Causa da espera de 3 min:** o drive H: é o Google Drive para Desktop, que está travado. O Blender consulta todos os drives ao iniciar, ao abrir um arquivo e ao sair, e cada consulta ao H: leva ~183 s até falhar. Reiniciar o Google Drive deve resolver; isso é com o Marco, o ARC não mexe.
  - **Contorno:** um *worker*, um Blender que fica de pé em `render_output/blender/.worker-live`.
    - Mantém a cena aberta entre os trabalhos e só reabre se o `.blend` mudar no disco.
    - Recarrega o `arc_bridge.py` a cada trabalho, então mudar o código não exige reiniciar o Blender.
    - Fecha sozinho depois de 30 min parado.
    - O primeiro render do dia paga ~3 min para subir e mais ~3 min para abrir a cena; os seguintes começam na hora.

### F1 · Ida e volta ✅
- [x] **`tools/blender/arc_bridge.py`** roda dentro do Blender e usa só `bpy` e a biblioteca padrão. Modos:
  - `render`
  - `perform`
  - `inspect`
  - `script` (para os testes)
- [x] **Camada `source: blender`** (`core/video/blender_layer.py`):
  - registrada em `LAYER_SOURCES` e no catálogo, na categoria "Stage";
  - mostra o progresso na barra do ARC Studio, e o Stop do preview para o Blender.
  - **Cache por quadro** em `render_output/blender/<cena>_<chave>/`:
    - um quadro só é refeito se mudou o que aparece nele (o `.blend`, a câmera, o tamanho ou o movimento naquele quadro);
    - recompor o vídeo com os quadros prontos leva 34 s.
- [x] **Tempo medido:**
  - 1º quadro: ~30 s, compilando shaders;
  - depois, ~0,45 s por quadro em 480×854;
  - mapa das telas: ~0,27 s por quadro;
  - 8 compassos (515 quadros): 4 min de Blender.

### F2 · A música dentro do Blender ✅
- [x] **`core/blender/motion.py`:** cada canal amostrado a cada quadro, com qualquer knob (`drive:`), os músicos e os marcadores de compasso, seção e acorde.
- [x] **`python blender_perform.py`** (mesmos argumentos do `clip_generator.py`) grava no `.blend`:
  - a trilha NLA "ARC";
  - o áudio no sequencer, com o quadro 0 no início da música;
  - os marcadores.
  - A animação feita à mão fica por cima e não é tocada. Feche o `.blend` no Blender antes de rodar.

### F3 · A baterista ✅ (primeira versão)
- [x] **Quem toca o quê:** canhota (`handed: left`), com caixa na mão direita, o resto na esquerda e duas notas juntas em mãos diferentes. Rulo rápido alterna as mãos.
- [x] **O golpe:** a ponta da baqueta cai no quadro da nota. A baqueta sobe antes (mais alto quanto maior a velocity e quanto mais tempo até a próxima nota) e espera um pouco acima entre as frases. Desde a F7 o golpe vem do punho e o corpo acompanha.
- [x] **Secundário:**
  - o pé do bumbo e o batedor, que chega à pele em 59,8°;
  - o pé do pedal do chimbal;
  - os pratos balançam e assentam;
  - o tronco cai no tempo e a cabeça acena.
- [x] **Testes sem Blender:** `tests/test_blender.py`.
- [ ] **A ajustar olhando o vídeo:**
  - altura e ângulo do golpe;
  - o sentido do tornozelo nos pedais, que ainda não foi conferido;
  - na `Camera_9x16`, a capivara do violão fica na frente da baterista e esconde as mãos dela; isso é enquadramento.

### F4 · Telas ✅
- [x] O material `ARC_screen_<nome>` sai num segundo render, um mapa de 16 bits: u, v, qual tela e o que está na frente.
- [x] Na camada `blender`, `screens: {painel: <qualquer camada do ARC>}` é desenhado e colado pela posição do mapa. Trocar o shader não renderiza o Blender de novo.
- [ ] Opcional: multiplicar pelo sombreamento do Blender.

### F5 · Capivara e cenário em trilhas separadas ✅
- [x] **No ARC:** `view_layer:` e `transparent: true` na camada `blender`, com o céu vazado e as camadas de baixo aparecendo.
- [x] **No `.blend`** (sessão do Blender, `tools/arc_view_layers.py`, commit db13d50):
  - `fundo`: só o cenário;
  - `personagens`: a banda, com o cenário como holdout;
  - `ViewLayer`: tudo.
- [x] **`examples/me_diz_capivaras_trilhas.yaml`:** floresta no BG com um shockwave no bumbo e a banda no FG, sem o efeito.
- Limitação: a sombra de contato da banda no chão se perde, porque o EEVEE não tem shadow catcher.

### F6 · A capivara do violão ✅ (com substituto)
- [x] **Batida:** com a mão esquerda (canhota), para baixo no tempo e para cima no contratempo. Duas batidas seguidas no mesmo sentido voltam por fora das cordas.
- [x] **Braço:** a mão direita desliza até a casa do acorde (`chord:` da transcrição) e chega junto com ele.
- [ ] **Falta:** trocar `strums: {track: e-piano}` pelo stem do violão do single (`strums: {audio: ...}`).

### F7 · Rig e corpo (05/11, tarde): o braço deixa de ser borracha
O Marco viu o vídeo: "estátuas com o braço mole". Medido no take de 8 compassos:
- o `IK_Stretch` estava em 1 nos quatro braços. O braço esquerdo da baterista passava o take esticado a 2,35× o comprimento, e o cotovelo nunca dobrava;
- na pose de repouso, a baqueta esquerda aponta **para cima**. O ARC segurava a baqueta como no repouso, então a mão ia até ~25 cm abaixo da peça para a ponta tocar nela;
- a bateria está longe das patas. Ombros a 1,52 m, caixa a 0,82 m, braço de 0,52 m: com o corpo reto, só a caixa e o surdo ficam ao alcance de braço + baqueta.

- [x] **No ARC** (`arc_bridge.py`, `RENDER_VERSION = 2`):
  - **mira:** a baqueta aponta para a peça vista do ombro, inclinada para baixo no ângulo que deixa o pulso a ~0,8 do braço;
  - **golpe de punho:** o punho gira a baqueta 50° e a mão sobe só 5 cm;
  - **canal `body`:** o `chest` gira (até 30°) e inclina (−6° a 24°) em direção ao que as mãos tocam. Os ombros são medidos no próprio rig numa grade de giros e inclinações, e o movimento é suavizado em 0,15 s, chegando antes do golpe distante;
  - **guitarrista:** o tronco mergulha no tempo, balança de lado uma vez por compasso e a cabeça acena;
  - antes de cada movimento, tudo o que o ARC moveu volta ao repouso, inclusive os pratos;
  - o cache passa a contar os vizinhos que a suavização alcança, e a camada calcula o movimento com 1,5 s de margem.
- [x] **No `.blend`** (sessão do Blender, commit 90b9c36 do lab):
  - `IK_Stretch = 0`; polos ligados com pai Chest;
  - rigs regenerados, com as articulações do braço direito dentro da malha;
  - as duas baquetas seguras igual (0,383 m do punho à ponta);
  - pesos e `Preserve Volume`;
  - mãos da guitarrista com pai Chest;
  - bateria trazida para perto dela: bumbo +0,20 m, tons +0,40 m, ataque num braço de girafa, caixa, chimbal e surdo mais perto e mais altos.
- [x] **No ARC, depois disso:**
  - surdo e condução só com a mão que conduz (a outra não alcança);
  - a baqueta pode apontar até 20° para cima (o ataque fica acima do ombro);
  - a guitarrista rola o ombro da palhetada 22° para a frente (`hunch`);
  - o `ARC_rest` de um objeto sem trilha "ARC" é esquecido, porque a pose atual é o repouso (os rigs regenerados).
- [x] **Medido no take de 8 compassos:**
  - nenhum braço estica (máximo 0,99×) e nenhuma mão fica aquém do controle;
  - punho a 0,81 do braço (mediana) na mão esquerda e entre 0,70 e 0,81 na direita;
  - guitarrista: 0,91 na palhetada e entre 0,68 e 0,76 no braço do violão;
  - pontas nas peças: 0,0 cm;
  - o tronco gira até 22° para o chimbal e quase não inclina.
- [x] Performance nova gravada no `.blend` (quadros 1080–1593).
- [x] Render 16:9: a guitarrista ficou boa. A baterista ainda lê como estátua: os tons, na altura do peito, escondem as mãos e as baquetas, e o ataque no braço de girafa cobre o queixo dela.
- [x] **Mira refeita** (a análise da sessão do Blender achou o defeito):
  - **De onde a baqueta aponta:** antes era do ombro, e o punho da mão que cruza caía na linha do pescoço, sob o focinho. Agora aponta de um ponto 35 cm à frente do meio dos ombros.
  - **Ângulo e punho:** a baqueta prefere 15° para baixo. O punho fica entre 0,45 e 0,96 do braço e pelo menos 35 cm à frente dos ombros, fora do peito e da barriga (`_hold` na ponte; `aim: {prefer, front, clear, fold, most}`).
- [x] **Viagem em arco:** entre duas peças, a ponta faz um arco em volta do ponto à frente do peito, em vez de cortar em linha reta pela frente do rosto (`_around`).
- [x] **Encenação** (sessão do Blender, commits 0dea12d e 4f98ea2 do lab, decididos por mim e reversíveis pelo git):
  - ataque e condução fora de cima das outras peças, para o golpe não passar por baixo deles;
  - condução reduzida a 0,7;
  - câmeras giradas em volta do alvo (a `Camera` 7° para a esquerda dela, a 9:16 8° para o outro lado; commit 5548f98), para a mão direita sair de trás do ataque. Em ~13% dos quadros a ponta da baqueta direita ainda some atrás do ataque, na subida do golpe na caixa, como em vídeo de bateria de verdade.
  - Medido na gravação final: nenhum prato cobre o rosto e as duas mãos ficam à vista.
  - A `Camera` 16:9 chegou a 0,8 da distância, com lente de 15 mm (commit 88c358d), para a banda voltar a encher o quadro.
- [x] **Vídeos:**
  - `render_output/me_diz_capivaras_c18_v3.mp4` (9:16);
  - `render_output/me_diz_capivaras_trilhas_c18_v3.mp4` (duas trilhas);
  - `render_output/me_diz_capivaras_wide_c18_v4.mp4` (16:9).
  - Na 9:16, com a câmera mais alta, a faixa dos medidores cobre o alto do painel.

  O que valia antes desses ajustes:
  - **Chimbal remoto à esquerda:** o pedal continua no pé direito e as baquetas param de cruzar. A L faz chimbal, condução, ataque e tons; a R, de braço curto, só a caixa (`reach: {R: [snare]}`), que sobe para ~1,3 à frente à direita.
  - **Altura do kit:** fica na altura do peito, porque é o que o braço curto alcança com o punho à frente da barriga.
  - **Câmeras:** ~18° acima, com o ataque fora do rosto.
  - **Critério:** cada peça com θ entre 5 e 30° e d ≤ 0,9 do braço; pontas e mãos visíveis (ray cast) nos quadros 1097, 1126, 1200 e 1302 nas duas câmeras; nenhum prato no rosto.
- [ ] Depois: renderizar os dois vídeos de novo e ajustar `comfort`, `pitch` e o `share` do corpo olhando o vídeo.

### F8 · Balanço e batida (05/11, noite)
O Marco: "não tem movimento de corpo. essa música tem um shuffle". Ele pediu que a guitarrista se balance de um lado para o outro no tempo, sem uma inclinação tosca. A perna deve subir e descer conforme serve de apoio, e o corpo deve mostrar esforço e inércia. Depois disso, a mão batendo no violão.

- [x] **Balanço com troca de peso** (`sway:` em `core/blender/guitarist.py`; substitui o `groove`, o `sway` e o `nod`, que eram só rotações):
  - **Quadril:** é uma massa numa mola que a perna de apoio empurra de um pé para o outro, um pé a cada 2 tempos, o esquerdo no 1. Ele sai 0,4 s antes do tempo, depois de pesar um instante no pé velho, chega no tempo, passa um pouco e assenta. Desloca ±7 cm (até 8,4 no repique), afunda ao passar entre os pés, inclina 4° subindo do lado do apoio e gira 3° para ele.
  - **Peito e cabeça:** são pêndulos que a aceleração do quadril balança. Ficam para trás quando ele sai e passam quando ele para. Os ombros inclinam contra o quadril (contrapposto). A cabeça quase nivelada atrasa mais.
  - **Shuffle:** em todo tempo o corpo afunda e sobe no oitavo atrasado, e peito e cabeça cedem com isso. O swing é medido nas notas da bateria (`swing: {track: drums (midi)}` dá 0,63 neste take).
  - **Pé livre:** o calcanhar sobe quando o peso sai. O pé sai do chão (4 cm) quando o peso chega no outro e volta a apoiar meio tempo depois, ainda com o calcanhar erguido.
  - Tudo é calculado desde o começo da música, então qualquer trecho pedido se move igual.
- [x] **Ponte:**
  - canal `move`: desloca uma parte nos eixos do objeto (`side`, `front`, `rise`, em metros da cena);
  - `rotate` aceita `axis: side|front|up`, aplicado antes da pose de repouso. Assim, a cabeça, que descansa virada 75°, rola no eixo do corpo. Os eixos X, Y e Z continuam como antes.
- [x] **No `.blend`** (sessão do Blender, commit 0b983d6 do lab): pernas da guitarrista em IK sem stretch, com os controles do pé no repouso.
- [x] **Batida que não para** (`strum_path`):
  - **Movimento:** a mão segue os oitavos como a de um violonista. Desce pelas cordas em cada tempo e sobe no oitavo do shuffle, passando metade do vão além delas (`over`) e virando ali.
  - **Notas:** cada batida soa onde cai, presa ao oitavo mais perto. Num oitavo sem batida, a mão passa 3 cm fora das cordas (`away`). Depois de 2 tempos sem nada (`quiet`), descansa logo abaixo das cordas.
  - **Substituto:** no trecho do take o e-piano não toca. Até chegar o stem do violão, o substituto passou a ser o shuffle do chimbal e do ride (`strums: {track: drums (midi), notes: [42, 46, 51]}`).
- [x] **Medido no take de 8 compassos** (em memória, pernas em IK):
  - pé de apoio parado (deriva 0,1 cm);
  - pernas entre 0,87 e 0,98 do comprimento;
  - quadril inclina ±4,8° e gira ±3,6°; peito inclina ±6,7°;
  - a mão da batida cruza o ponto das cordas com erro de 0,0 cm em cada batida e nunca fica aquém do controle.
  - Com 5 cm de afastamento, o braço chegava a 1,02 do comprimento nas passadas sem som abaixo das cordas. Com 3 cm, no `.blend` gravado: braço até 0,99, pernas até 0,97, ponta do pé livre até 4 cm do chão.
- [x] **Vídeos:**
  - `render_output/me_diz_capivaras_c18_v5.mp4` (9:16);
  - `render_output/me_diz_capivaras_trilhas_c18_v5.mp4` (duas trilhas);
  - `render_output/me_diz_capivaras_wide_c18_v5.mp4` (16:9).
- [ ] **Falta:** a mão gira o punho na batida (hoje ela varre sem girar), se o Marco achar que falta.

### F9 · Patas, caixa, violão maior e piscadas (05/11, noite)
O Marco viu o v5: "a capivara batera não está batendo a baqueta na caixa, a mão das duas estão bizarras e deformadas. aumente o violão 20%. faça com que pisquem os olhos de vez em quando aleatoriamente".

O que foi medido:
- **Caixa:** a ponta da baqueta direita cai no ponto da caixa (0,0 cm, pele 0,7 cm acima). Mas o ataque fica bem na frente da caixa e da pata direita nas duas câmeras: a batida acontece atrás do prato.
- **Patas:** o rig não tem dedos.
  - No repouso, cada pata está 72–115° fora do bind em relação ao antebraço, com 23–80° de torção. A baqueta corre ao longo do osso da mão, então o punho foi dobrado para apontá-la.
  - A ponte ainda girava a mão para a baqueta sem olhar o antebraço: o punho esquerdo da baterista chegava a 167° fora do repouso.
  - Atenção ao medir: mutar a trilha ARC deixa a pose do último quadro avaliado. O repouso verdadeiro é o `put_rest_back` de `ARC_rest`.

- [x] **Ponte** (`RENDER_VERSION = 3`):
  - **`wrist` no `reach`:** depois de tudo chaveado, a ponte toca o rig quadro a quadro e vira cada pata com o antebraço que o IK pôs, como no repouso (`settle_wrists`). A baqueta então aponta a peça com a menor dobra a mais do punho, e o golpe vem por cima.
  - **Mira:** com `wrist`, a baqueta pode girar até 60° em volta da vertical (`aim.turn`). A mira prefere os jeitos em que a pata dobra menos de `free` (10°) fora do repouso. O cotovelo é calculado pelo ombro, pulso e polo e bate com o IK em menos de 1 cm. O alcance do braço continua valendo primeiro. `aim.side` (metros) põe o ponto de onde a baqueta vem para o lado da própria mão, e ela entra atravessada, com o cotovelo aberto; a mira de uma mão só vai em `hands: {R: {..., aim: {side: 0.1, turn: 0}}}` (a caixa no meio, na cena das capivaras).
  - **Canal `shape`:** o valor de uma shape key nas malhas do objeto (ele, os filhos, as que a armature deforma).
  - O passe das patas toca só os rigs: as malhas de que eles não dependem ficam desligadas durante o passe. Isso soma ~2 s ao `apply_motion` de 514 quadros (~10 s no total).
  - **A baqueta é medida a partir do pulso real** (o fim do antebraço), não do controle. No repouso salvo, o `hand_ik.R` fica ~3 cm além do alcance, e a ponta errava a caixa em 4,1 cm. A chave em `ARC_rest` passou a ser `stick:`.
  - **`put_rest_back`** recoloca as mãos (guardadas como matriz no mundo) só depois que o peito volta ao repouso. Antes, num worker que já tinha aplicado um movimento, as mãos da guitarrista voltavam com 13–15° de erro.
- [x] **Guitarrista:** as duas patas viram com o antebraço (`wrist:` em `core/blender/guitarist.py`) em vez de ficarem paradas enquanto o braço percorre as cordas e o braço do violão.
- [x] **Piscadas** (`core/blender/face.py`, `blink:` em qualquer performer):
  - uma a cada 2–6 s ao acaso, 15% delas duplas;
  - fecha em 0,07 s, fica 0,04 s fechada e abre em 0,14 s;
  - a semente é o nome do rig, então as duas não piscam juntas, e qualquer trecho pisca igual.
- [x] **Boca que canta** (`core/blender/face.py`, `sing: {audio: <stem da voz>}` em qualquer performer; ligada na Uni):
  - a abertura sai do volume do stem, das quedas entre as sílabas e da vogal (aberta ou fechada); no silêncio a boca fecha;
  - usa as formas `ARC_mouth_shut` e `ARC_mouth_open` do rosto e do corpo (o queixo desce junto), feitas por `tools/build_face.py` do lab (`add_mouth`), que também completa a boca do outro lado do rosto.
- [x] **No `.blend`** (sessão do Blender, commits 4da70f3, a3ad6fc e a03bf4f do lab):
  - **Patas:** cada uma virou um punho fechado com malha própria, rígido no `DEF-hand`. A mão antiga foi cortada do corpo, e o pulso aguenta ±40° de dobra. No repouso, a pata fica exatamente no bind em relação ao antebraço.
  - **Pegada de martelo na baterista:** a baqueta sai do punho a ~76° do antebraço, para o chão. A pegada de 31° pedia 63–73° de dobra para chimbal, condução, tons, surdo e caixa: kit na altura do peito, braços curtos e barriga redonda deixam o cotovelo baixo e o antebraço subindo. Com 76°, a mira pede 23–33°.
  - **Guitarrista:** o punho envolve o braço do violão, e a mão da batida segura uma palheta nova (`Guitar_pick.L`). Os alvos do violão continuam sendo onde fica o pulso.
  - **Violão:** escala de 0,758 para 0,909, com pivô na boca, as costas encostadas na barriga e a pose do violão ajustada para a palheta alcançar.
  - **Piscada:** `ARC_blink` nos dois rostos. Uma pálpebra desce sobre o olho; `Blink_25/50/75` são formas intermediárias movidas por driver.
  - **Ataque:** a 0,7 do tamanho, em (0,245; −0,298; 1,50), sobre os tons. A caixa, os 30 cm acima dela e a baqueta direita no golpe ficam 100% à vista nas duas câmeras.
  - **9:16:** reenquadrada para caber o violão maior: lente 39,75, shift (−0,009; 0,046).
- [x] **Golpe:** o punho gira até 40° (era 50°) e a mão sobe 7 cm (eram 5), para caber no ±40° que as patas aguentam.
- [x] **Medido no take de 8 compassos** (performance gravada sobre o a03bf4f):
  - pontas nas peças com erro de 0,0 cm nas duas mãos;
  - mão da batida nas cordas com erro de 0,0 cm;
  - patas da baterista contra o antebraço: L mediana 20° e máximo 31°; R mediana 40° e máximo 57°, já com o golpe;
  - guitarrista: 0°;
  - alcance até 0,97 do braço na baterista e 0,88 na guitarrista.
  - A mão direita bate a caixa com a baqueta quase plana (3–5° para baixo), por falta de alcance.
- [x] **Vídeos v6:**
  - `render_output/me_diz_capivaras_wide_c18_v6.mp4` (16:9);
  - `render_output/me_diz_capivaras_c18_v6.mp4` (9:16);
  - `render_output/me_diz_capivaras_trilhas_c18_v6.mp4` (duas trilhas).

### F10 · Vida (22/12)
O Marco: "voce consegue melhorar o movimento das capiwaras no geral pra dar mais vida?". Medido antes: a cabeça da baterista andava 2 cm e dava um tranco de um quadro em cada tempo; a da guitarrista ficava nivelada; nenhuma das duas olhava para lugar algum.

- [x] **`life:` em qualquer performer** (`core/blender/life.py`, desligado por padrão):
  - **Corpo da baterista:** o peito afunda no tempo, sobe no oitavo do shuffle e vai de um lado para o outro. O quadril fica no banco. Substitui o `groove` e o `nod`.
  - **Prato de ataque:** o corpo abre antes da batida e desce com ela.
  - **Cabeça:** acompanha a música, mais no 2 e no 4, e olha em volta. No fim de cada 4 bares as duas olham uma para a outra. Um giro largo vem com uma piscada.
  - **Orelhas:** balançam com a cabeça e dão uma mexida de vez em quando.
  - **Pé do chimbal:** marca o tempo quando não tem nota.
  - **Mãos entre as notas** (`hands`): antes, a ponta da baqueta ficava pregada no ar até a próxima batida (0,06 cm por quadro). Agora ela quica depois do golpe, balança no tempo, vai com o corpo atrasada, e cada espera tem a sua altura. Tudo isso zera no quadro da batida.
- [x] **Ponte:** `loose` no canal `body` (o peito se move e os ombros são contados, então a baqueta continua caindo na peça).
- **Limite do modelo:** só um olho é desenhado. A cabeça da baterista vai de −12° a 20° e a da guitarrista até −15°; além disso, aparece o lado sem olho.
- [ ] A cena da "Uni" na floresta ainda não usa o `life:` (a do palco de LED usa).

### F11 · A banda em outro cenário (27/12)
- [x] `hide:` tira coleções da imagem só na memória (o `.blend` não muda), `lens:` e `shift:` trocam a lente do render, `lit:` ilumina os personagens com a imagem que está atrás deles.
- [x] `scenes/uni_capivaras_led_stage.yaml`: as duas no palco de LED (`u_band` em `led_stage_arc.glsl`).

### Depois, se fizer falta
- [ ] Janela Arrange com mais de duas trilhas (o motor já aceita).
- [ ] Tela "dentro do Blender" (textura que ilumina a cena) para a versão final.
- [x] **A mesma câmera no Blender e num shader 3D:** o bloco `shots:` move as duas (`{shot: .., part: x}` nos uniforms). Falta só ler uma câmera animada à mão no Blender.

---

## Riscos

- **Tempo de render:** o toon usa EEVEE, porque o Shader to RGB não funciona no Cycles.
  - Medido: ~0,45 s por quadro em 480×854, mais ~0,27 s por quadro de mapa quando há telas.
  - O worker esconde a espera do drive H:, mas só depois do primeiro trabalho do dia.
- **GPU:** o EEVEE usa a 4090, que costuma estar ocupada. Confiro o `nvidia-smi` antes de cada render.
- **Gravar no `.blend` muda o arquivo,** e o cache de quadros está ligado ao arquivo: depois de um `blender_perform.py`, o próximo render refaz os quadros.
- **Enquadramento vertical:** na `Camera_9x16`, a capivara do violão tapa a baterista. Vale reposicionar uma das duas ou a câmera.
