# Monitoramento do FAQ por usuário (E07.027)

## Visão geral

O FAQ é o botão **"Perguntas Frequentes"** do chat. Ele abre um modal com as perguntas mais frequentes **do próprio usuário**, tiradas do histórico salvo de conversas. Clicar numa pergunta a envia ao chat.

- O FAQ só aparece para **usuários logados**, porque o histórico só existe para eles.
- Esta história também monitora o uso do FAQ: quem abre, o que é exibido, o que é escolhido e quanto tempo o modal fica aberto. Os dados servem para análise e respeitam a política de dados desta página.
- A consulta do monitoramento é feita **só pela API**, por perfis autorizados. Nesta sprint não há tela.

| Peça | Onde |
|---|---|
| Catálogo de eventos (registro único) | `faq/catalogo.py` |
| Configuração e validação | `faq/configuracao.py` |
| Pseudonimização do usuário e id da pergunta | `faq/identidade.py` |
| FAQ por usuário (histórico) | `faq/historico.py` (reusa `recadastramento/fontes.py`) |
| Ingestão, validação e allowlist | `faq/coleta.py` |
| Saúde da coleta (heartbeat e contadores) | `faq/saude.py` |
| Consulta e indicadores | `faq/consulta.py` |
| Retenção e rotinas | `faq/retencao.py`, `faq/expurgar.py` |
| Permissões | `faq/permissoes.py`, `faq/conceder_permissao.py` |
| Endpoints | `faq/api.py` (incluído em `api.py`) |
| Frontend | `SB100-Front-Squad5/src/app/faq/` |

**Pronto para o FAQ global:**
- todo evento tem `escopo` (`usuario` hoje, `global` no futuro) e `versao_schema`;
- o `pergunta_id` é o mesmo para a mesma pergunta em qualquer usuário, então o ranking global não exige retrabalho.

## Catálogo de eventos

**Versão do schema:** `versao_schema = 1`. O backend só aceita as versões em `VERSOES_SCHEMA_ACEITAS`; qualquer outra é rejeitada com o motivo `versao`. Mudança incompatível de campos = nova versão.

### Campos comuns (obrigatórios em todo evento)

| Campo | Tipo | Descrição |
|---|---|---|
| `evento_id` | uuid | id único do evento; reenvio com o mesmo id é ignorado (idempotência) |
| `evento` | texto | nome do evento no catálogo |
| `versao_schema` | inteiro | versão do schema (hoje `1`) |
| `escopo` | `usuario` \| `global` | origem do FAQ exibido |
| `sessao_faq_id` | uuid | identifica uma abertura do modal; liga os eventos do front ao `faq_lista_servida` do back |
| `ocorrido_em` | data ISO-8601 com fuso | instante no cliente. Aceito até 5 min no futuro e não antes do início da retenção |

O servidor acrescenta:
- `origem`: `front` ou `back`;
- `usuario_ref` e `modo_id_usuario` (ver Política de dados);
- `recebido_em`: relógio do servidor, base dos filtros de período e da retenção.

### Eventos

| Evento | Origem | Gatilho | Campos específicos (obrigatório?) |
|---|---|---|---|
| `faq_aberto` | front | clique no botão Perguntas Frequentes (modal aberto) | — |
| `faq_lista_servida` | back | `GET /faq/perguntas` respondeu 200 | `quantidade_itens` inteiro 0..100 (sim), `lista_vazia` booleano (sim) |
| `faq_lista_falhou_servidor` | back | erro ao montar a lista em `GET /faq/perguntas` | `codigo_erro` `erro_banco` \| `erro_interno` (sim) |
| `faq_lista_carregada` | front | lista recebida e exibida no modal | `quantidade_itens` (sim), `lista_vazia` (sim) |
| `faq_lista_falhou` | front | erro de rede, HTTP ou formato ao carregar a lista | `codigo_erro` `rede` \| `http_4xx` \| `http_5xx` \| `resposta_invalida` \| `timeout` (sim) |
| `faq_pergunta_selecionada` | front | clique numa pergunta (ela é enviada ao chat) | `pergunta_id` hash hex de 64 caracteres (sim), `posicao` inteiro 1..100 (não), `texto_pergunta` texto ≤ 2000 (não; só gravado se a configuração permitir) |
| `faq_fechado` | front | modal fechado (Esc, X, clique fora ou seleção) | `duracao_ms` inteiro 0..3.600.000 (não), `motivo` `fechar` \| `selecao` (não) |

**Sequência típica:**
1. `faq_aberto`;
2. `faq_lista_servida` (back);
3. `faq_lista_carregada` ou `faq_lista_falhou`;
4. zero ou uma `faq_pergunta_selecionada`;
5. `faq_fechado`.

Todos esses eventos compartilham o mesmo `sessao_faq_id`.

**Rejeições** (contadas por motivo na saúde da coleta, critério 6):

| Motivo | Quando |
|---|---|
| `formato` | o item não é um objeto JSON |
| `evento_desconhecido` | nome fora do catálogo |
| `origem` | o front enviou um evento de origem `back` |
| `versao` | `versao_schema` não aceita |
| `campo_obrigatorio` | falta campo obrigatório |
| `tipo` | tipo ou faixa inválida |
| `data` | `ocorrido_em` inválido, sem fuso ou fora da janela aceita |

## Indicadores

`GET /faq/monitoramento/indicadores` calcula sobre os eventos que passam pelos filtros:

| Indicador | Definição |
|---|---|
| `total_aberturas` | quantidade de `faq_aberto` |
| `sessoes` | `sessao_faq_id` distintos entre eventos de origem `front` |
| `usuarios_ativos` | `usuario_ref` distintos não nulos. Eventos em modo `anonimo` não entram |
| `eventos_sem_usuario` | eventos com `usuario_ref` nulo (modo `anonimo`) |
| `perguntas_mais_consultadas` | top 10 `pergunta_id` por quantidade de `faq_pergunta_selecionada` |
| `selecoes_de_pergunta` | quantidade de `faq_pergunta_selecionada` |
| `listas_servidas` | quantidade de `faq_lista_servida` (servidor) |
| `listas_carregadas` | quantidade de `faq_lista_carregada` (front) |
| `listas_vazias` | `faq_lista_carregada` com `lista_vazia = true` |
| `falhas_carregamento` | `faq_lista_falhou` + `faq_lista_falhou_servidor` |
| `duracao_media_ms` | média de `duracao_ms` dos `faq_fechado` (nulo se não houver) |
| `listas_servidas_sem_confirmacao_front` | `faq_lista_servida` cuja sessão não tem `faq_lista_carregada` nem `faq_lista_falhou`: sinal de evento perdido no cliente |

## Configurações ajustáveis pelo PO

Os valores padrão são a **política aprovada vigente**: política aplicada com valor padrão configurável; alterável pelo PO via configuração, sem mudar código.

- **Quem altera:** o PO decide o valor e quem opera o ambiente (DevOps) o aplica no `.env` ou no gerenciador de segredos do servidor.
- **Quando passa a valer:** depois que a API é reiniciada, porque a configuração é lida uma vez por processo.
- **Valor inválido:** cai no fallback mais restritivo e gera o log `[FAQ] AVISO ...` na subida.

| Variável | O que faz | Padrão | Valores possíveis | Fallback se inválido | Impacto de alterar |
|---|---|---|---|---|---|
| `FAQ_MONITORAMENTO_HABILITADO` | liga a coleta de eventos | `true` | `true` \| `false` | `false` | `false`: nada é gravado, a ingestão responde `habilitado: false`, a saúde mostra `desabilitado` e o FAQ continua funcionando |
| `FAQ_MONITORAMENTO_MODO_ID_USUARIO` | como o evento é associado ao usuário | `pseudonimizado` | `pseudonimizado` (HMAC-SHA256 do id interno com salt) \| `id_interno` \| `anonimo` (sem usuário) | `anonimo` | vale só para eventos novos; registros antigos mantêm o modo com que foram gravados |
| `FAQ_MONITORAMENTO_SALT_ID_USUARIO` | chave própria do HMAC (usuário e pergunta), **opcional**. **Segredo, nunca versionado** | vazia: usa a chave derivada da `JWT_SECRET_KEY` (ver [Chave de pseudonimização](#chave-de-pseudonimização)) | texto com ≥ 32 caracteres | com menos de 32 caracteres, `pseudonimizado` vira `anonimo` (não cai para a `JWT_SECRET_KEY`) | definir ou trocar muda todos os `usuario_ref` e `pergunta_id` novos: a série histórica perde a continuidade |
| `FAQ_MONITORAMENTO_RETENCAO_DIAS` | prazo de guarda dos eventos e das janelas de saúde | `90` | inteiro 1..365 | `90`; acima de 365 vira `365` | reduzir apaga no próximo expurgo tudo o que passar do novo prazo (irreversível) |
| `FAQ_MONITORAMENTO_PERMISSOES_AUTORIZADAS` | permissões que dão acesso à consulta (basta uma) | `faq:monitorar` | lista separada por vírgula, formato `area:acao` | itens inválidos ignorados; lista vazia vira `faq:monitorar` | quem tiver qualquer permissão da lista passa a ver os dados |
| `FAQ_MONITORAMENTO_GUARDAR_TEXTO_PERGUNTA` | grava o texto da pergunta selecionada | `false` (só o `pergunta_id`) | `true` \| `false` | `false` | `true`: o texto passa a ser gravado em `texto_pergunta`, e só se o texto bater com o `pergunta_id` (nunca texto livre). O front só envia o texto se a resposta de `GET /faq/perguntas` disser `guardar_texto: true` |
| `FAQ_MONITORAMENTO_CAMPOS_PERMITIDOS` | allowlist de campos aceitos no payload | todos os campos do catálogo | lista de campos do catálogo | campos fora do catálogo ignorados; os obrigatórios sempre entram | tirar um campo opcional (ex.: `duracao_ms`) faz ele ser descartado na ingestão; indicadores que dependem dele ficam nulos |
| `FAQ_MONITORAMENTO_INTERVALO_HEARTBEAT_SEG` | tamanho da janela de saúde e intervalo do heartbeat | `300` (5 min) | inteiro 30..3600 | `300` | janelas menores dão mais detalhe e mais linhas em `faq_saude_coleta` |

**Equivalência com os nomes do card:**

| Nome no card | Variável neste repositório |
|---|---|
| `FAQ_MONITORING_ENABLED` | `FAQ_MONITORAMENTO_HABILITADO` |
| `FAQ_MONITORING_USER_ID_MODE` (`pseudonymized` \| `internal_id` \| `anonymous`) | `FAQ_MONITORAMENTO_MODO_ID_USUARIO` (`pseudonimizado` \| `id_interno` \| `anonimo`) |
| `FAQ_MONITORING_USER_ID_SALT` | `FAQ_MONITORAMENTO_SALT_ID_USUARIO` |
| `FAQ_MONITORING_RETENTION_DAYS` | `FAQ_MONITORAMENTO_RETENCAO_DIAS` |
| `FAQ_MONITORING_AUTHORIZED_ROLES` | `FAQ_MONITORAMENTO_PERMISSOES_AUTORIZADAS` |
| `FAQ_MONITORING_STORE_QUESTION_TEXT` | `FAQ_MONITORAMENTO_GUARDAR_TEXTO_PERGUNTA` |
| `FAQ_MONITORING_ALLOWED_FIELDS` | `FAQ_MONITORAMENTO_CAMPOS_PERMITIDOS` |
| `FAQ_MONITORING_HEARTBEAT_INTERVAL` | `FAQ_MONITORAMENTO_INTERVALO_HEARTBEAT_SEG` |

Os nomes seguem a convenção do repositório: português, como `RECADASTRO_*`. O sistema não tem "roles": o controle de acesso é feito por permissões da tabela `permissoes_usuario`.

### Chave de pseudonimização

**Por padrão o FAQ usa a `JWT_SECRET_KEY`**, a mesma chave que assina os tokens de login e que já precisa estar configurada em produção. Não é preciso criar nenhuma chave nova. Se for necessário, ela pode ser substituída manualmente por uma chave própria em `FAQ_MONITORAMENTO_SALT_ID_USUARIO`.

A chave usada segue esta ordem:

1. **`FAQ_MONITORAMENTO_SALT_ID_USUARIO` definida** (≥ 32 caracteres): é usada no lugar da padrão. Use quando quiser separar a chave do FAQ da chave do login, por exemplo para poder trocar uma sem afetar a outra.
2. **Vazia (padrão):** a chave é **derivada** da `JWT_SECRET_KEY` com HMAC-SHA256 e um rótulo fixo do FAQ. Não é a própria chave do login: um valor do FAQ nunca serve como token, e um token nunca revela a chave do FAQ. O valor lido é o mesmo do login (`auth.JWT_SECRET_KEY`).
3. **Sem chave segura:** `pseudonimizado` vira `anonimo` e a subida da API mostra `[FAQ] AVISO ...`. Isso acontece se a `FAQ_MONITORAMENTO_SALT_ID_USUARIO` tiver menos de 32 caracteres, ou se ela estiver vazia e a `JWT_SECRET_KEY` estiver vazia, curta ou com o valor padrão de desenvolvimento do código (que é público e permitiria reverter os pseudônimos).

Cuidados:
- **Trocar a `JWT_SECRET_KEY`** desloga todos os usuários (como já acontecia) e, se o FAQ estiver usando a chave padrão, também muda os `usuario_ref` e `pergunta_id` novos: a série histórica do monitoramento recomeça. Para evitar isso, defina uma `FAQ_MONITORAMENTO_SALT_ID_USUARIO` própria **antes** da troca.
- Passar da chave derivada para uma chave própria (ou o contrário) tem o mesmo efeito na continuidade.
- Quem tiver a `JWT_SECRET_KEY` consegue recalcular os pseudônimos. Essa pessoa já conseguiria entrar como qualquer usuário, então o risco praticamente não aumenta; quem quiser isolar os dois segredos usa a chave própria.

Para gerar uma chave própria: `python -c "import secrets; print(secrets.token_urlsafe(48))"`.

## Política de dados

**Identidade:**
- A identidade vem **sempre do token JWT** (`sub`), nunca do payload. Campos como `usuario_id` enviados pelo cliente são descartados.
- `usuario_ref` é gravado conforme o modo vigente **no momento da gravação**, e `modo_id_usuario` fica gravado em cada linha:
  - `pseudonimizado`: HMAC-SHA256 do id interno com a chave de pseudonimização (derivada da `JWT_SECRET_KEY` ou própria). O valor é opaco e não é reversível sem a chave;
  - `id_interno`: o id do cadastro (`usuarios.id`);
  - `anonimo`: nulo.
- **Troca de modo não expõe dados antigos:**
  - não existe tabela de correspondência pseudônimo → id;
  - a API nunca reverte um pseudônimo;
  - o filtro `usuario_ref` só compara o valor gravado. Com o modo `id_interno`, filtrar pelo id interno não encontra as linhas antigas pseudonimizadas.

**O que nunca é gravado:**
- e-mail, nome, token, IP e user-agent (a tabela nem tem colunas para eles);
- texto livre;
- o texto da pergunta, a menos que `FAQ_MONITORAMENTO_GUARDAR_TEXTO_PERGUNTA=true`. Mesmo assim, ele só é gravado se o HMAC do texto for igual ao `pergunta_id` exibido.

**Allowlist:** só os campos do catálogo que constam de `FAQ_MONITORAMENTO_CAMPOS_PERMITIDOS` são lidos. Os outros são descartados antes da validação.

**Mensagens e logs:**
- Corpo inválido responde 422 com a mensagem fixa "Dados inválidos para o monitoramento do FAQ.", sem ecoar a entrada.
- Logs `[FAQ]` levam só contagens e códigos.

**Texto devolvido ao usuário:** `GET /faq/perguntas` devolve o texto das perguntas **apenas ao próprio dono**. A leitura passa pela camada de finalidade `recadastramento/fontes.py`, que só lê `mensagens.content` com `role = 'user'` do dono.

## Retenção

- O expurgo apaga de `faq_eventos` tudo com `recebido_em` anterior a agora − `FAQ_MONITORAMENTO_RETENCAO_DIAS`. De `faq_saude_coleta`, apaga as janelas com `inicio_janela` anterior ao mesmo limite.
- **Quando roda:**
  - na subida da API (lifespan em `api.py`);
  - a cada 24 h, pela rotina em segundo plano;
  - sob demanda: `python -m faq.expurgar`, agendável no cron para ambientes em que a API fica parada.
- Cada execução registra `[FAQ] expurgo retencao=<d>d eventos=<n> janelas=<n>`.

## Saúde da coleta

O tempo é dividido em janelas de `FAQ_MONITORAMENTO_INTERVALO_HEARTBEAT_SEG`. Cada janela (`faq_saude_coleta`) guarda:
- o **heartbeat** da API, gravado pela rotina a cada janela mesmo sem eventos;
- `eventos_aceitos`, `eventos_rejeitados` (por motivo), `eventos_duplicados` e `falhas_persistencia` (o banco recusou a gravação; a ingestão responde 503);
- `descartes_cliente`: eventos que o front desistiu de enviar depois das tentativas. O front informa esse número no próximo envio que der certo.

`GET /faq/monitoramento/saude` devolve um `status` por janela:

| Status | Significado |
|---|---|
| `coletado` | chegaram eventos e não houve falha |
| `sem_eventos` | a API estava no ar (heartbeat) e ninguém usou o FAQ: **período sem eventos, não é falha** |
| `falha_coleta` | houve rejeição, falha de persistência ou descarte no cliente |
| `sem_sinal` | nem heartbeat nem evento: API parada ou banco fora. A coleta não pode ser garantida |
| `desabilitado` | `FAQ_MONITORAMENTO_HABILITADO=false` |

Também indicam falha de coleta:
- o indicador `listas_servidas_sem_confirmacao_front`: o servidor entregou a lista e o front não confirmou;
- o evento `faq_lista_falhou_servidor`;
- os logs `[FAQ] ERRO ...`.

## Permissões

| Ação | Quem pode |
|---|---|
| `GET /faq/perguntas`, `POST /faq/eventos` | qualquer usuário logado (dados dele mesmo) |
| `GET /faq/monitoramento/*` | quem tiver uma das permissões de `FAQ_MONITORAMENTO_PERMISSOES_AUTORIZADAS` (padrão `faq:monitorar`) |

- A permissão é concedida pelo script `python -m faq.conceder_permissao`, com o e-mail do usuário como argumento, e revogada com `--revogar`. A opção `--permissao area:acao` concede outra permissão.
- O backend lê a tabela `permissoes_usuario` a cada requisição.
- Sem token a resposta é 401; sem permissão, 403 com "Você não tem permissão para esta ação.".

## Contrato da API

Os erros seguem o formato FastAPI `{"detail": "<mensagem pt-BR>"}`.

| Endpoint | Auth | Request | Resposta |
|---|---|---|---|
| `GET /faq/perguntas` | Bearer | `?limite=1..20` (padrão 10), `?sessao_faq_id=<uuid>` opcional | 200 `{escopo: "usuario", sessao_faq_id, perguntas: [{id, texto, total}], monitoramento: {habilitado, versao_schema, guardar_texto}}`; 500 se o histórico não puder ser lido |
| `POST /faq/eventos` | Bearer | `{eventos: Evento[1..50], descartados_cliente?: 0..100000}` | 202 `{aceitos, rejeitados, duplicados, habilitado}`; 422 corpo inválido; 503 falha de persistência |
| `GET /faq/monitoramento/eventos` | permissão | filtros + `limite=1..200` (50), `deslocamento` | 200 `{eventos: [...], total}` (do mais recente) |
| `GET /faq/monitoramento/indicadores` | permissão | filtros | 200 com os indicadores acima |
| `GET /faq/monitoramento/saude` | permissão | `inicio`, `fim` (padrão: últimas 24 h; no máximo 2000 janelas) | 200 `{habilitado, intervalo_heartbeat_seg, janelas: [{inicio, fim, status, eventos_aceitos, eventos_rejeitados, eventos_duplicados, falhas_persistencia, descartes_cliente, heartbeat_em}], resumo}` |

**Filtros:**
- `inicio` e `fim`: ISO-8601; sem fuso, vale UTC. O intervalo é [inicio, fim) sobre `recebido_em`;
- `evento`, `usuario_ref`, `pergunta_id`, `escopo` e `origem`.

Valores inválidos respondem 422. Fixture do contrato no front: `SB100-Front-Squad5/src/app/faq/__fixtures__/faqResponses.json`.

## Limitações

- **Eventos perdidos no cliente:**
  - com o navegador offline, a aba fechada antes do envio ou bloqueadores de rastreamento, eventos do front podem não chegar;
  - o front tenta 3 vezes e conta os descartes, mas o que se perde com a aba fechada não é contado;
  - o indicador `listas_servidas_sem_confirmacao_front` dimensiona essa perda.
- `ocorrido_em` depende do relógio do cliente. Por isso os filtros de período usam `recebido_em`.
- O FAQ é só **por usuário** e só para logados. O escopo `global` já é aceito no schema, mas nenhum fluxo o produz ainda.
- **Sem tela de consulta:** os dados são lidos só pela API.
- **Sem limite de requisições** na ingestão. Um usuário logado pode enviar eventos válidos em volume, sempre identificados pelo token dele.
- O `pergunta_id` não é conferido contra o FAQ do usuário: só o formato é validado.
- **Chave de pseudonimização:**
  - trocar a chave em uso quebra a continuidade de `usuario_ref` e `pergunta_id`. Com a chave padrão, isso inclui trocar a `JWT_SECRET_KEY`;
  - sem chave segura, o `pergunta_id` muda a cada reinício da API.
- Com vários workers da API, cada processo grava heartbeat na mesma janela. Isso é idempotente, mas o expurgo também roda em cada processo.
- **Estrutura do banco:** não há migrações. As tabelas são criadas pelo `create_all` na subida, como as demais.
- A janela de saúde mostra o status com a configuração **atual**: depois de religar o monitoramento, janelas antigas sem sinal aparecem como `sem_sinal`.
