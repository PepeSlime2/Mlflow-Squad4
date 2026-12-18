# Recadastramento do perfil de usuário (E07.026)

> **Status:** definições técnicas da E07.026. As regras, os limiares e as listas de palavras-chave abaixo foram definidos pelo time a partir do código existente (ver "Decisões técnicas").
>
> Versão das regras: `2026-12-v1` (constante `VERSAO_REGRAS` em `recadastramento/palavras_chave.py`). Este documento é conferido contra o código pelo teste `tests/test_recadastramento_documento.py`.

## C1. Significado e escopo

**Recadastramento** é reclassificar o **perfil de público** de um usuário com base nas palavras-chave das perguntas que ele faz ao Agente SB100.

O usuário escolhe o perfil uma vez, na árvore de decisão do front. Depois disso:

1. A cada resposta concluída no chat padrão, o front pede ao backend uma avaliação do perfil.
2. O backend conta, nas perguntas do usuário, os termos do dicionário de cada perfil e aplica a regra ativa `predominancia_palavras_chave`.
3. Se o perfil indicado for diferente do atual, o front abre um modal: "Pelas suas perguntas, o perfil X parece mais adequado. Deseja mudar?".
4. O perfil só muda se o usuário aceitar. Recusar mantém o perfil.

São seis perfis de destino: `produtor_rural`, `cooperativa`, `empresa`, `pesquisador_universitario`, `tecnico` e `instituicao_publica`.

| Transição | Permitida? |
|---|---|
| `visitante` → qualquer um dos 6 | sim |
| um dos 6 → outro dos 6 | sim |
| um dos 6 → `visitante` | **nunca** (bloqueado no backend e no front) |

Quem participa:
- **usuários logados**: perguntas lidas do histórico salvo;
- **visitantes anônimos**: perguntas da sessão, enviadas pelo front e não gravadas.

O processo é sempre individual (o próprio usuário) e disparado pelo sistema.

### Fora do escopo

- Alterar nome, e-mail, senha ou qualquer outro dado de `usuarios`.
- Trocar para `visitante`.
- Recadastramento em lote ou iniciado por um gestor.
- Tela administrativa (a trilha de auditoria fica disponível só pela API).
- Chat avaliador e sandbox.
- Mudar a árvore de decisão manual (que continua permitindo escolher `visitante`; ver "Decisões técnicas").

## C2. Fontes de dados

| Fonte | Usuário logado | Visitante anônimo |
|---|---|---|
| Perfil atual (cadastro) | `conversas.profile` da conversa ativa (`conversa_id` enviado pelo front) ou, sem ela, da conversa mais recente do usuário | `perfil_atual` enviado pelo front (lido do `localStorage['user_profile']`) |
| Consultas | `mensagens.content` com `role = 'user'` das conversas **do próprio usuário**, as últimas `RECADASTRO_MAX_PERGUNTAS` | `perguntas` da sessão enviadas pelo front (no máximo `RECADASTRO_MAX_PERGUNTAS`) |
| Histórico de recusas | `recadastros_perfil` do próprio usuário | ids de sugestões recusadas na sessão, enviados pelo front |

**Nunca são lidos:**
- respostas do assistente (`role = 'assistant'`);
- `referencias_json`, `latencias_json`, `confidence_score`, `hallucination_flag`;
- `conversas.titulo`;
- conversas de outros usuários.

O único ponto de acesso às consultas é `recadastramento/fontes.py`.

## C3. Campos

| Lista | Campos |
|---|---|
| Atualizáveis | `perfil`: em `conversas.profile` da conversa da sugestão (logado) e em `localStorage['user_profile']` (front, para logados e anônimos) |
| Incluíveis | nenhum (não se cria campo nem registro em `usuarios`) |
| Imutáveis no processo | `usuarios.*` (id, nome, e-mail, senha, criação), `conversas.titulo`, datas e mensagens, perfis de conversas antigas |

Conversas antigas mantêm o perfil com que foram feitas (ele explica as respostas que receberam). Conversas novas nascem com o perfil novo, porque o front passa a enviá-lo no `/perguntar/stream`.

## C4. Regras

Só a regra ativa `predominancia_palavras_chave` pode gerar uma sugestão. Ela segue estes passos:

1. **Normalização:** o texto vai para minúsculas e perde os acentos. A busca usa fronteira de palavra e aceita plural simples (`s`/`es`).
2. **Pontuação:** a pontuação de um perfil é o número de **perguntas distintas** que contêm ao menos um termo do dicionário dele.
3. **Sugestão:** o perfil P é sugerido quando, cumulativamente:
   - P aparece em pelo menos `RECADASTRO_MIN_OCORRENCIAS` perguntas;
   - a pontuação de P é ao menos `RECADASTRO_PROPORCAO_MINIMA` das perguntas que têm algum termo;
   - P é estritamente maior que o segundo colocado;
   - P é diferente do perfil atual;
   - a transição perfil atual → P é permitida (tabela de C1);
   - P não está em carência (C6).
4. **Decisão:** a decisão do usuário referencia apenas o `id` da sugestão gerada pelo servidor. O cliente nunca informa o perfil de destino; um corpo com campos extras é rejeitado (422).

Limiares (variáveis de ambiente, e seus valores padrão):

| Variável | Padrão | Significado |
|---|---|---|
| `RECADASTRO_MIN_PERGUNTAS` | 3 | mínimo de perguntas analisadas |
| `RECADASTRO_MIN_OCORRENCIAS` | 2 | mínimo de perguntas com termos do perfil sugerido |
| `RECADASTRO_PROPORCAO_MINIMA` | 0.6 | proporção mínima do perfil líder |
| `RECADASTRO_MAX_PERGUNTAS` | 20 | janela: últimas N perguntas |
| `RECADASTRO_CARENCIA_PERGUNTAS` | 10 | perguntas novas exigidas após uma recusa |
| `RECADASTRO_REVISAO_GESTOR` | false | exige aprovação de gestor após o aceite (C10) |

### Dicionário de palavras-chave (`2026-12-v1`)

| Perfil | Termos |
|---|---|
| `produtor_rural` | `minha propriedade`, `minha fazenda`, `meu sítio`, `meu pomar`, `minha lavoura`, `meu talhão`, `meus talhões`, `minha produção`, `minha colheita`, `meu plantio` |
| `cooperativa` | `cooperativa`, `cooperados`, `cooperado`, `associados`, `nossos produtores`, `entrega coletiva`, `compra coletiva` |
| `empresa` | `nosso produto`, `nossos produtos`, `registro de produto`, `nossos clientes`, `comercialização`, `lançamento do produto`, `portfólio`, `nossa empresa`, `revenda` |
| `pesquisador_universitario` | `experimento`, `delineamento`, `artigo`, `tese`, `dissertação`, `metodologia`, `revisão bibliográfica`, `iniciação científica`, `orientador`, `análise estatística` |
| `tecnico` | `receituário`, `laudo`, `visita técnica`, `assistência técnica`, `recomendar ao produtor`, `recomendação ao produtor`, `meus produtores`, `atendo produtores`, `extensão rural`, `consultoria` |
| `instituicao_publica` | `política pública`, `políticas públicas`, `fiscalização`, `legislação`, `defesa agropecuária`, `regulamentação`, `programa governamental`, `órgão público`, `edital`, `secretaria de agricultura` |

## C5. Dados insuficientes

O status é `DADOS_INSUFICIENTES` quando:
- há menos de `RECADASTRO_MIN_PERGUNTAS` perguntas analisadas, ou
- nenhum perfil chega a `RECADASTRO_MIN_OCORRENCIAS`.

Tratamento: nenhum modal é aberto, nenhum registro é gravado e o perfil é mantido. A avaliação é refeita nas próximas perguntas.

## C6. Conflitos

| Situação | Tratamento |
|---|---|
| Perfil declarado ≠ perfil inferido das perguntas | **Sinalizado** ao usuário pelo modal (`SUGERIDO`); nunca aplicado automaticamente |
| Empate entre perfis, ou líder abaixo de `RECADASTRO_PROPORCAO_MINIMA` | `INDEFINIDO`: nada é sugerido; o sistema não escolhe entre os empatados |
| Perfil inferido igual ao atual | `SEM_ALTERACAO` |
| Perfil P recusado há menos de `RECADASTRO_CARENCIA_PERGUNTAS` perguntas | `EM_CARENCIA`: P não é sugerido de novo |
| O perfil atual mudou entre a sugestão e o aceite | Aceite recusado com **409**; o perfil não é alterado |
| Já existe sugestão pendente igual para o usuário logado | A mesma sugestão é devolvida (não se cria outra) |

## C7. Rastreabilidade

Cada sugestão gera **um registro** em `recadastros_perfil`:

| Campo | Conteúdo |
|---|---|
| `id` | identificador da sugestão |
| `usuario_id` | usuário logado ou nulo (anônimo) |
| `origem` | `AUTENTICADO` ou `ANONIMO` |
| `conversa_id` | conversa cujo perfil foi avaliado (logado) |
| `perfil_atual`, `perfil_sugerido`, `perfil_aplicado` | antes, proposto e efetivamente aplicado |
| `regra`, `versao_regras` | regra que gerou a sugestão e versão do dicionário |
| `pontuacao` | perfil → número de perguntas com termos |
| `termos_identificados` | termos **do dicionário** encontrados, por perfil (nunca o texto das perguntas) |
| `perguntas_analisadas`, `total_perguntas` | tamanho da janela e total de perguntas no momento |
| `status` | `PENDENTE` → `ACEITA` \| `RECUSADA` \| `AGUARDANDO_REVISAO` → `APROVADA` \| `REJEITADA` |
| `revisao_exigida` | se a revisão do gestor era exigida quando a sugestão foi criada |
| `criada_em`, `decidida_em` | datas da sugestão e da decisão do usuário |
| `revisada_por`, `revisada_em`, `justificativa` | revisão do gestor (C10) |

**Imutabilidade:** o ORM só permite a transição de status válida e o preenchimento dos campos da decisão ou da revisão. Qualquer outra alteração, ou exclusão, lança `RegistroImutavelError`. Não existe endpoint de edição. Atualizações em massa (`query.update`) contornam o ORM e não devem ser usadas nessa tabela.

## C8. Permissões

| Ação | Quem pode |
|---|---|
| Pedir avaliação e decidir uma sugestão | Somente o **dono**. Sugestão de logado exige o token do mesmo usuário. Sugestão anônima só é decidida sem token. Qualquer outro caso responde **404**, sem revelar que a sugestão existe. |
| Consultar a trilha (`GET /recadastramento/perfil/sugestoes*`) | `recadastro:consultar` |
| Revisar (`POST .../revisao`) | `recadastro:revisar` |

- As permissões ficam na tabela `permissoes_usuario` e são concedidas pelo script `python -m recadastramento.conceder_permissao <email> <permissao> [--revogar]`. O backend lê a tabela a cada requisição.
- Logs e mensagens de erro nunca contêm perguntas, termos ou perfis. Erros de validação devolvem uma mensagem fixa, sem ecoar o corpo da requisição.

## C9. Finalidade

**Finalidade aprovada:** usar o texto das perguntas **apenas** para contar termos do dicionário e sugerir o perfil de público.

- **Logado:** `fontes.py` faz um `select` explícito de `mensagens.content` com `role = 'user'` e dono = usuário. Nenhuma outra coluna de mensagens é lida.
- **Anônimo:** o corpo da requisição é usado em memória e descartado.
- **O texto das perguntas:**
  - nunca é gravado em `recadastros_perfil`;
  - nunca é escrito em log;
  - nunca é devolvido em resposta.

## C10. Revisão

| Configuração | Fluxo |
|---|---|
| `RECADASTRO_REVISAO_GESTOR=false` (padrão) | O responsável é o **próprio usuário**: a sugestão só é concluída quando ele aceita (`ACEITA`, perfil aplicado) ou recusa (`RECUSADA`) no modal. |
| `RECADASTRO_REVISAO_GESTOR=true` | O aceite de um usuário logado fica `AGUARDANDO_REVISAO` e o perfil **não muda** até alguém com `recadastro:revisar` aprovar (`APROVADA`, perfil aplicado) ou rejeitar (`REJEITADA`). Sugestões anônimas não têm como ser revisadas e seguem o fluxo padrão. |

## Contrato da API

Erros no formato FastAPI `{"detail": "<mensagem pt-BR>"}`:

| Código | Situação |
|---|---|
| 401 | token inválido |
| 403 | sem permissão |
| 404 | não encontrado ou não é seu |
| 409 | estado inválido |
| 422 | validação (mensagem fixa) |

`/perguntar/stream` não muda.

| Endpoint | Auth | Request | Resposta 200 |
|---|---|---|---|
| `POST /recadastramento/perfil/sugestao` | Bearer opcional | logado: `{conversa_id?}`; anônimo: `{perfil_atual, perguntas: str[1..20] (1..2000 cada), total_perguntas?, recusas?: id[]}` | `{status, sugestao: null \| {id, perfil_atual, perfil_sugerido, termos_identificados: str[≤10], perguntas_analisadas, criada_em}}` |
| `POST /recadastramento/perfil/sugestoes/{id}/decisao` | dono | `{decisao: "ACEITAR" \| "RECUSAR"}` | `{id, status: "ACEITA" \| "RECUSADA" \| "AGUARDANDO_REVISAO", perfil_vigente}` |
| `POST /recadastramento/perfil/sugestoes/{id}/revisao` | `recadastro:revisar` | `{decisao: "APROVAR" \| "REJEITAR", justificativa?}` | `{id, status: "APROVADA" \| "REJEITADA", perfil_vigente}` |
| `GET /recadastramento/perfil/sugestoes?status=&usuario_id=&limite=&deslocamento=` | `recadastro:consultar` | — | `{sugestoes: Registro[], total}` |
| `GET /recadastramento/perfil/sugestoes/{id}` | `recadastro:consultar` | — | `Registro` (campos de C7) |

Valores de `status` da avaliação: `SUGERIDO`, `SEM_ALTERACAO`, `DADOS_INSUFICIENTES`, `INDEFINIDO`, `EM_CARENCIA`.

## Decisões técnicas

Decisões adotadas na implementação:

1. **Palavras-chave:** a lista de cada perfil é a do dicionário acima (`2026-12-v1`).
2. **Limiares:** 3 perguntas, 2 ocorrências, 60 %, janela de 20 perguntas e carência de 10 perguntas (padrões das variáveis `RECADASTRO_*`).
3. **Alcance do aceite:** só a conversa ativa tem o perfil atualizado; conversas antigas mantêm o perfil com que foram feitas.
4. **Árvore de decisão manual:** fica como está (fora do escopo), inclusive permitindo escolher `visitante`.
5. **Retenção da trilha:** os registros de `recadastros_perfil` são mantidos sem prazo de expiração; não há exclusão pelo sistema.
6. **Anônimos:** as sugestões de anônimos são registradas sem identidade (`usuario_id` nulo, origem `ANONIMO`); o endpoint anônimo segue sem limite de requisições.
7. **Aviso após aprovação do gestor:** não há notificação; o novo perfil passa a valer na conversa no backend após a aprovação.
