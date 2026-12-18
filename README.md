# Agente SB100 — API do RAG

API em FastAPI (`api.py`) para o Agente SB100 com busca híbrida no **Qdrant**, geração local via **Ollama**, observabilidade no **MLflow**, **autenticação JWT**, **histórico de conversas no PostgreSQL** e **janela deslizante de contexto no Redis**.

---

## 1. Pré-requisitos

- Python 3.11 ou 3.12
- [Ollama](https://ollama.com/) instalado com o modelo baixado (`ollama pull llama3.1:8b`)
- Acesso ao Qdrant configurado no projeto
- **PostgreSQL + Redis** rodando via Docker (no servidor Linux via ZeroTier ou localmente com Docker Desktop)

---

## 2. Instalar o Ollama e baixar o modelo

1. Acesse https://ollama.com/ e instale o Ollama.
2. Abra o aplicativo (ele inicia o serviço em segundo plano em `http://localhost:11434`).
3. Baixe o modelo padrão:

   ```powershell
   ollama pull llama3.1:8b
   ```

O modelo, a URL do Ollama e a janela de contexto (`OLLAMA_NUM_CTX`, padrão `8192`) podem ser alterados via `.env` ou em `rag_core.py`.

---

## 3. Configurar o ambiente Python (local)

Na raiz do repositório (`C:\Users\pedro\Documents\SB-100_Squad4\Mlflow-Squad4`):

```powershell
py -3.12 -m venv venv
venv\Scripts\Activate.ps1
```

Caso o PowerShell bloqueie a execução do script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
venv\Scripts\Activate.ps1
```

Instale as dependências:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install fastembed
```

Na primeira inicialização, o sistema baixa os modelos de embedding `Qwen/Qwen3-Embedding-0.6B` e `Qdrant/bm25`.

---

## 4. Configurar `.env` (PostgreSQL, Redis e JWT)

Copie `.env.example` para `.env` na raiz do projeto e ajuste as variáveis conforme o ambiente:

```env
JWT_SECRET_KEY=<CHAVE_SECRETA_JWT_32_OU_MAIS_CARACTERES>
JWT_EXPIRE_DAYS=7

DATABASE_URL=postgresql+psycopg2://<USUARIO_POSTGRES>:<SENHA_POSTGRES>@<IP_ZEROTIER_SERVIDOR>:5433/<NOME_BANCO>
REDIS_URL=redis://<IP_ZEROTIER_SERVIDOR>:6379/0
MAX_TURNOS_JANELA=5
REDIS_WINDOW_TTL=1800

OLLAMA_URL=http://localhost:11434/api/generate
OLLAMA_MODEL=llama3.1:8b
OLLAMA_NUM_CTX=8192
MLFLOW_TRACKING_URI=http://localhost:5000
```

> O arquivo `.env` está no `.gitignore` e não é versionado.

---

## 5. Subir PostgreSQL e Redis (Docker)

### Opção A — Servidor Linux separado via ZeroTier (padrão atual)

Os containers `sb100-postgres` (porta `5433`) e `sb100-redis` (porta `6379`) ficam amarrados apenas ao IP privado ZeroTier do servidor Linux (`<IP_ZEROTIER_SERVIDOR>`), acessíveis somente para máquinas autorizadas na rede ZeroTier (sem exposição pública).

No servidor Linux, dentro da pasta de banco (ex.: `~/sb100-db/`), mantenha `docker-compose.yml` e um `.env` com:

```env
POSTGRES_USER=<USUARIO_POSTGRES>
POSTGRES_PASSWORD=<SENHA_POSTGRES>
POSTGRES_DB=<NOME_BANCO>
POSTGRES_BIND=<IP_ZEROTIER_SERVIDOR>:5433
REDIS_PASSWORD=<SENHA_REDIS_OPCIONAL>
REDIS_BIND=<IP_ZEROTIER_SERVIDOR>:6379
```

Suba os dois serviços:

```bash
sudo docker compose up -d postgres redis
sudo docker compose ps
```

Na primeira subida da API, as tabelas (`usuarios`, `conversas`, `mensagens`) são criadas automaticamente via SQLAlchemy (`init_db()`).

### Opção B — Tudo local no Docker (dev offline)

Para subir Postgres e Redis localmente na sua máquina, use `localhost` no `.env` (`POSTGRES_BIND=5433`, `REDIS_BIND=6379`) e rode:

```powershell
docker compose up -d postgres redis
```

Para subir também a API em container (com Ollama e MLflow rodando no host via `host.docker.internal`):

```powershell
docker compose up --build -d
```

*(Neste caso, inicie o MLflow com `--host 0.0.0.0` para que o container consiga alcançá-lo.)*

---

## 6. Iniciar MLflow, API e ngrok

### MLflow (terminal 1)

```powershell
venv\Scripts\Activate.ps1
mlflow ui --host 127.0.0.1 --port 5000
```

Interface disponível em http://127.0.0.1:5000.

### API do RAG (terminal 2)

```powershell
venv\Scripts\Activate.ps1
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

- API / Health check: http://127.0.0.1:8000 (deve retornar `"database": "postgresql", "db_ok": true, "redis": true`)
- Swagger: http://127.0.0.1:8000/docs

### Acesso externo temporário com ngrok (terminal 3)

```powershell
ngrok http 8000
```

> **Dica para o front-end com ngrok free:** em requisições `GET` vindas do navegador (como `GET /conversas` e `GET /auth/me`), inclua o header `"ngrok-skip-browser-warning": "true"` para evitar a página HTML de aviso do ngrok.

---

## 7. Resumo dos serviços

| Componente | Onde roda | Endereço |
| --- | --- | --- |
| Ollama (`llama3.1:8b`) | Host local | `http://localhost:11434` |
| MLflow | Host local | `http://127.0.0.1:5000` |
| API RAG (`uvicorn`) | Host local (ou Docker) | `http://127.0.0.1:8000` |
| PostgreSQL (`sb100-postgres`) | Docker no servidor Linux (ZeroTier) | `<IP_ZEROTIER_SERVIDOR>:5433` |
| Redis (`sb100-redis`) | Docker no servidor Linux (ZeroTier) | `<IP_ZEROTIER_SERVIDOR>:6379` |
| Qdrant | Remoto (HTTPS) | `https://sb100qdrant.optin.com.br` |

---

## 8. Arquitetura do RAG e observabilidade

- **Busca híbrida:** `Qwen/Qwen3-Embedding-0.6B` (denso) + `Qdrant/bm25` (esparso) em paralelo com fusão **RRF** no Qdrant.
- **Geração:** Ollama com parâmetros enviados em `options` (`temperature` e `num_ctx`), além de aviso automático de truncamento quando o prompt se aproxima do limite.
- **Avaliação (após o streaming):** Judge estruturado via JSON Schema (`fidelidade`, `relevancia`, `completude`, `alucinacao`, `trechos_nao_suportados`, `veredicto`), checagem numérica determinística, `contextual_coverage`, `hallucination_flag` e `confidence_score`.
- **Latência dividida:** cada requisição mede e registra no MLflow (e no evento `metadata`) as etapas `vetorizacao_s`, `recuperacao_s`, `ttft_s`, `geracao_s`, `judge_s`, `metricas_s` e `total_s`.
- **Experimento MLflow:** o backend define o experimento diretamente em `rag_core.py` com `mlflow.set_experiment("TestePipelineTime")`. O nome não é recebido do chat/front-end nem precisa ser enviado nas requisições.
- **Memória de conversa:** janela deslizante dos últimos `5` turnos no Redis (TTL `30 min`) com persistência completa no PostgreSQL e reaquecimento automático em *cache miss*. Nos turnos 2+, a última pergunta do usuário é concatenada à busca e o histórico recente é incluído no prompt.

---

## 9. Endpoints da API

### Autenticação (JWT — validade de 7 dias)

| Rota | Descrição |
| --- | --- |
| `POST /auth/register` | Cadastro (`{ nome, email, senha }`) → retorna `access_token` e `usuario` |
| `POST /auth/login` | Login (`{ email, senha }`) → retorna `access_token` e `usuario` |
| `GET /auth/me` | Retorna o usuário autenticado (header `Authorization: Bearer <token>`) |

### Conversas e histórico (exigem `Authorization: Bearer <token>`)

| Rota | Descrição |
| --- | --- |
| `GET /conversas` | Lista conversas do usuário logado (mais recentes primeiro) |
| `POST /conversas` | Cria nova conversa vazia (`{ titulo?, profile? }`) |
| `GET /conversas/{conversa_id}` | Retorna metadados e histórico completo de mensagens da conversa |
| `PATCH /conversas/{conversa_id}` | Renomeia a conversa (`{ titulo }`) |
| `DELETE /conversas/{conversa_id}` | Remove a conversa do PostgreSQL e limpa a janela no Redis |

### Chat com streaming (`POST /perguntar/stream`)

Funciona em **modo híbrido**: com `Authorization: Bearer <token>`, salva o histórico no PostgreSQL e usa a janela do Redis; sem token, funciona de forma anônima sem persistir histórico.

```json
{
  "pergunta": "Qual é a produtividade média da soja?",
  "profile": "tecnico",
  "response_mode": "deterministic",
  "conversa_id": null
}
```

- Na 1ª mensagem de uma nova conversa, envie `conversa_id: null` (ou omita). O backend cria a conversa automaticamente e devolve `"conversa_id"` no evento final `metadata`; nas mensagens seguintes da mesma conversa, envie esse `conversa_id`.
- **`profile`:** `produtor_rural`, `cooperativa`, `empresa`, `pesquisador_universitario`, `tecnico`, `instituicao_publica` ou `visitante` (padrão).
- **`response_mode` (opcional):**

| `response_mode` | Temperatura |
| --- | ---: |
| `deterministic` | `0.1` |
| `moderate` | `0.5` |
| `creative` | `0.9` |

- **Eventos NDJSON emitidos:** `{"tipo": "token", "conteudo": "..."}` em tempo real e um único `{"tipo": "metadata", ...}` ao final contendo `conversa_id` (quando autenticado), `referencias_principais`, `chunks`, `hallucination_flag`, `confidence_score` e `latencias`.

### Chat avaliador (`POST /perguntar/avaliador/stream`) e modo lote (`POST /perguntar`)

O avaliador continua funcionando sem necessidade de login:

```json
{
  "pergunta": "Qual é a produtividade média da soja?",
  "ground_truth": "Resposta esperada para avaliação",
  "profile": "visitante"
}
```

Emite eventos `token`, `status` (`avaliando`) e `metadata` com referências, `hallucination_flag`, `confidence_score` e `latencias`.
