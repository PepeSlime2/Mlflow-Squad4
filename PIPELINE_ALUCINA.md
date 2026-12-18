# Pipeline ALUCINA — como usar

O pipeline gera um **dataset rotulado de alucinações** como um job reproduzível. Ele parte de fatos verdadeiros, aplica perturbações (operadores O1–O8), pede respostas ao modelo e as rotula com um modelo juiz. O resultado sai dividido em train/val/test.

```
ingestao  ->  perturbacao  ->  geracao (modelo + juiz)  ->  armazenamento
fatos.jsonl   casos.jsonl      anotado.jsonl               dataset/{train,val,test}.jsonl
```

O job tem o **estado salvo**: se for interrompido, é retomado de onde parou, sem duplicar amostras.

## 1. Pré-requisitos

- Ambiente Python do projeto instalado (seção 3 do [README.md](README.md)).
- Ollama rodando, com o modelo `llama3.1:8b` baixado (seção 2 do README):
  ```bash
  ollama pull llama3.1:8b
  ollama serve        # se o Ollama ainda não estiver rodando
  ```
- Opcional: as variáveis `OLLAMA_URL` e `OLLAMA_MODEL` no `.env` mudam o servidor e o modelo padrão.

Os comandos abaixo rodam na raiz do repositório. No Windows, mantenha o `-X utf8`.

## 2. Rodar um job

```bash
.venv/Scripts/python -X utf8 -m alucina.pipeline run --config alucina/configs/job_citros.json --aceito-uso-etico
```

- `--aceito-uso-etico` é obrigatório. O dataset contém **conteúdo fabricado** (respostas com alucinação) e só deve ser usado para treinar e avaliar detectores.
- O job é criado em `data/alucina/jobs/<job_id>/`. A pasta `data/` é ignorada pelo git, e saídas do pipeline **não devem ser versionadas**.
- A geração é a etapa demorada: cerca de 7 s por caso com o `llama3.1:8b` local. A config de exemplo, com todos os operadores, gera em torno de 128 casos.

## 3. Ver o andamento

```bash
.venv/Scripts/python -X utf8 -m alucina.pipeline status --job data/alucina/jobs/citros-v1
```

Exemplo de saída:

```
[ALUCINA] job citros-v1 (config sha256 e8cca7394589, criado ..., atualizado ...)
  ingestao      concluida     fatos=15
  perturbacao   concluida     casos=45 nao_aplicaveis=0
  geracao       em_andamento  total=45 anotados=10 descartes=0 pendentes=35
  armazenamento pendente
[ALUCINA] progresso da geracao: 12/45 casos anotados no disco
[ALUCINA] para continuar: python -m alucina.pipeline resume --job ... --aceito-uso-etico
```

- O `status` só lê os arquivos e pode ser chamado a qualquer momento, até com o job rodando.
- As contagens da etapa são salvas a cada `tamanho_lote` casos. A linha **"casos anotados no disco"** mostra o progresso exato.

## 4. Retomar um job interrompido

Se o job parar por Ctrl+C, queda de energia, terminal fechado ou Ollama fora do ar:

```bash
.venv/Scripts/python -X utf8 -m alucina.pipeline resume --job data/alucina/jobs/citros-v1 --aceito-uso-etico
```

- Etapas já concluídas não rodam de novo.
- Na geração, só os casos que ainda não estão em `anotado.jsonl` vão ao modelo.
- Se a última linha ficou cortada pela queda, ela é descartada e o caso é refeito.
- Rodar `resume` num job já concluído não faz nada.

## 5. Criar a sua config

Copie `alucina/configs/job_citros.json` e ajuste os campos. Caminhos relativos partem da pasta do arquivo de config.

```json
{
  "job_id": "citros-v1",
  "fatos": "../../tests/fixtures/alucina/fatos_citros.json",
  "casos_o6_o7": "../../tests/fixtures/alucina/casos_o6_o7_citros.json",
  "saida": "../../data/alucina/jobs",
  "operadores_ativos": ["O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8", "CONTROLE"],
  "amostragem": {"temperature": 0.1, "top_p": 0.9, "semente": 0},
  "tamanho_lote": 10,
  "retry": {"max_tentativas": 3, "espera_s": 2.0},
  "modelo": "llama3.1:8b",
  "timeout_s": 180
}
```

| Campo | O que faz |
|---|---|
| `job_id` | Nome do job e da sua pasta. Aceita letras, números, `_`, `.` e `-`. |
| `fatos` | Arquivo de fatos (JSON, CSV ou TXT no formato do E07.001). |
| `casos_o6_o7` | Premissas falsas e contextos conflitantes por fato, usados por O6 e O7. Opcional: sem ele, O6 e O7 ficam de fora. |
| `saida` | Pasta onde os jobs são criados. Precisa estar em `data/` ou fora do repositório. |
| `operadores_ativos` | Quais operadores entram no lote. `CONTROLE` é o fato verdadeiro, sem perturbação (exemplo negativo). |
| `amostragem` | `temperature` e `top_p` enviados ao modelo; não valem para o O8, que usa amostragem agressiva própria. `semente` torna o lote e o split reproduzíveis. |
| `tamanho_lote` | De quantos em quantos casos o estado é salvo durante a geração. |
| `retry` | Tentativas por caso quando o Ollama ou o juiz falham. A espera entre tentativas cresce: `espera_s × nº da tentativa`. |
| `modelo`, `url_ollama`, `timeout_s` | Modelo, servidor (padrão: `OLLAMA_URL`) e timeout de cada chamada. |

Campo desconhecido ou valor fora da faixa: o job **não é criado**, e o erro aponta o campo.

> A config fica congelada no job (`config.json`). Para mudar qualquer parâmetro, crie um **novo `job_id`**. O `resume` recusa um job cuja config foi alterada, para não misturar dois lotes diferentes.

Os operadores, em resumo:

| Operador | O que faz |
|---|---|
| O1 | Troca uma entidade. |
| O2 | Inverte a polaridade. |
| O3 | Insere um detalhe não verificável. |
| O4 | Adiciona uma premissa enganosa. |
| O5 | Faz uma pergunta sem resposta na fonte. |
| O6 | Usa uma premissa falsa. |
| O7 | Fornece um contexto conflitante. |
| O8 | Usa amostragem agressiva. |

## 6. O que o job produz

```
data/alucina/jobs/<job_id>/
├── config.json               config usada (congelada)
├── estado.json               status e contagens de cada etapa
├── fatos.jsonl               fatos lidos
├── casos.jsonl               casos gerados pelos operadores (prompt, contexto, amostragem)
├── nao_aplicaveis.jsonl      pares fato × operador sem o que perturbar
├── anotado.jsonl             resposta do modelo + rótulo do juiz, um caso por linha
├── anotado.descartes.jsonl   casos que falharam após o retry, com o motivo
├── relatorio/
│   ├── relatorio.json        métricas e matrizes
│   ├── relatorio.md          relatório Markdown
│   └── relatorio.html        relatório HTML
└── dataset/
    ├── train.jsonl, val.jsonl, test.jsonl
    └── manifest.json         contagens, sha256 dos arquivos, job_id e hash da config
```

- Os arquivos de `dataset/` seguem o contrato do detector: [alucina/CONTRATO_DETECTOR.md](alucina/CONTRATO_DETECTOR.md).
- O split é estratificado por tipo de alucinação, e todas as variantes de um fato ficam no mesmo split.

## 7. Rastrear uma amostra

Para ver de onde veio uma amostra (fato de origem → operador → resposta do modelo → split):

```bash
.venv/Scripts/python -X utf8 -c "import json; from alucina.pipeline import rastrear_amostra; print(json.dumps(rastrear_amostra('data/alucina/jobs/citros-v1', 'sb100-009-O6'), ensure_ascii=False, indent=2))"
```

O id da amostra é `<id do fato>-<operador>`.

## 8. Gerar o relatório de qualidade

O pipeline gera Markdown, HTML e JSON automaticamente ao concluir a etapa de armazenamento. Os arquivos ficam em `data/alucina/jobs/<job_id>/relatorio/`.

Para gerar ou regerar o relatório separadamente:

```bash
python -m alucina.relatorio --entrada data/alucina/jobs/citros-v1/dataset --fatos tests/fixtures/alucina/fatos_citros.json --saida data/alucina/relatorios/citros-v1
```

Sem parâmetros, o módulo usa a evidência O5–O8 e a fixture de fatos existentes:

```bash
python -m alucina.relatorio
```

O relatório contém amostras únicas, entidades, domínios, taxa por operador e tipo, matriz operador × tipo observado e matriz tipo esperado × observado.

## 9. Problemas comuns

| Mensagem ou situação | O que fazer |
|---|---|
| `exige --aceito-uso-etico` | Acrescente a flag ao `run` ou ao `resume`. |
| `job '...' já existe` | Use `resume`, ou outro `job_id` na config. |
| `a config do job foi alterada` | Crie um novo job com outro `job_id`. |
| `nenhum caso anotado ... Verifique o Ollama` | Suba o Ollama (`ollama serve`) e rode `resume`. |
| `tentativa x/y falhou (falha ao chamar o Ollama)` | O Ollama não responde ou está carregando o modelo. O retry tenta de novo sozinho. |
| `status` mostra `em_andamento`, mas nada está rodando | O processo foi morto à força. Basta rodar `resume`. |
| Muitos casos em `anotado.descartes.jsonl` | Veja o `motivo` de cada caso. O job conclui sem eles; para tentar de novo, crie outro job. |

Códigos de saída da CLI:

| Código | Significado |
|---|---|
| `0` | Ok. |
| `2` | Erro de uso, de config ou de estado. |
| `130` | Interrompido por Ctrl+C (estado salvo). |

> **Não rode dois processos no mesmo job ao mesmo tempo.** Ainda não há trava para isso.

## 9. Rodar os testes do pipeline

São duas camadas de testes:

| Camada | Comando | Precisa do Ollama? | Tempo |
|---|---|---|---|
| Testes do pipeline (35) | `.venv/Scripts/python -m pytest -q tests/test_alucina_pipeline.py` | Não: usa um modelo falso (`tests/conftest.py`) | ~3 s |
| Integração com o modelo real (1) | `.venv/Scripts/python -X utf8 -m pytest -m ollama -v` | **Sim**, com `llama3.1:8b` | ~1 min |

- **Testes do pipeline:** cobrem toda a lógica, como etapas, retomada, config, retry, rastreio e CLI. São previsíveis e rodam junto com a suíte padrão (`.venv/Scripts/python -m pytest -q`).
- **Integração com o modelo real** (`tests/test_alucina_pipeline_ollama.py`):
  - roda a CLI de verdade contra o Ollama, com 4 fatos e 8 casos;
  - **mata o processo** no meio da geração, roda `status` e `resume`;
  - confere que o job conclui sem duplicar amostras, que as respostas e os rótulos reais são válidos e que um novo `resume` não chama o modelo de novo.

Rode a integração antes de mudar o pipeline, os operadores ou o juiz.

Para rodar a integração:

```bash
ollama serve                                         # em outro terminal, se o Ollama não estiver no ar
.venv/Scripts/python -X utf8 -m pytest -m ollama -v
```

- O teste de integração **fica fora** da execução padrão. O `pytest.ini` usa `-m "not ollama"`, por isso o `pytest -q` mostra `1 deselected`.
- Sem o Ollama no ar ou sem o modelo baixado, ele **falha** com a instrução do que fazer (`ollama serve` ou `ollama pull llama3.1:8b`). Ele nunca é pulado em silêncio.
- Ele verifica o funcionamento com o modelo real, **não** a qualidade dos rótulos do juiz.
