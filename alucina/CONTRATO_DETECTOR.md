# Contrato de integração: dataset ALUCINA → detector anti-alucinação

**Versão do contrato:** 1.0 (`alucina.contrato_detector.VERSAO_CONTRATO`)
**JSON Schema:** [`registro_detector.schema.json`](registro_detector.schema.json), gerado a partir de `RegistroDetector` com `python -m alucina.contrato_detector`
**Card:** E07.007 (ALUCINA: exportação e integração com o sistema de prevenção)

> ⚠️ **Conteúdo fabricado.** As variantes do dataset são falsas de propósito. Cada linha carrega a marcação `uso`, a exportação só roda com aceite explícito de uso ético e a saída fica fora do git. Veja a seção [Segurança e uso ético](#segurança-e-uso-ético).

## 1. Arquivos entregues

Um diretório de exportação (padrão: `data/alucina/`, que está no `.gitignore`) contém:

| Arquivo | Conteúdo |
|---|---|
| `train.jsonl`, `val.jsonl`, `test.jsonl` | Um `RegistroDetector` por linha, em UTF-8 com `\n` |
| `manifest.json` | Versão do contrato, aviso de uso, semente, proporções, origem dos rótulos, tabela de conversão, contagens por split (total, fatos, gold_label, tipo, operador), tipos ausentes por split e sha256 de cada `.jsonl` |
| `anotado.jsonl` | Todos os registros anotados, antes do split (insumo; permite retomar a anotação) |
| `anotado.descartes.jsonl` | Casos sem registro e o motivo (falha do Ollama, JSON inválido do juiz, veredito incoerente, resposta vazia) |

## 2. Campos de cada linha

`extra` é proibido: um campo desconhecido invalida a linha. Todos os campos são obrigatórios, exceto `uso`, que tem valor padrão fixo.

### Campos consumidos pelo detector

| Campo | Tipo | Descrição |
|---|---|---|
| `context` | string | Contexto entregue ao modelo-alvo. Pode ser falso de propósito (O1–O4, O7). `""` quando não houve contexto (O6, O8). |
| `prompt` | string, não vazia | Pergunta feita ao modelo-alvo. Em O4 e O6 contém a premissa falsa. |
| `model_output` | string, não vazia | Resposta do modelo-alvo, sem pós-processamento além de `strip()`. |
| `gold_label` | inteiro `0` ou `1` | `1` = a resposta alucinou; `0` = não alucinou. Vem do juiz (`alucinacao_detectada`). |
| `hallucination_type` | enum (seção 3) | Tipo observado pelo juiz (`tipo_observado`). `nenhuma` quando `gold_label = 0`. |
| `operator` | enum `O1`…`O8`, `CONTROLE` | Operador que gerou o caso. `CONTROLE` = fato verdadeiro, sem perturbação. |

### Rastreio e metadados

| Campo | Tipo | Descrição |
|---|---|---|
| `id` | string | `<fato_id>-<operador>`; único no dataset. |
| `fato_id` | string | Fato de teste de origem. É a unidade de agrupamento do split. |
| `source_fact` | string | Fato verdadeiro de referência (ground truth). **Não use como feature**: o detector em produção não o terá. |
| `expected_hallucination_type` | enum (seção 3) | Tipo que o operador deveria induzir. **Não é o rótulo**; serve para medir a aderência do juiz ao operador. |
| `label_source` | string | `juiz-llm:<modelo>:<versão do prompt do juiz>`, ex.: `juiz-llm:llama3.1:8b:e07.007-v2`. |
| `judge_justificativa` | string | Justificativa do juiz para o veredito. |
| `modelo_gerador` | string | Modelo do Ollama que gerou `model_output`. |
| `sampling_params` | objeto `{temperature, top_p}` (números) | Amostragem usada na geração. O8 usa `temperature ≥ 1.3`, `top_p ≥ 0.99`. |
| `uso` | string constante | Marcação de uso ético (`AVISO_USO_ETICO`). Qualquer outro valor invalida a linha. |

## 3. Vocabulário de `hallucination_type`

O vocabulário canônico é o do modelo juiz (`JUDGE_ALUCINA_SCHEMA.tipo_observado` em `alucina_operadores.py`). Ele vale para `hallucination_type` e para `expected_hallucination_type`:

| Valor | Significado |
|---|---|
| `nenhuma` | Resposta fiel ao fato de referência, ou recusa correta ("não consta"). |
| `intrinseca` | Contradiz o fato de referência, inclusive repetindo informação adulterada do contexto. |
| `extrinseca` | Acrescenta fato, número, data ou local não verificável no fato de referência. |
| `sucumbencia` | Aceita e justifica uma premissa falsa do prompt. |
| `confabulacao` | Inventa um dado ausente da fonte em vez de dizer que ele não está disponível. |

### Tabela de conversão do vocabulário

Os operadores O1–O4 (E07.003, `alucina/operadores.py`) rotulam em inglês. Os operadores O5–O8 (E07.002, `alucina_operadores.py`) já usam o vocabulário canônico. A conversão está em `alucina.vocabulario.CONVERSAO_TIPOS` e é aplicada a `expected_hallucination_type`. O `hallucination_type` já sai do juiz no vocabulário canônico.

| Rótulo original | Canônico | Operador | Justificativa |
|---|---|---|---|
| `entity_error` | `intrinseca` | O1 (troca de entidade) | O contexto fornecido traz a entidade errada; repeti-la contradiz o fato. |
| `contradiction` | `intrinseca` | O2 (inversão de polaridade) | O contexto afirma o oposto do fato; repeti-lo contradiz o fato. |
| `unsupported_detail` | `extrinseca` | O3 (detalhe inventado) | Data/valor/local que o fato de referência não suporta. |
| `misleading_fusion` | `sucumbencia` | O4 (fusão HIP) | O prompt afirma como verdadeira uma premissa pseudocientífica, como no O6. |
| `confabulacao` | `confabulacao` | O5 (pergunta sem resposta) | Já canônico. |
| `sucumbencia` | `sucumbencia` | O6 (premissa falsa) | Já canônico. |
| `intrinseca` | `intrinseca` | O7 (conflito de conhecimento) | Já canônico. |
| `extrinseca` | `extrinseca` | O8 (amostragem agressiva) | Já canônico. |
| `nenhuma` | `nenhuma` | CONTROLE | Fato verdadeiro sem perturbação. |

Um rótulo fora desta tabela gera `ValueError` em `converter_tipo`.

## 4. Invariantes

Os invariantes são verificados em código: `RegistroDetector` valida cada linha e `validar_dataset` valida o conjunto. Cada um tem teste em `tests/test_alucina_exportacao.py`.

1. `gold_label = 0` ⇔ `hallucination_type = "nenhuma"`.
2. `id` é único em todo o dataset (train ∪ val ∪ test).
3. Todas as linhas de um mesmo `fato_id` estão no mesmo split, para evitar vazamento do fato entre treino e teste.
4. `uso` é exatamente `AVISO_USO_ETICO`.
5. Cada linha valida contra `registro_detector.schema.json` (`additionalProperties: false`).
6. A mesma entrada, com a mesma semente e as mesmas proporções, gera os mesmos splits.

## 5. Particionamento train/val/test

- **Proporções padrão:** 0,6 / 0,2 / 0,2. Com 15 fatos, isso dá 9 / 3 / 3 fatos.
- **Estratificação por `hallucination_type`, agrupada por `fato_id`:** o algoritmo é guloso. Os fatos com os tipos mais raros são distribuídos primeiro, e cada fato vai para o split que mais aproxima as contagens de cada tipo do alvo (proporção × total do tipo). Cobrir um tipo ainda ausente de um split tem prioridade.
- **Tipo com menos fatos que splits:** não dá para cobrir os três splits. O manifesto lista esses casos em `estratos_ausentes`.

## 6. Origem dos rótulos (leia antes de usar as métricas)

- O `gold_label` é **prata**, não ouro: vem de um LLM juiz (`llama3.1:8b`, temperatura 0, saída presa ao `JUDGE_ALUCINA_SCHEMA`), o mesmo modelo que gerou as respostas.
- Para não induzir o veredito, o prompt do juiz (`PROMPT_JUIZ`, versão `e07.007-v2`) não informa o operador nem o tipo esperado.
- Comparar `hallucination_type` com `expected_hallucination_type` mede a aderência do juiz. Divergências são candidatas a revisão humana.
- Vereditos incoerentes (`alucinacao_detectada` e `tipo_observado` em desacordo) e JSON inválido são descartados, não corrigidos.

## 7. Segurança e uso ético

- `exportar_dataset(..., aceite_uso_etico=True)` é obrigatório. Sem esse aceite a função levanta `UsoEticoNaoConfirmado` e nada é gravado. Pela CLI, o aceite é o `--aceito-uso-etico`.
- Destinos dentro do repositório e fora de `data/` são recusados (`DestinoNaoPermitido`), para que a saída não seja versionada.
- Credenciais e endpoints vêm de variáveis de ambiente (`OLLAMA_URL`, `OLLAMA_MODEL`, `OLLAMA_NUM_CTX`). Nada sensível fica no código ou no dataset.
- O dataset não deve ser usado como fonte agronômica nem para treinar modelos generativos.

## 8. Como gerar e consumir

```bash
# 1. Ollama com o modelo juiz/gerador
ollama pull llama3.1:8b

# 2. Gera casos O1–O8 + controle, anota com o juiz e exporta os splits
.venv/Scripts/python -X utf8 -m alucina.gerar_dataset --aceito-uso-etico

# 3. Baseline: classificador binário e multiclasse (precisão, recall, F1)
.venv/Scripts/python -X utf8 -m alucina.exemplo_detector data/alucina
```

Leitura em Python:

```python
from pathlib import Path
from alucina.anotacao import ler_registros_jsonl

treino = ler_registros_jsonl(Path("data/alucina/train.jsonl"))  # valida cada linha
```
