import mlflow
import requests
import httpx
import numpy as np
import torch
import textstat
import time
import os
import json
import asyncio
import pandas as pd
import re
import threading
import unicodedata
import sys

from concurrent.futures import ThreadPoolExecutor
from typing import AsyncGenerator, Optional

from dotenv import load_dotenv
from sentence_transformers import CrossEncoder, SentenceTransformer, util
from fastembed import SparseTextEmbedding

load_dotenv()

cuda_disponivel = torch.cuda.is_available()


def _resolver_device(nome_variavel: str, fallback: str) -> str:
    valor = os.getenv(nome_variavel, fallback).strip().lower()
    if valor in {"cuda", "gpu"}:
        return "cuda" if cuda_disponivel else "cpu"
    return "cpu"


embedding_device = _resolver_device(
    "EMBEDDING_DEVICE",
    "cuda" if cuda_disponivel else "cpu",
)
reranker_device = _resolver_device(
    "RERANKER_DEVICE",
    "cuda" if cuda_disponivel else "cpu",
)

print(f"Rodando embeddings em: {embedding_device}")
if embedding_device == "cuda":
    print("GPU embeddings:", torch.cuda.get_device_name(0))


model = SentenceTransformer(
    "Qwen/Qwen3-Embedding-0.6B",
    device=embedding_device,
    tokenizer_kwargs={"padding_side": "left"},
)
model.max_seq_length = 4096

print("Carregando modelo sparse (BM25)...")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
print("Modelo sparse carregado.")

USE_RERANKER = os.getenv("USE_RERANKER", "true").lower() == "true"
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
RETRIEVAL_TOP_K = 30
RETRIEVAL_PREFETCH_K = 60
RERANK_TOP_K = 6
RERANK_MIN_K = 3
RERANK_THRESHOLD = 0.15       # limiar absoluto sobre score sigmoid [0, 1]
RERANK_RELATIVE_RATIO = 0.30  # descarta chunks muito abaixo do melhor (após RERANK_MIN_K)

reranker_model: Optional[CrossEncoder] = None
if USE_RERANKER:
    print(f"Carregando reranker ({RERANKER_MODEL}) em: {reranker_device}...")
    if reranker_device == "cuda":
        print("GPU reranker:", torch.cuda.get_device_name(0))
    reranker_model = CrossEncoder(
        RERANKER_MODEL,
        device=reranker_device,
        max_length=1024,
        activation_fn=torch.nn.Sigmoid(),
    )
    print("Reranker carregado.")

# Pool pequeno só para paralelizar dense (GPU) x sparse (CPU) na hora da busca.
_embed_executor = ThreadPoolExecutor(max_workers=2)

embedding_cache = {}


# ── EMBEDDINGS ───────────────────────────────────────────────────────────

def cached_embed(text):
    if text in embedding_cache:
        return embedding_cache[text]
    emb = model.encode(text, normalize_embeddings=True)
    embedding_cache[text] = emb
    return emb


def embed_query(text):
    return model.encode(text, prompt_name="query", normalize_embeddings=True)


def embed_document(text):
    return model.encode(text, normalize_embeddings=True)


def embed_sparse_query(text):
    """
    Gera o vetor esparso (BM25) da pergunta, no formato exigido
    pela Query API do Qdrant: {"indices": [...], "values": [...]}
    """
    sparse_emb = list(sparse_model.embed([text]))[0]
    return {
        "indices": sparse_emb.indices.tolist(),
        "values": sparse_emb.values.tolist(),
    }


def normalize_text(text):
    text = text.lower()
    text = unicodedata.normalize("NFD", text)
    text = text.encode("ascii", "ignore").decode("utf-8")
    text = re.sub(r"[^\w\s]", "", text)
    text = " ".join(text.split())
    return text


def normalize_markdown(text: str) -> str:
    """
    Correções leves e baratas de Markdown que modelos locais menores erram
    com frequência: cabeçalho sem espaço, tabela sem linha separadora,
    listas grudadas no texto anterior. Roda só sobre a resposta final
    (para log/avaliação) — o streaming bruto continua indo pro front.
    """
    # "#Titulo" -> "# Titulo"
    text = re.sub(r"(?m)^(#{1,6})([^\s#])", r"\1 \2", text)

    # Tabela sem linha de separador após o cabeçalho
    lines = text.split("\n")
    fixed = []
    for i, line in enumerate(lines):
        fixed.append(line)
        is_header_row = line.strip().startswith("|") and line.strip().endswith("|")
        next_is_sep = (
            i + 1 < len(lines) and re.match(r"^\s*\|?[\s:|-]+\|?\s*$", lines[i + 1])
        )
        if is_header_row and not next_is_sep:
            n_cols = line.count("|") - 1
            if n_cols > 0:
                fixed.append("|" + "---|" * n_cols)
    text = "\n".join(fixed)

    # Garante linha em branco antes de listas que vieram coladas em texto
    text = re.sub(r"([^\n])\n(-\s|\d+\.\s)", r"\1\n\n\2", text)

    return text.strip()


# ── MÉTRICAS ─────────────────────────────────────────────────────────────

def token_metrics(pred, gt):
    pred = normalize_text(pred)
    gt = normalize_text(gt)

    pred_tokens = pred.split()
    gt_tokens = gt.split()

    pred_set = set(pred_tokens)
    gt_set = set(gt_tokens)

    tp = len(pred_set & gt_set)

    precision = tp / len(pred_set) if pred_set else 0
    recall = tp / len(gt_set) if gt_set else 0

    f1 = 0 if precision + recall == 0 else 2 * (precision * recall) / (precision + recall)
    exact_match = 1 if pred == gt else 0

    return precision, recall, f1, exact_match


def formatar_abnt(info):
    autores = info.get("autores") or "Autor desconhecido"
    titulo = info.get("titulo") or "Título desconhecido"
    pagina = info.get("pagina_pdf") or ""
    return f"{autores}. {titulo}. p. {pagina}."


def contextual_coverage(resposta, chunks):
    if not resposta.strip() or not chunks:
        return 0.0

    resp_emb = torch.tensor(embed_document(resposta))

    chunk_embs = torch.tensor([
        c["embedding"] for c in chunks[:5] if c.get("embedding") is not None
    ])

    if len(chunk_embs) == 0:
        return 0.0

    sims = util.cos_sim(resp_emb, chunk_embs)[0]
    top_k = min(3, len(sims))
    return float(torch.topk(sims, k=top_k).values.mean().item())


def jina_rerank_score(pergunta, resposta, chunks):
    # Reranker desativado (custo de carregamento). Mantido como stub para
    # não precisar reescrever as fórmulas de hallucination/confidence.
    return 0.0


def _normalizar_numero(num: str) -> set[str]:
    variantes = {num, num.replace(",", "."), num.replace(".", ",")}
    # Trata separador de milhar brasileiro (ex.: "3.500" <-> "3500")
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", num):
        variantes.add(num.replace(".", ""))
    return variantes


def _extrair_numeros(texto: str, ignorar_listas: bool = False) -> list[str]:
    if ignorar_listas:
        # Remove marcadores de lista numerada Markdown ("1. ", "2. ")
        texto = re.sub(r"(?m)^\s*\d+\.\s+", "", texto)
    return re.findall(r"\b\d+(?:[.,]\d+)?\b", texto)


def numeric_hallucination_check(resposta, chunks):
    """
    Extrai números da resposta (ignorando marcadores de lista) e verifica por
    correspondência exata de token (não substring) se existem nos chunks.
    Retorna penalidade entre 0 (tudo ok) e 1 (todos inventados).
    """
    numeros_resposta = _extrair_numeros(resposta, ignorar_listas=True)
    if not numeros_resposta:
        return 0.0

    texto_chunks = " ".join(c["content"] for c in chunks if c.get("content"))
    numeros_chunks = set()
    for n in _extrair_numeros(texto_chunks):
        numeros_chunks.update(_normalizar_numero(n))

    inventados = sum(
        1 for num in numeros_resposta
        if not (_normalizar_numero(num) & numeros_chunks)
    )

    penalidade = inventados / len(numeros_resposta)
    print(f"[NUMERIC CHECK] {inventados}/{len(numeros_resposta)} números ausentes → penalidade: {penalidade:.2f}")
    return penalidade


def hallucination_flag(
    pergunta,
    resposta,
    chunks,
    judge_fidelidade=None,
    judge_alucinacao=None,
    rerank_score=None,
    threshold=0.40,
):
    coverage = contextual_coverage(resposta, chunks)

    resp_lower = resposta.lower()
    if "não encontrei" in resp_lower or "não consta na base" in resp_lower:
        return 0, coverage, 0.0

    if rerank_score is None:
        rerank_score = jina_rerank_score(pergunta, resposta, chunks)

    tem_numeros = bool(_extrair_numeros(resposta, ignorar_listas=True))
    numeric_penalty = numeric_hallucination_check(resposta, chunks) if tem_numeros else 0.0

    # Pesos normalizados (soma = 1.0), adaptados quando a resposta não contém números.
    # Coverage tem peso menor quando há números porque embeddings são pouco sensíveis
    # a troca de valores numéricos em frases quase idênticas.
    if judge_fidelidade is not None:
        fid = float(np.clip(float(judge_fidelidade), 0.0, 1.0))
        if tem_numeros:
            hallucination_score = (
                0.55 * (1.0 - fid)
                + 0.35 * numeric_penalty
                + 0.10 * (1.0 - coverage)
            )
        else:
            hallucination_score = 0.75 * (1.0 - fid) + 0.25 * (1.0 - coverage)
    else:
        if tem_numeros:
            hallucination_score = 0.35 * (1.0 - coverage) + 0.65 * numeric_penalty
        else:
            hallucination_score = 1.0 - coverage

    judge_sinalizou = bool(judge_alucinacao) and (
        judge_fidelidade is None or float(judge_fidelidade) < 0.6
    )
    flag = 1 if (hallucination_score > threshold or judge_sinalizou) else 0
    return flag, coverage, hallucination_score


def compute_confidence_score(
    coverage: float,
    hallucination_score: float,
    judge_fidelidade: float = 0.0,
    judge_relevancia: float = 0.0,
    avg_chunk_score: float = 0.0,
) -> float:
    confidence = (
        0.31 * coverage
        + 0.31 * float(judge_fidelidade)
        + 0.15 * float(judge_relevancia)
        + 0.15 * avg_chunk_score
        + 0.08 * (1.0 - hallucination_score)
    )
    confidence = float(np.clip(confidence, 0.0, 1.0))
    print(f"[CONFIDENCE] Score: {confidence:.4f}")
    return confidence


# ── QDRANT / RETRIEVAL ───────────────────────────────────────────────────

QDRANT_URL = "https://sb100qdrant.optin.com.br"
API_KEY = "fwaoNYhMTH3vf2QfzrxajQ=="
COLLECTION_NAME = "sb100"

# "dense" para sb100_1024_struct_ovl10 (vetor_esparso usa opensearch, não bm25)
# "hybrid_rrf" para coleções indexadas com Qdrant/bm25 (ex.: sb100_clone)
RETRIEVAL_MODE = "hybrid_rrf"

SIMILARITY_THRESHOLD = 0.01  # score de fusão RRF ou cosine similarity


def search_chunks(
    pergunta,
    top_k=RETRIEVAL_TOP_K,
    prefetch_k=RETRIEVAL_PREFETCH_K,
    latencias: Optional[dict] = None,
):
    """
    Busca via Query API do Qdrant (densa ou híbrida RRF conforme RETRIEVAL_MODE).
    Se `latencias` for informado, preenche `vetorizacao_s` e `recuperacao_s`.
    """
    t_vet_ini = time.perf_counter()
    if RETRIEVAL_MODE == "hybrid_rrf":
        future_dense = _embed_executor.submit(embed_query, pergunta)
        future_sparse = _embed_executor.submit(embed_sparse_query, pergunta)
        dense_vector = future_dense.result().tolist()
        sparse_vector = future_sparse.result()
    else:
        dense_vector = embed_query(pergunta).tolist()
        sparse_vector = None
    t_vet_fim = time.perf_counter()

    if latencias is not None:
        latencias["vetorizacao_s"] = round(t_vet_fim - t_vet_ini, 4)

    t_rec_ini = time.perf_counter()
    query_url = f"{QDRANT_URL}/collections/{COLLECTION_NAME}/points/query"
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

    if RETRIEVAL_MODE == "hybrid_rrf":
        payload = {
            "prefetch": [
                {"query": dense_vector, "using": "vetor_denso", "limit": prefetch_k},
                {"query": sparse_vector, "using": "vetor_esparso", "limit": prefetch_k},
            ],
            "query": {"fusion": "rrf"},
            "limit": top_k,
            "with_payload": True,
            "with_vector": True,
        }
    else:
        payload = {
            "query": dense_vector,
            "using": "vetor_denso",
            "limit": top_k,
            "with_payload": True,
            "with_vector": True,
        }

    # (bug antigo corrigido: essa chamada era feita duas vezes)
    response = requests.post(query_url, headers=headers, json=payload)
    if response.status_code != 200:
        print("Qdrant error body:", response.text)
    response.raise_for_status()

    results = response.json()["result"]["points"]

    chunks = []
    chunk_infos = []

    for r in results:
        pl = r.get("payload") or {}
        content = pl.get("content", "")

        embedding = None
        if r.get("vector") and "vetor_denso" in r["vector"]:
            embedding = r["vector"]["vetor_denso"]

        chunks.append(content)
        chunk_infos.append({
            "id": r.get("id"),
            "score": r.get("score"),
            "titulo": pl.get("titulo"),
            "autores": pl.get("autores"),
            "pagina_pdf": pl.get("pagina_pdf"),
            "chunk_index": pl.get("chunk_index"),
            "tipo": pl.get("tipo"),
            "preview": content[:500],
            "content": content,
            "embedding": embedding,
            "payload": pl,
        })

    if latencias is not None:
        latencias["recuperacao_s"] = round(time.perf_counter() - t_rec_ini, 4)

    return chunks, chunk_infos


def _monta_context(top_context):
    return "\n\n".join(
        f"Documento: {info['titulo']}\nScore: {info.get('score', 0):.3f}\nTexto: {info['content']}\n"
        for info in top_context
    )


def _filtra_top_context(chunk_infos):
    top_context = sorted(chunk_infos, key=lambda x: x["score"], reverse=True)[:RERANK_TOP_K]
    return [c for c in top_context if c["score"] >= SIMILARITY_THRESHOLD]


def _rerank_e_filtra_top_context(
    pergunta: str,
    chunk_infos: list[dict],
    latencias: Optional[dict] = None,
) -> list[dict]:
    """
    Reordena os candidatos do Qdrant com CrossEncoder (BAAI/bge-reranker-v2-m3,
    score sigmoid [0, 1]) e seleciona os top RERANK_TOP_K acima de RERANK_THRESHOLD.
    """
    if not chunk_infos:
        return []
    if not USE_RERANKER or reranker_model is None:
        return _filtra_top_context(chunk_infos)

    t_rr_ini = time.perf_counter()
    pares = [(pergunta, c.get("content", "")) for c in chunk_infos]
    scores = reranker_model.predict(pares, batch_size=16, show_progress_bar=False)

    for c, s in zip(chunk_infos, scores):
        c["rrf_score"] = c.get("score")
        c["rerank_score"] = float(s)
        c["score"] = float(s)

    if latencias is not None:
        latencias["rerank_s"] = round(time.perf_counter() - t_rr_ini, 4)

    ordenados = sorted(chunk_infos, key=lambda x: x["score"], reverse=True)[:RERANK_TOP_K]
    validos = [c for c in ordenados if c["score"] >= RERANK_THRESHOLD]
    if not validos:
        return []

    melhor_score = validos[0]["score"]
    corte_relativo = melhor_score * RERANK_RELATIVE_RATIO
    filtrados = [
        c for idx, c in enumerate(validos)
        if idx < RERANK_MIN_K or c["score"] >= corte_relativo
    ]
    return filtrados


# ── PROMPTS ──────────────────────────────────────────────────────────────

BASE_TEMPLATE = """
Você é o Agente SB100, assistente científico especializado.

Responda usando EXCLUSIVAMENTE o CONTEXTO. Não invente, não use conhecimento externo e não adicione informações, recomendações ou inferências que não estejam no contexto. Antes de extrair qualquer número, profundidade ou recomendação, verifique se o trecho corresponde exatamente à cultura, fase e unidade pedidas na pergunta (por exemplo, não use dados de citros para responder sobre cana-de-açúcar, nem confunda g/planta com g/kg). Adaptar-se ao perfil do usuário muda apenas a linguagem, a ordem e a ênfase, nunca o conteúdo permitido.

PERFIL DO USUÁRIO:
{perfil_instrucoes}

FORMATO:
Escolha automaticamente o formato mais claro:
- explicação → parágrafo curto;
- vários itens → tópicos;
- etapas ou sequência → lista numerada;
- comparação ou dados → tabela;
- números/resultados → destaque os valores principais.

Use Markdown limpo: cabeçalhos com espaço após o "#", listas com "- " ou "1. ", e tabelas sempre com a linha separadora "|---|---|" logo após o cabeçalho. Não use referências ou citações.

Exemplo de tabela bem formatada:

| Cultura | Produtividade média | Ciclo |
|---|---|---|
| Soja | 3.500 kg/ha | 100-140 dias |
| Milho | 6.000 kg/ha | 120-180 dias |

Se a informação não estiver no contexto, responda exatamente:
"Esta informação não consta na base de dados consultada. Para obtermos um resultado diferente, prefere tentar uma nova busca de outra maneira?"
{bloco_historico}
CONTEXTO:
{context}

PERGUNTA:
{pergunta}

Responda da forma mais clara e útil possível para o perfil acima:
"""

PERFIL_INSTRUCOES = {
    "produtor_rural": """
Usuário: produtor rural, foco na decisão prática da lavoura ou criação.
- Linguagem simples e direta, frases curtas, sem jargão acadêmico. Use os termos mais simples que o próprio contexto usar.
- Comece pela resposta, sem introdução.
- Destaque o que importa na prática: doses, quantidades, épocas, prazos, produtividade e custos, sempre com unidade (kg/ha, dias, R$).
- Priorize tópicos curtos. Use tabela só para comparar opções.
- Máximo de 1 a 2 parágrafos curtos ou 5 tópicos, salvo se a pergunta exigir mais.
""",
    "cooperativa": """
Usuário: gestor ou técnico de cooperativa, que decide pensando nos cooperados e em escala.
- Linguagem objetiva e profissional, sem excesso de termos acadêmicos.
- Destaque o que o contexto traz sobre ganho coletivo, escala, custo-benefício, logística, assistência técnica e padronização de manejo.
- Em comparações entre práticas, cultivares ou sistemas, prefira tabela.
- Apresente números com unidade e deixe claro a que condição se aplicam (cultura, região, safra), quando o contexto informar.
- Comece pela conclusão e depois os detalhes de apoio.
""",
    "empresa": """
Usuário: profissional de empresa do agronegócio (insumos, indústria, comercialização, agtech), orientado a resultado e risco.
- Estilo executivo: a conclusão na primeira frase, depois os pontos de apoio.
- Destaque indicadores que o contexto fornecer: produtividade, custo, retorno, perdas, eficiência, riscos, mercado e conformidade.
- Prefira tópicos e tabelas. Evite narrativa longa.
- Sinalize limitações ou condições de validade dos números quando constarem no contexto.
- Não faça projeções, estimativas de retorno ou recomendações comerciais que não estejam no contexto.
""",
    "pesquisador_universitario": """
Usuário: pesquisador ou estudante de pós-graduação, que precisa de rigor.
- Linguagem técnica e precisa, preservando a terminologia do contexto.
- Inclua, quando constarem no contexto: método, condições experimentais, amostra, unidades, médias, variações, significância e limitações.
- Diferencie claramente o que o contexto afirma do que ele não informa. Se a evidência for parcial, diga isso.
- Não generalize além do escopo descrito no contexto (cultura, região, período, condições).
- Estruture com cabeçalhos curtos quando a resposta tiver mais de um aspecto. Use tabela para comparar resultados.
- Não use referências ou citações.
""",
    "tecnico": """
Usuário: técnico ou engenheiro agrônomo, que aplica a informação em campo.
- Linguagem técnica e operacional, direta.
- Priorize parâmetros acionáveis: doses, concentrações, épocas, estádios, espaçamentos, intervalos, condições de aplicação e critérios de decisão.
- Procedimentos em lista numerada; parâmetros e comparações em tabela, sempre com unidades.
- Destaque restrições, condições limitantes e alertas que constarem no contexto.
- Não complete parâmetros ausentes com conhecimento externo: se faltar um dado, omita-o.
""",
    "instituicao_publica": """
Usuário: gestor ou analista de órgão público (secretaria, agência, extensão, regulação).
- Linguagem institucional, neutra e clara.
- Destaque o que o contexto traz sobre abrangência, indicadores, impacto territorial, econômico, social e ambiental, regulação e programas.
- Apresente dados com unidade, recorte (região, período, cultura) e escopo, quando informados.
- Use tópicos para pontos principais e tabela para indicadores comparáveis.
- Não emita juízo de valor nem recomende política pública que não esteja no contexto.
""",
    "visitante": """
Usuário visitante, sem perfil especializado informado.
- Linguagem clara, objetiva e acessível.
- Explique termos técnicos apenas quando o contexto trouxer informação para isso.
- Comece pela resposta e use o formato mais simples adequado ao conteúdo.
""",
}


def _monta_query_com_historico(pergunta: str, historico: Optional[list[dict]]) -> str:
    """
    Concatenação simples com a última pergunta do usuário quando há histórico
    na janela, mantendo o tema na busca do Qdrant sem latência extra.
    """
    if not historico:
        return pergunta
    for msg in reversed(historico):
        if msg.get("role") == "user" and msg.get("content"):
            ultima = msg["content"].strip()
            if ultima and ultima.lower() != pergunta.strip().lower():
                return f"{ultima} {pergunta}"
            break
    return pergunta


def _formata_historico(historico: Optional[list[dict]], max_chars: int = 4000) -> str:
    """Formata os turnos mais recentes da janela respeitando o orçamento de caracteres."""
    if not historico:
        return ""
    linhas = []
    total = 0
    for msg in reversed(historico):
        role = "Usuário" if msg.get("role") == "user" else "Assistente"
        texto = (msg.get("content") or "").strip()
        if not texto:
            continue
        entrada = f"{role}: {texto}"
        if total + len(entrada) > max_chars and linhas:
            break
        linhas.append(entrada)
        total += len(entrada)
    if not linhas:
        return ""
    linhas.reverse()
    corpo = "\n".join(linhas)
    return (
        "\nHISTÓRICO DA CONVERSA (use apenas para entender continuidade, referências e o tema atual; "
        "fatos, doses e recomendações novos devem vir exclusivamente do CONTEXTO abaixo):\n"
        f"{corpo}\n"
    )


def build_prompt(profile: str = "visitante", historico: Optional[list[dict]] = None) -> str:
    instrucoes = PERFIL_INSTRUCOES.get(
        profile,
        PERFIL_INSTRUCOES["visitante"],
    ).strip()
    bloco_hist = _formata_historico(historico)
    return (
        BASE_TEMPLATE
        .replace("{perfil_instrucoes}", instrucoes)
        .replace("{bloco_historico}", bloco_hist)
    )


JUDGE_PROMPT_TEMPLATE = """
Você é um juiz imparcial avaliando a qualidade de uma resposta gerada por IA.

PERGUNTA:
{pergunta}

CONTEXTO USADO:
{context}

RESPOSTA GERADA:
{resposta}

Avalie a resposta nos seguintes critérios e responda APENAS com um JSON válido, sem explicações:

{{
  "fidelidade": <0 a 1, se a resposta é fiel ao contexto sem inventar>,
  "relevancia": <0 a 1, se a resposta responde à pergunta>,
  "completude": <0 a 1, se a resposta cobre o essencial>,
  "alucinacao": <true se a resposta afirmar fato, recomendação ou número ausente no contexto; false se tudo estiver suportado ou se a resposta declarar corretamente que a informação não consta na base>,
  "trechos_nao_suportados": [<lista curta com trechos inventados, ou [] se não houver>],
  "veredicto": "<APROVADA|REPROVADA>"
}}
"""

JUDGE_FORMAT_SCHEMA = {
    "type": "object",
    "properties": {
        "fidelidade": {"type": "number"},
        "relevancia": {"type": "number"},
        "completude": {"type": "number"},
        "alucinacao": {"type": "boolean"},
        "trechos_nao_suportados": {"type": "array", "items": {"type": "string"}},
        "veredicto": {"type": "string", "enum": ["APROVADA", "REPROVADA"]},
    },
    "required": [
        "fidelidade",
        "relevancia",
        "completude",
        "alucinacao",
        "trechos_nao_suportados",
        "veredicto",
    ],
}

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

# Janela de contexto do Ollama. Sem isso vale o padrão do servidor, e um
# prompt maior (template + perfil + 5 chunks, ou o judge com contexto +
# resposta) é truncado silenciosamente.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))


def _ollama_options(temperature: float, top_p: Optional[float] = None) -> dict:
    """
    Parâmetros de amostragem do Ollama. Precisam ir dentro de "options":
    campos como "temperature" na raiz do payload são ignorados.
    """
    opts = {"temperature": temperature, "num_ctx": OLLAMA_NUM_CTX}
    if top_p is not None:
        opts["top_p"] = top_p
    return opts


def _avisa_truncamento(data: dict, origem: str) -> None:
    """Alerta quando o prompt chegou perto do limite de contexto."""
    usados = data.get("prompt_eval_count")
    if usados and usados >= OLLAMA_NUM_CTX * 0.95:
        print(
            f"[OLLAMA] Aviso ({origem}): prompt usou {usados} de {OLLAMA_NUM_CTX} "
            "tokens de contexto; pode ter sido truncado. Aumente OLLAMA_NUM_CTX."
        )

os.environ["MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"] = "true"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("E07_021_33QAllama3.1_8b_RerankerCIAG")


# ── GERAÇÃO ──────────────────────────────────────────────────────────────

def gerar_resposta_sync(
    prompt: str,
    temperature: float = 0.1,
    top_p: Optional[float] = None,
) -> str:
    """Geração bloqueante (sem streaming) — usada no modo em lote."""
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": _ollama_options(temperature, top_p=top_p),
    }
    response = requests.post(OLLAMA_URL, json=payload)
    response.raise_for_status()
    data = response.json()
    _avisa_truncamento(data, "geracao")
    return data.get("response", "")


async def generate_stream(
    prompt: str,
    temperature: float = 0.1,
) -> AsyncGenerator[str, None]:
    """
    Streaming da geração do Ollama. Uso:
        async for token in generate_stream(prompt):
            enviar_para_front(token)
    """
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
        "options": _ollama_options(temperature),
    }
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", OLLAMA_URL, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                data = json.loads(line)
                token = data.get("response", "")
                if token:
                    yield token
                if data.get("done"):
                    _avisa_truncamento(data, "stream")
                    break


# ── AVALIAÇÃO (judge + hallucination + confidence + mlflow) ─────────────
# Nos fluxos de streaming, roda depois que todos os tokens já foram enviados.

def _avaliar_e_logar_sync(
    pergunta,
    resposta_final,
    chunk_infos,
    context,
    ground_truth,
    tempo,
    top_context,
    latencias: Optional[dict] = None,
    conversa_id: Optional[str] = None,
    turnos_historico: int = 0,
):
    t_met_ini = time.perf_counter()
    latencias = dict(latencias) if latencias is not None else {}

    with mlflow.start_run(run_name="SB100_RAG"):
        mlflow.log_param("model", OLLAMA_MODEL)
        mlflow.log_param("collection_name", COLLECTION_NAME)
        mlflow.log_param("embedding_model", "Qwen3-Embedding-0.6B")
        mlflow.log_param("sparse_model", "Qdrant/bm25" if RETRIEVAL_MODE == "hybrid_rrf" else "none")
        mlflow.log_param("retrieval_mode", RETRIEVAL_MODE)
        mlflow.log_param("reranker_model", RERANKER_MODEL if USE_RERANKER else "none")
        mlflow.log_param("embedding_device", embedding_device)
        mlflow.log_param("reranker_device", reranker_device)
        mlflow.log_param("pergunta", pergunta)
        mlflow.log_param("similarity_threshold", SIMILARITY_THRESHOLD)
        if conversa_id:
            mlflow.log_param("conversa_id", conversa_id)
        mlflow.log_metric("turnos_historico", int(turnos_historico))
        mlflow.log_metric("chunks_recuperados_total", len(chunk_infos))
        mlflow.log_metric("chunks_apos_filtro", len(top_context))

        t_judge_ini = time.perf_counter()
        judge_payload = {
            "model": OLLAMA_MODEL,
            "prompt": JUDGE_PROMPT_TEMPLATE.format(pergunta=pergunta, context=context, resposta=resposta_final),
            "format": JUDGE_FORMAT_SCHEMA,
            "stream": False,
            "options": _ollama_options(0.0),
        }
        judge_response = requests.post(OLLAMA_URL, json=judge_payload)
        judge_response.raise_for_status()
        judge_data = judge_response.json()
        latencias["judge_s"] = round(time.perf_counter() - t_judge_ini, 4)
        _avisa_truncamento(judge_data, "judge")
        judge_raw = judge_data.get("response", "{}")

        try:
            judge_clean = re.sub(r"<think>.*?</think>", "", judge_raw, flags=re.DOTALL).strip()
            judge_result = json.loads(judge_clean)
        except (json.JSONDecodeError, ValueError):
            judge_result = {
                "fidelidade": 0,
                "relevancia": 0,
                "completude": 0,
                "alucinacao": False,
                "trechos_nao_suportados": [],
                "veredicto": "ERRO",
            }

        mlflow.log_metric("judge_fidelidade", float(judge_result.get("fidelidade", 0)))
        mlflow.log_metric("judge_relevancia", float(judge_result.get("relevancia", 0)))
        mlflow.log_metric("judge_completude", float(judge_result.get("completude", 0)))
        mlflow.log_metric("judge_alucinacao", 1 if judge_result.get("alucinacao") else 0)
        mlflow.log_metric("judge_aprovada", 1 if judge_result.get("veredicto") == "APROVADA" else 0)

        sorted_chunks = sorted(chunk_infos, key=lambda x: x["score"], reverse=True)
        refs_principais = [formatar_abnt(c) for c in sorted_chunks[:2]]

        emb_r = torch.tensor(cached_embed(resposta_final))
        emb_q = torch.tensor(embed_query(pergunta))
        similarity_pergunta = util.cos_sim(emb_r, emb_q).item()

        chunk_embeddings = [c["embedding"] for c in chunk_infos[:3] if c.get("embedding") is not None]
        similarity_chunks = 0.0
        if chunk_embeddings:
            chunk_embeddings_t = torch.tensor(chunk_embeddings)
            similarities = util.cos_sim(emb_r, chunk_embeddings_t)[0]
            top3 = torch.topk(similarities, k=min(3, len(similarities)))
            similarity_chunks = top3.values.mean().item()

        ari = textstat.automated_readability_index(resposta_final)
        p, r, f1, em = token_metrics(resposta_final, ground_truth)

        contexto_scores = top_context or chunk_infos
        scores = [c["score"] for c in contexto_scores if c.get("score") is not None]
        avg_chunk_score = float(np.mean(scores)) if scores else 0.0

        h_flag, coverage, h_score = hallucination_flag(
            pergunta, resposta_final, top_context or chunk_infos,
            judge_fidelidade=judge_result.get("fidelidade"),
            judge_alucinacao=judge_result.get("alucinacao"),
            rerank_score=0.0,
        )

        confidence_score = compute_confidence_score(
            coverage=coverage,
            hallucination_score=h_score,
            judge_fidelidade=judge_result.get("fidelidade", 0),
            judge_relevancia=judge_result.get("relevancia", 0),
            avg_chunk_score=avg_chunk_score,
        )

        latencias["metricas_s"] = round(time.perf_counter() - t_met_ini, 4)
        latencias["total_s"] = round(
            latencias.get("vetorizacao_s", 0.0)
            + latencias.get("recuperacao_s", 0.0)
            + latencias.get("rerank_s", 0.0)
            + latencias.get("geracao_s", 0.0)
            + latencias["metricas_s"],
            4,
        )

        mlflow.log_metric("confidence_score", confidence_score)
        mlflow.log_metric("tempo_resposta", float(tempo))
        mlflow.log_metric("latencia_vetorizacao_s", float(latencias.get("vetorizacao_s", 0.0)))
        mlflow.log_metric("latencia_recuperacao_s", float(latencias.get("recuperacao_s", 0.0)))
        if "rerank_s" in latencias:
            mlflow.log_metric("latencia_rerank_s", float(latencias["rerank_s"]))
        mlflow.log_metric("latencia_geracao_s", float(latencias.get("geracao_s", 0.0)))
        if "ttft_s" in latencias:
            mlflow.log_metric("latencia_ttft_s", float(latencias["ttft_s"]))
        mlflow.log_metric("latencia_judge_s", float(latencias.get("judge_s", 0.0)))
        mlflow.log_metric("latencia_metricas_s", float(latencias["metricas_s"]))
        mlflow.log_metric("latencia_total_s", float(latencias["total_s"]))
        mlflow.log_metric("similarity_pergunta", float(similarity_pergunta))
        mlflow.log_metric("similarity_chunks", float(similarity_chunks))
        mlflow.log_metric("ari_grade", float(ari))
        mlflow.log_metric("precision", float(p))
        mlflow.log_metric("recall", float(r))
        mlflow.log_metric("f1", float(f1))
        mlflow.log_metric("exact_match", float(em))
        mlflow.log_metric("avg_chunk_score", avg_chunk_score)
        mlflow.log_metric("contextual_coverage", float(coverage))
        mlflow.log_metric("hallucination_score", float(h_score))
        mlflow.log_metric("hallucination_flag", int(h_flag))

        trace = {
            "pergunta_original": pergunta,
            "resposta": resposta_final,
            "chunks": chunk_infos,
            "context": context,
            "refs_principais": refs_principais,
            "contextual_coverage": coverage,
            "hallucination_score": h_score,
            "hallucination_flag": h_flag,
            "confidence_score": confidence_score,
            "judge": judge_result,
            "latencias": latencias,
        }
        mlflow.log_dict(trace, "rag_trace.json")

        eval_table = pd.DataFrame({
            "pergunta_original": [pergunta],
            "ground_truth": [ground_truth],
            "resposta": [resposta_final],
            "similarity_pergunta": [similarity_pergunta],
            "similarity_chunks": [similarity_chunks],
            "ari": [ari],
            "precision": [p],
            "recall": [r],
            "f1": [f1],
            "exact_match": [em],
            "contextual_coverage": [coverage],
            "hallucination_score": [h_score],
            "hallucination_flag": [h_flag],
            "confidence_score": [confidence_score],
            "judge_fidelidade": [judge_result.get("fidelidade", 0)],
            "judge_relevancia": [judge_result.get("relevancia", 0)],
            "judge_completude": [judge_result.get("completude", 0)],
            "judge_veredicto": [judge_result.get("veredicto", "ERRO")],
            "tempo": [tempo],
            "latencia_vetorizacao_s": [latencias.get("vetorizacao_s", 0.0)],
            "latencia_recuperacao_s": [latencias.get("recuperacao_s", 0.0)],
            "latencia_geracao_s": [latencias.get("geracao_s", 0.0)],
            "latencia_metricas_s": [latencias["metricas_s"]],
            "latencia_total_s": [latencias["total_s"]],
        })
        mlflow.log_table(eval_table, "eval/evaluation.json")
        mlflow.log_text(pergunta, "inputs/pergunta_original.txt")
        mlflow.log_text(resposta_final, "outputs/resposta.txt")

        ttft_txt = f" (TTFT={latencias['ttft_s']:.2f}s)" if "ttft_s" in latencias else ""
        rr_txt = f" | rerank={latencias['rerank_s']:.2f}s" if "rerank_s" in latencias else ""
        print("\n==============================")
        print("Pergunta:", pergunta)
        print("Hallucination Flag:", h_flag, "| Confidence:", confidence_score)
        print("Judge:", judge_result)
        print(
            f"Latências: vetorização={latencias.get('vetorizacao_s', 0.0):.2f}s"
            f" | recuperação={latencias.get('recuperacao_s', 0.0):.2f}s"
            f"{rr_txt}"
            f" | geração={latencias.get('geracao_s', 0.0):.2f}s{ttft_txt}"
            f" | métricas={latencias['metricas_s']:.2f}s (judge={latencias.get('judge_s', 0.0):.2f}s)"
            f" | total={latencias['total_s']:.2f}s"
        )
        print("==============================\n")

        return {
            "h_flag": h_flag,
            "refs_principais": refs_principais,
            "confidence_score": confidence_score,
            "latencias": latencias,
        }


_avaliacao_lock = threading.Lock()


def _avaliar_serializado(*args):
    with _avaliacao_lock:
        return _avaliar_e_logar_sync(*args)


MSG_SEM_CONTEXTO = (
    "Esta informação não consta na base de dados consultada. "
    "Para obtermos um resultado diferente, prefere tentar uma nova busca de outra maneira?"
)


async def perguntar_avaliador_stream(
    pergunta: str,
    ground_truth: str = "",
    profile: str = "visitante",
) -> AsyncGenerator[dict, None]:
    """
    Fluxo do Chat avaliador com streaming. A avaliação aguarda o mesmo texto
    que foi transmitido e os metadados só são emitidos quando ela termina.
    """
    start_time = time.perf_counter()
    latencias: dict = {}

    chunks, chunk_infos = await asyncio.to_thread(
        search_chunks, pergunta, RETRIEVAL_TOP_K, RETRIEVAL_PREFETCH_K, latencias
    )
    top_context = await asyncio.to_thread(_rerank_e_filtra_top_context, pergunta, chunk_infos, latencias)

    if not top_context:
        latencias["geracao_s"] = 0.0
        latencias["metricas_s"] = 0.0
        latencias["total_s"] = round(time.perf_counter() - start_time, 4)
        yield {"tipo": "token", "conteudo": MSG_SEM_CONTEXTO}
        yield {
            "tipo": "metadata",
            "referencias_principais": [],
            "hallucination_flag": 0,
            "latencias": latencias,
        }
        return

    context = _monta_context(top_context)
    prompt_final = build_prompt(profile).format(pergunta=pergunta, context=context)

    partes = []
    t_gen_ini = time.perf_counter()
    async for token in generate_stream(prompt_final):
        if "ttft_s" not in latencias:
            latencias["ttft_s"] = round(time.perf_counter() - t_gen_ini, 4)
        partes.append(token)
        yield {"tipo": "token", "conteudo": token}
    latencias["geracao_s"] = round(time.perf_counter() - t_gen_ini, 4)

    yield {"tipo": "status", "etapa": "avaliando"}

    resposta_final = normalize_markdown("".join(partes))
    tempo = time.perf_counter() - start_time

    resultado = await asyncio.to_thread(
        _avaliar_serializado,
        pergunta, resposta_final, chunk_infos, context, ground_truth, tempo, top_context, latencias,
    )

    yield {
        "tipo": "metadata",
        "referencias_principais": resultado["refs_principais"],
        "hallucination_flag": resultado["h_flag"],
        "confidence_score": resultado["confidence_score"],
        "latencias": resultado["latencias"],
    }


# ── FLUXO PRINCIPAL: STREAMING (uso no front) ────────────────────────────

async def perguntar_stream(
    pergunta: str,
    ground_truth: str = "",
    profile: str = "visitante",
    temperature: float = 0.1,
    historico: Optional[list[dict]] = None,
    conversa_id: Optional[str] = None,
) -> AsyncGenerator[dict, None]:
    """
    Fluxo do chat com streaming. Emite eventos:
      {"tipo": "token", "conteudo": ...}   — um por token gerado
      {"tipo": "metadata", ...}            — uma vez, ao final

    Busca, geração e avaliação rodam UMA única vez: os metadados
    (referências, chunks, hallucination_flag, latencias) vêm da mesma
    execução que produziu os tokens já entregues ao usuário.
    """
    start_time = time.perf_counter()
    latencias: dict = {}
    query_busca = _monta_query_com_historico(pergunta, historico)
    turnos_historico = len(historico) // 2 if historico else 0

    chunks, chunk_infos = await asyncio.to_thread(
        search_chunks, query_busca, RETRIEVAL_TOP_K, RETRIEVAL_PREFETCH_K, latencias
    )
    top_context = await asyncio.to_thread(_rerank_e_filtra_top_context, query_busca, chunk_infos, latencias)

    if not top_context:
        latencias["geracao_s"] = 0.0
        latencias["metricas_s"] = 0.0
        latencias["total_s"] = round(time.perf_counter() - start_time, 4)
        yield {"tipo": "token", "conteudo": MSG_SEM_CONTEXTO}
        yield {
            "tipo": "metadata",
            "referencias_principais": [],
            "chunks": chunk_infos,
            "hallucination_flag": 0,
            "latencias": latencias,
        }
        return

    context = _monta_context(top_context)
    prompt_final = build_prompt(profile, historico=historico).format(
        pergunta=pergunta,
        context=context,
    )

    resposta_parts = []
    t_gen_ini = time.perf_counter()
    async for token in generate_stream(prompt_final, temperature=temperature):
        if "ttft_s" not in latencias:
            latencias["ttft_s"] = round(time.perf_counter() - t_gen_ini, 4)
        resposta_parts.append(token)
        yield {"tipo": "token", "conteudo": token}
    latencias["geracao_s"] = round(time.perf_counter() - t_gen_ini, 4)

    resposta_final = normalize_markdown("".join(resposta_parts))
    tempo = time.perf_counter() - start_time

    # Avaliação numa thread para não travar o event loop. Os tokens já foram
    # todos enviados; aqui só falta o evento de metadata.
    try:
        resultado = await asyncio.to_thread(
            _avaliar_e_logar_sync,
            query_busca,
            resposta_final,
            chunk_infos,
            context,
            ground_truth,
            tempo,
            top_context,
            latencias,
            conversa_id,
            turnos_historico,
        )
    except Exception as e:
        print(f"[AVALIACAO STREAM] Erro: {e!r}")
        yield {
            "tipo": "metadata",
            "referencias_principais": [],
            "chunks": chunk_infos,
            "hallucination_flag": None,
            "latencias": latencias,
            "erro_metadata": str(e),
        }
        return

    yield {
        "tipo": "metadata",
        "referencias_principais": resultado["refs_principais"],
        "chunks": chunk_infos,
        "hallucination_flag": resultado["h_flag"],
        "confidence_score": resultado["confidence_score"],
        "latencias": resultado["latencias"],
    }


# ── FLUXO EM LOTE (sem streaming, usado para avaliação/testes) ──────────

def perguntar(
    pergunta,
    ground_truth="",
    profile="visitante",
    historico: Optional[list[dict]] = None,
    conversa_id: Optional[str] = None,
):
    """
    Versão síncrona e bloqueante: espera resposta + avaliação completas
    antes de retornar. Útil para `perguntar_lote` / rodadas de teste, onde
    não existe front esperando streaming.
    """
    start_time = time.perf_counter()
    latencias: dict = {}
    query_busca = _monta_query_com_historico(pergunta, historico)
    turnos_historico = len(historico) // 2 if historico else 0

    chunks, chunk_infos = search_chunks(
        query_busca, top_k=RETRIEVAL_TOP_K, prefetch_k=RETRIEVAL_PREFETCH_K, latencias=latencias
    )
    top_context = _rerank_e_filtra_top_context(query_busca, chunk_infos, latencias)

    if not top_context:
        return "Esta informação não consta na base de dados consultada. Para obtermos um resultado diferente, prefere tentar uma nova busca de outra maneira?", chunk_infos, [], 0

    context = _monta_context(top_context)
    prompt_final = build_prompt(profile, historico=historico).format(
        pergunta=pergunta,
        context=context,
    )

    t_gen_ini = time.perf_counter()
    resposta = gerar_resposta_sync(prompt_final)
    latencias["geracao_s"] = round(time.perf_counter() - t_gen_ini, 4)

    resposta_final = normalize_markdown(resposta)
    tempo = time.perf_counter() - start_time

    resultado = _avaliar_e_logar_sync(
        query_busca,
        resposta_final,
        chunk_infos,
        context,
        ground_truth,
        tempo,
        top_context,
        latencias,
        conversa_id,
        turnos_historico,
    )

    return resposta_final, chunk_infos, resultado["refs_principais"], resultado["h_flag"]


def parse_multilines(input_data):
    if isinstance(input_data, list):
        return input_data
    if isinstance(input_data, str):
        return [l.strip() for l in input_data.split("\n") if l.strip()]
    return []


def perguntar_lote(
    perguntas,
    ground_truths=None,
    profile="visitante",
):
    perguntas = parse_multilines(perguntas)
    ground_truths = parse_multilines(ground_truths) if ground_truths else []

    resultados = []
    for i, pergunta in enumerate(perguntas):
        gt = ground_truths[i] if i < len(ground_truths) else ""
        resposta, chunks, refs, h_flag = perguntar(
            pergunta,
            ground_truth=gt,
            profile=profile,
        )
        resultados.append({
            "pergunta": pergunta,
            "resposta": resposta,
            "ground_truth": gt,
            "referencias": refs,
            "hallucination_flag": h_flag,
        })
    return resultados


def executar(payload):
    if "perguntas" in payload:
        return perguntar_lote(
            payload.get("perguntas"),
            payload.get("ground_truths"),
            profile=payload.get("profile", "visitante"),
        )

    resposta, chunks, refs, h_flag = perguntar(
        payload.get("pergunta"),
        payload.get("ground_truth", ""),
        profile=payload.get("profile", "visitante"),
    )
    return {
        "pergunta": payload.get("pergunta"),
        "resposta": resposta,
        "ground_truth": payload.get("ground_truth", ""),
        "referencias": refs,
        "hallucination_flag": h_flag,
    }
