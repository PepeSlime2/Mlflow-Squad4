from __future__ import annotations

import io
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import mlflow
import pandas as pd
import requests
from cachetools import TTLCache
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from auth import get_optional_user
from database import AvaliacaoRun, Usuario, get_db

load_dotenv()

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLARTIFACTS_DIR = Path(os.getenv("MLARTIFACTS_DIR", "mlartifacts"))
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
GROQ_EVAL_MODEL = (os.getenv("GROQ_EVAL_MODEL") or "openai/gpt-oss-120b").strip()

PONTUACAO_POR_STATUS: dict[str, int] = {
    "correta": 10,
    "interpretacao_diferente": 7,
    "incompleta": 5,
    "errada": 3,
    "sem_contexto": 3,
}
PONTOS_MAX_POR_ITEM = 10

StatusAvaliacao = Literal[
    "correta",
    "interpretacao_diferente",
    "incompleta",
    "errada",
    "sem_contexto",
]

# Cache leve em memória para evitar reler arquivos de artifact a cada refresh
_artifact_cache: TTLCache = TTLCache(maxsize=2000, ttl=300)

router = APIRouter(prefix="/mlflow", tags=["mlflow"])


# ── SCHEMAS ──────────────────────────────────────────────────────────────

class AvaliacaoRunRequest(BaseModel):
    experiment_id: str
    experiment_name: str = ""
    modelo: str = "desconhecido"
    status: StatusAvaliacao
    observacao: Optional[str] = Field(default=None, max_length=1000)


class AvaliacaoLoteItem(BaseModel):
    run_id: str
    experiment_id: str
    experiment_name: str = ""
    modelo: str = "desconhecido"
    status: StatusAvaliacao
    observacao: Optional[str] = Field(default=None, max_length=1000)


class AvaliacaoLoteRequest(BaseModel):
    avaliacoes: list[AvaliacaoLoteItem] = Field(..., min_length=1)


class AvaliarAutoRequest(BaseModel):
    sobrescrever: bool = False
    run_ids: Optional[list[str]] = None


# ── AVALIADOR AUTOMÁTICO (GROQ — GPT-OSS-120B) ───────────────────────────

GROQ_EVAL_SYSTEM_PROMPT = """Você é um avaliador técnico rigoroso e justo de respostas de um assistente de agronomia (Agente SB100).
Classifique a RESPOSTA GERADA comparando-a com a PERGUNTA, o GABARITO ESPERADO, o CONTEXTO RECUPERADO e as MÉTRICAS DA RUN no MLflow, usando EXATAMENTE uma das cinco categorias:

- "correta" (10 pontos): responde corretamente à pergunta e é semanticamente equivalente ao gabarito. ACEITE unidades equivalentes (ex.: "mg/dm³" vs "mg dm-3", "kg/ha" vs "kg ha-1", "2" vs "dois") e explicações adicionais apoiadas no contexto, desde que os valores/conceitos essenciais coincidam com o gabarito.
- "interpretacao_diferente" (7 pontos): chega a uma conclusão correta por interpretação ou raciocínio diferente, usando uma forma de redação ou abordagem diferente do gabarito, sem contradizer informações, unidades ou conceitos essenciais.
- "incompleta" (5 pontos): responde corretamente parte da pergunta, mas omite informações importantes ou deixa algum elemento pedido pelo gabarito incompleto.
- "errada" (3 pontos): afirma informação incorreta, contradiz o gabarito, inverte conceitos ou inventa/troca valores ou doses (alucinação).
- "sem_contexto" (3 pontos): o modelo afirma que a informação não consta na base consultada ou não encontrou contexto suficiente para responder, sem inventar dados.

Use as MÉTRICAS DA RUN (como judge_fidelidade, judge_relevancia, judge_completude, contextual_coverage, hallucination_flag, f1 e similarity_chunks) e o CONTEXTO RECUPERADO como apoio para verificar fidelidade ao documento e evitar penalizar respostas corretas apenas por diferença de redação.

Responda APENAS com um JSON válido no formato:
{
  "status": "correta" | "interpretacao_diferente" | "incompleta" | "errada" | "sem_contexto",
  "observacao": "<justificativa objetiva em português em 1 ou 2 frases curtas>"
}"""

_PADROES_SEM_CONTEXTO = (
    "esta informação não consta na base de dados consultada",
    "esta informacao nao consta na base de dados consultada",
    "não consta na base de dados consultada",
    "nao consta na base de dados consultada",
)


def _eh_resposta_sem_contexto(resposta: Optional[str]) -> bool:
    if not resposta:
        return False
    norm = " ".join(resposta.strip().lower().split())
    return any(p in norm for p in _PADROES_SEM_CONTEXTO) and len(norm) <= 280


def _formatar_metricas_para_avaliador(metrics: Optional[dict]) -> str:
    if not metrics:
        return "(sem métricas registradas)"
    chaves_relevantes = [
        "judge_fidelidade",
        "judge_relevancia",
        "judge_completude",
        "judge_alucinacao",
        "hallucination_flag",
        "hallucination_score",
        "contextual_coverage",
        "confidence_score",
        "similarity_pergunta",
        "similarity_chunks",
        "precision",
        "recall",
        "f1",
    ]
    linhas = []
    for k in chaves_relevantes:
        if k in metrics and metrics[k] is not None:
            try:
                linhas.append(f"- {k}: {float(metrics[k]):.4f}")
            except (TypeError, ValueError):
                linhas.append(f"- {k}: {metrics[k]}")
    return "\n".join(linhas) if linhas else "(sem métricas relevantes)"


def _parse_duracao_segundos(valor: Optional[str]) -> float:
    """Converte headers da Groq como '2.332s', '1m5.2s' ou '500ms' em segundos."""
    if not valor:
        return 0.0
    s = valor.strip().lower()
    if s.endswith("ms"):
        try:
            return float(s[:-2]) / 1000.0
        except ValueError:
            return 0.0
    total = 0.0
    for qtd, unidade in re.findall(r"(\d+(?:\.\d+)?)(h|m|s)", s):
        v = float(qtd)
        if unidade == "h":
            total += v * 3600.0
        elif unidade == "m":
            total += v * 60.0
        else:
            total += v
    if total == 0.0:
        try:
            return float(s)
        except ValueError:
            return 0.0
    return total


def _avaliar_com_groq(
    pergunta: str,
    resposta: str,
    ground_truth: Optional[str] = None,
    metrics: Optional[dict] = None,
    contexto: Optional[str] = None,
    max_tentativas: int = 6,
) -> tuple[StatusAvaliacao, str]:
    if _eh_resposta_sem_contexto(resposta):
        return (
            "sem_contexto",
            "O modelo informou que a informação não consta na base de dados consultada (sem contexto suficiente).",
        )

    api_key = (os.getenv("GROQ_API_KEY") or GROQ_API_KEY).strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY não configurada no .env do servidor.",
        )

    gt_texto = ground_truth.strip() if ground_truth and ground_truth.strip() else "(não informado)"
    resp_texto = (resposta or "(vazia)").strip()
    if len(resp_texto) > 2500:
        resp_texto = resp_texto[:2500] + "\n...[resposta truncada]"
    ctx_texto = (contexto or "").strip()
    if len(ctx_texto) > 1200:
        ctx_texto = ctx_texto[:1200] + "\n...[contexto truncado]"
    metricas_texto = _formatar_metricas_para_avaliador(metrics)

    user_content = (
        f"PERGUNTA:\n{pergunta}\n\n"
        f"GABARITO ESPERADO:\n{gt_texto}\n\n"
        f"RESPOSTA GERADA PELO MODELO:\n{resp_texto}\n\n"
        f"MÉTRICAS DA RUN NO MLFLOW:\n{metricas_texto}\n\n"
        f"CONTEXTO RECUPERADO DA BASE:\n{ctx_texto or '(não disponível)'}"
    )

    payload = {
        "model": GROQ_EVAL_MODEL,
        "temperature": 0.0,
        "reasoning_effort": "low",
        "max_completion_tokens": 300,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": GROQ_EVAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err = None
    for tentativa in range(max_tentativas):
        try:
            r = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=60)
            if r.status_code == 429:
                wait_retry = _parse_duracao_segundos(r.headers.get("Retry-After"))
                wait_reset = _parse_duracao_segundos(r.headers.get("x-ratelimit-reset-tokens"))
                wait = max(wait_retry, wait_reset, 3.0 * (tentativa + 1)) + 0.5
                wait = min(wait, 35.0)
                print(f"[GROQ 429] Limite TPM atingido (tentativa {tentativa + 1}/{max_tentativas}); aguardando {wait:.1f}s...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            data_resp = r.json()
            raw = data_resp["choices"][0]["message"]["content"]
            parsed = json.loads(raw)
            st = str(parsed.get("status", "")).strip().lower()
            if st not in PONTUACAO_POR_STATUS:
                raise ValueError(f"Status inválido retornado pelo avaliador: {st!r}")
            obs = str(parsed.get("observacao", "")).strip()[:1000]

            # Pausa preventiva se o saldo de tokens/minuto estiver baixo
            rem_tokens_raw = r.headers.get("x-ratelimit-remaining-tokens")
            if rem_tokens_raw is not None:
                try:
                    if int(rem_tokens_raw) < 1800:
                        espera = min(
                            max(_parse_duracao_segundos(r.headers.get("x-ratelimit-reset-tokens")), 2.0) + 0.5,
                            20.0,
                        )
                        print(f"[GROQ TPM] Restam {rem_tokens_raw} tokens/min; pausa preventiva de {espera:.1f}s...")
                        time.sleep(espera)
                except ValueError:
                    pass

            return st, obs  # type: ignore[return-value]
        except Exception as e:
            last_err = e
            if tentativa + 1 < max_tentativas:
                time.sleep(2.0 * (tentativa + 1))

    raise RuntimeError(f"Falha ao avaliar via Groq ({GROQ_EVAL_MODEL}): {last_err}")


# ── HELPERS ──────────────────────────────────────────────────────────────

def _mlflow_client() -> MlflowClient:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)


def _ms_para_iso(ts_ms: Optional[int]) -> Optional[str]:
    if not ts_ms:
        return None
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat()


def _nome_arquivo_seguro(nome: str) -> str:
    limpo = re.sub(r"[^\w\-.]+", "_", nome.strip())
    return limpo.strip("_") or "experimento"


def _ler_artifact_texto(experiment_id: str, run_id: str, rel_path: str) -> Optional[str]:
    cache_key = (run_id, rel_path)
    if cache_key in _artifact_cache:
        return _artifact_cache[cache_key]

    texto: Optional[str] = None
    # 1. Leitura local direta (muito mais rápida quando mlartifacts está na mesma máquina)
    local_file = MLARTIFACTS_DIR / str(experiment_id) / run_id / "artifacts" / rel_path
    if local_file.is_file():
        try:
            texto = local_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            texto = None

    # 2. Fallback via HTTP do servidor MLflow
    if texto is None:
        try:
            r = requests.get(
                f"{MLFLOW_TRACKING_URI.rstrip('/')}/get-artifact",
                params={"run_id": run_id, "path": rel_path},
                timeout=3,
            )
            if r.status_code == 200:
                texto = r.text
        except requests.RequestException:
            texto = None

    _artifact_cache[cache_key] = texto
    return texto


def _extrair_resposta_e_gt(experiment_id: str, run_id: str) -> tuple[Optional[str], Optional[str]]:
    resposta = _ler_artifact_texto(experiment_id, run_id, "outputs/resposta.txt")
    ground_truth: Optional[str] = None

    eval_raw = _ler_artifact_texto(experiment_id, run_id, "eval/evaluation.json")
    if eval_raw:
        try:
            parsed = json.loads(eval_raw)
            cols = parsed.get("columns") or []
            data = parsed.get("data") or []
            if cols and data and isinstance(data[0], list):
                row = dict(zip(cols, data[0]))
                if row.get("ground_truth"):
                    ground_truth = str(row["ground_truth"])
                if not resposta and row.get("resposta"):
                    resposta = str(row["resposta"])
        except (ValueError, KeyError, TypeError):
            pass

    return resposta, ground_truth


def _extrair_contexto_trace(experiment_id: str, run_id: str) -> Optional[str]:
    trace_raw = _ler_artifact_texto(experiment_id, run_id, "rag_trace.json")
    if not trace_raw:
        return None
    try:
        parsed = json.loads(trace_raw)
        ctx = parsed.get("context")
        if ctx:
            return str(ctx)
    except (ValueError, TypeError):
        pass
    return None


def _calcular_resumo_avaliacoes(
    avaliacoes: list[AvaliacaoRun],
    total_runs: Optional[int] = None,
) -> dict:
    erradas = sum(1 for a in avaliacoes if a.status == "errada")
    sem_contexto = sum(1 for a in avaliacoes if a.status == "sem_contexto")
    incompletas = sum(1 for a in avaliacoes if a.status == "incompleta")
    interpretacoes_diferentes = sum(1 for a in avaliacoes if a.status == "interpretacao_diferente")
    corretas = sum(1 for a in avaliacoes if a.status == "correta")
    avaliadas = len(avaliacoes)
    pontos_atingidos = sum(int(a.pontos) for a in avaliacoes)
    base_runs = total_runs if total_runs is not None else avaliadas
    pontos_possiveis_avaliadas = avaliadas * PONTOS_MAX_POR_ITEM
    pontos_possiveis_total = base_runs * PONTOS_MAX_POR_ITEM
    porcentagem = (
        round((pontos_atingidos / pontos_possiveis_avaliadas) * 100.0, 2)
        if pontos_possiveis_avaliadas > 0
        else 0.0
    )
    porcentagem_sobre_total = (
        round((pontos_atingidos / pontos_possiveis_total) * 100.0, 2)
        if pontos_possiveis_total > 0
        else 0.0
    )
    return {
        "total_runs": base_runs,
        "avaliadas": avaliadas,
        "erradas": erradas,
        "sem_contexto": sem_contexto,
        "incompletas": incompletas,
        "interpretacoes_diferentes": interpretacoes_diferentes,
        "corretas": corretas,
        "pontos_atingidos": pontos_atingidos,
        "pontos_possiveis": pontos_possiveis_avaliadas,
        "pontos_possiveis_total": pontos_possiveis_total,
        "porcentagem": porcentagem,
        "porcentagem_sobre_total": porcentagem_sobre_total,
    }


def _serializar_avaliacao(a: Optional[AvaliacaoRun]) -> Optional[dict]:
    if a is None:
        return None
    return {
        "run_id": a.run_id,
        "experiment_id": a.experiment_id,
        "experiment_name": a.experiment_name,
        "modelo": a.modelo,
        "status": a.status,
        "pontos": a.pontos,
        "observacao": a.observacao,
        "avaliado_por": a.avaliado_por,
        "atualizado_em": a.atualizado_em.isoformat() if isinstance(a.atualizado_em, datetime) else a.atualizado_em,
    }


# ── ROTAS ────────────────────────────────────────────────────────────────

@router.get("/experimentos")
def listar_experimentos(db: Session = Depends(get_db)):
    """Lista experimentos ativos do MLflow já enriquecidos com o resumo de avaliações humanas."""
    try:
        client = _mlflow_client()
        exps = client.search_experiments()
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Não foi possível conectar ao MLflow em {MLFLOW_TRACKING_URI}: {e}",
        ) from e

    # Uma única consulta no PostgreSQL para todas as avaliações
    todas_avals = db.query(AvaliacaoRun).all()
    avals_por_exp: dict[str, list[AvaliacaoRun]] = {}
    for a in todas_avals:
        avals_por_exp.setdefault(a.experiment_id, []).append(a)

    # Ordena do mais recente para o mais antigo
    exps_ordenados = sorted(
        exps,
        key=lambda e: (e.last_update_time or e.creation_time or 0),
        reverse=True,
    )

    itens = []
    for e in exps_ordenados:
        avals = avals_por_exp.get(e.experiment_id, [])
        modelos = sorted({a.modelo for a in avals if a.modelo})
        resumo = _calcular_resumo_avaliacoes(avals)
        itens.append({
            "experiment_id": e.experiment_id,
            "name": e.name,
            "lifecycle_stage": e.lifecycle_stage,
            "criado_em": _ms_para_iso(e.creation_time),
            "atualizado_em": _ms_para_iso(e.last_update_time),
            "modelos_avaliados": modelos,
            "resumo_avaliacao": resumo,
        })

    return {
        "escala": PONTUACAO_POR_STATUS,
        "pontos_max_por_item": PONTOS_MAX_POR_ITEM,
        "experimentos": itens,
    }


@router.get("/experimentos/{experiment_id}/runs")
def listar_runs_experimento(
    experiment_id: str,
    incluir_respostas: bool = Query(default=True),
    db: Session = Depends(get_db),
):
    """Lista todas as runs de um experimento com pergunta, resposta, ground_truth, métricas e avaliação humana."""
    try:
        client = _mlflow_client()
        exp = client.get_experiment(experiment_id)
        runs = client.search_runs(
            experiment_ids=[experiment_id],
            order_by=["attributes.start_time ASC"],
            max_results=5000,
        )
    except Exception as e:
        raise HTTPException(
            status_code=404,
            detail=f"Experimento '{experiment_id}' não encontrado no MLflow: {e}",
        ) from e

    avals_db = (
        db.query(AvaliacaoRun)
        .filter(AvaliacaoRun.experiment_id == experiment_id)
        .all()
    )
    avals_por_run = {a.run_id: a for a in avals_db}

    modelos_encontrados: set[str] = set()
    runs_out = []
    for idx, r in enumerate(runs, start=1):
        params = dict(r.data.params or {})
        metrics = dict(r.data.metrics or {})
        modelo = params.get("model") or params.get("model_name") or "desconhecido"
        modelos_encontrados.add(modelo)

        resposta = None
        ground_truth = None
        if incluir_respostas:
            resposta, ground_truth = _extrair_resposta_e_gt(experiment_id, r.info.run_id)

        aval = avals_por_run.get(r.info.run_id)
        runs_out.append({
            "ordem": idx,
            "run_id": r.info.run_id,
            "run_name": r.info.run_name,
            "status_mlflow": r.info.status,
            "inicio": _ms_para_iso(r.info.start_time),
            "modelo": modelo,
            "pergunta": params.get("pergunta", ""),
            "resposta": resposta,
            "ground_truth": ground_truth,
            "params": params,
            "metrics": metrics,
            "avaliacao": _serializar_avaliacao(aval),
        })

    resumo = _calcular_resumo_avaliacoes(avals_db, total_runs=len(runs_out))
    return {
        "experiment_id": exp.experiment_id,
        "experiment_name": exp.name,
        "modelos": sorted(modelos_encontrados),
        "escala": PONTUACAO_POR_STATUS,
        "resumo": resumo,
        "runs": runs_out,
    }


@router.get("/experimentos/{experiment_id}/export.csv")
def exportar_experimento_csv(
    experiment_id: str,
    db: Session = Depends(get_db),
):
    """
    Exporta todas as runs do experimento em CSV (mesmo formato do runsCSV.py,
    utf-8-sig), acrescido das colunas de avaliação humana quando existirem.
    """
    try:
        client = _mlflow_client()
        exp = client.get_experiment(experiment_id)
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        df = mlflow.search_runs(
            experiment_ids=[experiment_id],
            output_format="pandas",
        )
    except Exception as e:
        raise HTTPException(
            status_code=404,
            detail=f"Não foi possível exportar o experimento '{experiment_id}': {e}",
        ) from e

    if df is None or df.empty:
        df = pd.DataFrame()
    else:
        avals_db = (
            db.query(AvaliacaoRun)
            .filter(AvaliacaoRun.experiment_id == experiment_id)
            .all()
        )
        avals_map = {a.run_id: a for a in avals_db}
        df["avaliacao_status"] = df["run_id"].map(
            lambda rid: avals_map[rid].status if rid in avals_map else ""
        )
        df["avaliacao_pontos"] = df["run_id"].map(
            lambda rid: avals_map[rid].pontos if rid in avals_map else ""
        )
        df["avaliacao_observacao"] = df["run_id"].map(
            lambda rid: (avals_map[rid].observacao or "") if rid in avals_map else ""
        )

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    csv_bytes = buf.getvalue().encode("utf-8-sig")
    filename = f"Metricas_{_nome_arquivo_seguro(exp.name)}.csv"

    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


@router.put("/runs/{run_id}/avaliacao")
def salvar_avaliacao_run(
    run_id: str,
    data: AvaliacaoRunRequest,
    usuario: Optional[Usuario] = Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    """Salva ou atualiza a avaliação humana conforme a escala de 3, 5, 7 ou 10 pontos."""
    pontos = PONTUACAO_POR_STATUS[data.status]
    avaliador = usuario.email if usuario else None

    existente = db.query(AvaliacaoRun).filter(AvaliacaoRun.run_id == run_id).first()
    if existente is None:
        existente = AvaliacaoRun(
            experiment_id=data.experiment_id,
            experiment_name=data.experiment_name,
            run_id=run_id,
            modelo=(data.modelo or "desconhecido").strip(),
            status=data.status,
            pontos=pontos,
            observacao=(data.observacao or "").strip() or None,
            avaliado_por=avaliador,
        )
        db.add(existente)
    else:
        existente.experiment_id = data.experiment_id
        if data.experiment_name:
            existente.experiment_name = data.experiment_name
        if data.modelo:
            existente.modelo = data.modelo.strip()
        existente.status = data.status
        existente.pontos = pontos
        existente.observacao = (data.observacao or "").strip() or None
        if avaliador:
            existente.avaliado_por = avaliador
        existente.atualizado_em = datetime.now(timezone.utc)

    db.commit()
    db.refresh(existente)

    avals_exp = (
        db.query(AvaliacaoRun)
        .filter(AvaliacaoRun.experiment_id == data.experiment_id)
        .all()
    )
    return {
        "avaliacao": _serializar_avaliacao(existente),
        "resumo_experimento": _calcular_resumo_avaliacoes(avals_exp),
    }


@router.post("/avaliacoes/lote")
def salvar_avaliacoes_lote(
    data: AvaliacaoLoteRequest,
    usuario: Optional[Usuario] = Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    """Salva ou atualiza várias avaliações de runs em uma única transação."""
    avaliador = usuario.email if usuario else None
    run_ids = [item.run_id for item in data.avaliacoes]
    existentes = {
        a.run_id: a
        for a in db.query(AvaliacaoRun).filter(AvaliacaoRun.run_id.in_(run_ids)).all()
    }

    for item in data.avaliacoes:
        pontos = PONTUACAO_POR_STATUS[item.status]
        reg = existentes.get(item.run_id)
        if reg is None:
            reg = AvaliacaoRun(
                experiment_id=item.experiment_id,
                experiment_name=item.experiment_name,
                run_id=item.run_id,
                modelo=(item.modelo or "desconhecido").strip(),
                status=item.status,
                pontos=pontos,
                observacao=(item.observacao or "").strip() or None,
                avaliado_por=avaliador,
            )
            db.add(reg)
            existentes[item.run_id] = reg
        else:
            reg.experiment_id = item.experiment_id
            if item.experiment_name:
                reg.experiment_name = item.experiment_name
            if item.modelo:
                reg.modelo = item.modelo.strip()
            reg.status = item.status
            reg.pontos = pontos
            reg.observacao = (item.observacao or "").strip() or None
            if avaliador:
                reg.avaliado_por = avaliador
            reg.atualizado_em = datetime.now(timezone.utc)

    db.commit()
    return {"salvas": len(data.avaliacoes)}


@router.post("/experimentos/{experiment_id}/avaliar-auto")
def avaliar_experimento_auto(
    experiment_id: str,
    data: AvaliarAutoRequest = AvaliarAutoRequest(),
    db: Session = Depends(get_db),
):
    """
    Avalia automaticamente as runs de um experimento usando o GPT-OSS-120B (Groq),
    classificando cada resposta como errada (0), incompleta (1) ou correta (3) e
    persistindo no PostgreSQL.
    """
    try:
        client = _mlflow_client()
        exp = client.get_experiment(experiment_id)
        runs = client.search_runs(
            experiment_ids=[experiment_id],
            order_by=["attributes.start_time ASC"],
            max_results=5000,
        )
    except Exception as e:
        raise HTTPException(
            status_code=404,
            detail=f"Experimento '{experiment_id}' não encontrado no MLflow: {e}",
        ) from e

    filtro_ids = set(data.run_ids) if data.run_ids else None
    existentes = {
        a.run_id: a
        for a in db.query(AvaliacaoRun)
        .filter(AvaliacaoRun.experiment_id == experiment_id)
        .all()
    }

    avaliadas_agora = 0
    puladas = 0
    erros: list[dict] = []
    avaliador_tag = f"groq:{GROQ_EVAL_MODEL}"

    for r in runs:
        rid = r.info.run_id
        if filtro_ids is not None and rid not in filtro_ids:
            continue
        if rid in existentes and not data.sobrescrever:
            puladas += 1
            continue

        params = dict(r.data.params or {})
        metrics = dict(r.data.metrics or {})
        pergunta = params.get("pergunta", "")
        modelo = params.get("model") or params.get("model_name") or "desconhecido"
        resposta, ground_truth = _extrair_resposta_e_gt(experiment_id, rid)
        contexto_trace = _extrair_contexto_trace(experiment_id, rid)

        if not pergunta and not resposta:
            puladas += 1
            continue

        try:
            st, obs = _avaliar_com_groq(
                pergunta,
                resposta or "",
                ground_truth,
                metrics=metrics,
                contexto=contexto_trace,
            )
            pontos = PONTUACAO_POR_STATUS[st]
            reg = existentes.get(rid)
            if reg is None:
                reg = AvaliacaoRun(
                    experiment_id=experiment_id,
                    experiment_name=exp.name,
                    run_id=rid,
                    modelo=modelo,
                    status=st,
                    pontos=pontos,
                    observacao=obs or None,
                    avaliado_por=avaliador_tag,
                )
                db.add(reg)
                existentes[rid] = reg
            else:
                reg.experiment_name = exp.name
                reg.modelo = modelo
                reg.status = st
                reg.pontos = pontos
                reg.observacao = obs or None
                reg.avaliado_por = avaliador_tag
                reg.atualizado_em = datetime.now(timezone.utc)
            db.commit()
            avaliadas_agora += 1
        except Exception as e:
            db.rollback()
            erros.append({"run_id": rid, "erro": str(e)})

    avals_exp = (
        db.query(AvaliacaoRun)
        .filter(AvaliacaoRun.experiment_id == experiment_id)
        .all()
    )
    return {
        "experiment_id": exp.experiment_id,
        "experiment_name": exp.name,
        "modelo_avaliador": GROQ_EVAL_MODEL,
        "avaliadas_agora": avaliadas_agora,
        "puladas": puladas,
        "erros": erros,
        "resumo_experimento": _calcular_resumo_avaliacoes(avals_exp, total_runs=len(runs)),
    }


@router.delete("/runs/{run_id}/avaliacao", status_code=status.HTTP_204_NO_CONTENT)
def remover_avaliacao_run(run_id: str, db: Session = Depends(get_db)):
    existente = db.query(AvaliacaoRun).filter(AvaliacaoRun.run_id == run_id).first()
    if existente is None:
        raise HTTPException(status_code=404, detail="Avaliação não encontrada.")
    db.delete(existente)
    db.commit()
    return None


@router.get("/comparativo")
def comparativo_pontuacao(
    agrupar_por: Literal["experimento", "modelo"] = Query(default="experimento"),
    experiment_ids: Optional[str] = Query(
        default=None,
        description="IDs separados por vírgula para filtrar/ordenar os experimentos comparados.",
    ),
    baseline_id: Optional[str] = Query(
        default=None,
        description="ID do item (experiment_id ou nome do modelo) usado como baseline no resumo.",
    ),
    db: Session = Depends(get_db),
):
    """
    Retorna a pontuação consolidada (errada=3, sem_contexto=3, incompleta=5,
    interpretacao_diferente=7, correta=10) pronta
    para o gráfico de barras comparativo:
      - por experimento (ex.: Baseline vs SB100+Tabelas vs OVL10+Tabelas)
      - ou agrupado por modelo (ex.: llama3.1:8b vs qwen3:8b vs ministral-3:8b)
    Inclui maior_pontuacao, ganho_sobre_baseline e pontos_percentuais.
    """
    query = db.query(AvaliacaoRun)
    ordem_exps: list[str] = []
    if experiment_ids:
        ordem_exps = [eid.strip() for eid in experiment_ids.split(",") if eid.strip()]
        if ordem_exps:
            query = query.filter(AvaliacaoRun.experiment_id.in_(ordem_exps))

    avaliacoes = query.all()

    grupos: dict[str, list[AvaliacaoRun]] = {}
    labels: dict[str, str] = {}
    for a in avaliacoes:
        if agrupar_por == "modelo":
            chave = a.modelo or "desconhecido"
            labels[chave] = chave
        else:
            chave = a.experiment_id
            labels[chave] = a.experiment_name or a.experiment_id
        grupos.setdefault(chave, []).append(a)

    # Ordenação: respeita a ordem enviada em experiment_ids, ou ordena por porcentagem crescente/decrescente
    if agrupar_por == "experimento" and ordem_exps:
        chaves_ordenadas = [eid for eid in ordem_exps if eid in grupos]
    else:
        chaves_ordenadas = sorted(grupos.keys())

    itens = []
    for chave in chaves_ordenadas:
        avals = grupos[chave]
        resumo = _calcular_resumo_avaliacoes(avals)
        modelos_grupo = sorted({a.modelo for a in avals if a.modelo})
        exps_grupo = sorted({a.experiment_name or a.experiment_id for a in avals})
        itens.append({
            "id": chave,
            "label": labels[chave],
            "modelos": modelos_grupo,
            "experimentos": exps_grupo,
            **resumo,
        })

    if not (agrupar_por == "experimento" and ordem_exps):
        itens.sort(key=lambda x: x["porcentagem"])

    resumo_global = {
        "maior_pontuacao": 0,
        "maior_porcentagem": 0.0,
        "melhor_item": None,
        "baseline_item": None,
        "ganho_sobre_baseline": 0,
        "pontos_percentuais": 0.0,
    }
    if itens:
        melhor = max(itens, key=lambda x: (x["pontos_atingidos"], x["porcentagem"]))
        baseline = next((i for i in itens if i["id"] == baseline_id), itens[0])
        resumo_global = {
            "maior_pontuacao": melhor["pontos_atingidos"],
            "maior_porcentagem": melhor["porcentagem"],
            "melhor_item": melhor["label"],
            "baseline_item": baseline["label"],
            "ganho_sobre_baseline": melhor["pontos_atingidos"] - baseline["pontos_atingidos"],
            "pontos_percentuais": round(melhor["porcentagem"] - baseline["porcentagem"], 2),
        }

    return {
        "agrupar_por": agrupar_por,
        "escala": PONTUACAO_POR_STATUS,
        "pontos_max_por_item": PONTOS_MAX_POR_ITEM,
        "itens": itens,
        "resumo": resumo_global,
    }
