import asyncio
import json
from datetime import datetime
from typing import Any, List, Literal, Optional, Union

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc
from sqlalchemy.orm import Session

from auth import get_current_user, get_optional_user, router as auth_router
from database import Conversa, Mensagem, Usuario, db_backend, db_ok, get_db, init_db
from faq.api import router as faq_router
from faq.retencao import criar_ciclo_de_vida as criar_ciclo_de_vida_faq
from memory_store import memory_store
from recadastramento.api import router as recadastramento_router
from mlflow_router import router as mlflow_router
from rag_core import (
    normalize_markdown,
    perguntar,
    perguntar_avaliador_stream,
    perguntar_lote,
    perguntar_stream,
)


Profile = Literal[
    "produtor_rural",
    "cooperativa",
    "empresa",
    "pesquisador_universitario",
    "tecnico",
    "instituicao_publica",
    "visitante",
]

RESPONSE_MODE_TEMPERATURES = {
    "deterministic": 0.1,
    "moderate": 0.5,
    "creative": 0.9,
}


app = FastAPI(
    title="SB100 RAG API",
    version="1.1",
    description="API do Agente SB100 com RAG + MLflow + Auth + Memória (Redis/SQLite WAL)",
    # Heartbeat e expurgo do monitoramento do FAQ (E07.027, FAQ_MONITORAMENTO.md).
    lifespan=criar_ciclo_de_vida_faq(),
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()  # inclui as tabelas de recadastramento e do FAQ (importadas acima)
app.include_router(auth_router)
app.include_router(recadastramento_router)
app.include_router(faq_router)
app.include_router(mlflow_router)


# ============================================================
# SCHEMAS
# ============================================================

class PerguntaRequest(BaseModel):
    pergunta: Optional[str] = None
    perguntas: Optional[Union[str, List[str]]] = None
    ground_truths: Optional[Union[str, List[str]]] = None
    profile: Profile = "visitante"
    conversa_id: Optional[str] = None


class AvaliadorStreamRequest(BaseModel):
    pergunta: str
    ground_truth: str = ""
    profile: Profile = "visitante"


class PerguntaStreamRequest(PerguntaRequest):
    response_mode: Optional[Any] = None


class CriarConversaRequest(BaseModel):
    titulo: Optional[str] = Field(default=None, max_length=200)
    profile: Profile = "visitante"


class RenomearConversaRequest(BaseModel):
    titulo: str = Field(..., min_length=1, max_length=200)


# ============================================================
# HELPERS DE CONVERSA
# ============================================================

def _gerar_titulo(pergunta: str, limite: int = 60) -> str:
    limpa = " ".join(pergunta.strip().split())
    if len(limpa) <= limite:
        return limpa or "Nova conversa"
    return limpa[: limite - 1].rstrip() + "…"


def _serializar_conversa(c: Conversa) -> dict:
    return {
        "id": c.id,
        "titulo": c.titulo,
        "profile": c.profile,
        "criada_em": c.criada_em.isoformat() if isinstance(c.criada_em, datetime) else c.criada_em,
        "atualizada_em": c.atualizada_em.isoformat() if isinstance(c.atualizada_em, datetime) else c.atualizada_em,
    }


def _serializar_mensagem(m: Mensagem) -> dict:
    return {
        "id": m.id,
        "role": m.role,
        "content": m.content,
        "referencias": json.loads(m.referencias_json) if m.referencias_json else None,
        "confidence_score": m.confidence_score,
        "hallucination_flag": m.hallucination_flag,
        "latencias": json.loads(m.latencias_json) if m.latencias_json else None,
        "criada_em": m.criada_em.isoformat() if isinstance(m.criada_em, datetime) else m.criada_em,
    }


def _obter_conversa_do_usuario(db: Session, conversa_id: str, usuario: Usuario) -> Conversa:
    conversa = (
        db.query(Conversa)
        .filter(Conversa.id == conversa_id, Conversa.usuario_id == usuario.id)
        .first()
    )
    if conversa is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversa não encontrada.",
        )
    return conversa


def _resolver_conversa_e_janela(
    usuario: Optional[Usuario],
    conversa_id: Optional[str],
    pergunta: str,
    profile: str,
    db: Session,
) -> tuple[Optional[str], list[dict]]:
    """
    Modo híbrido:
      - Sem usuário autenticado e sem conversa_id -> modo anônimo (sem histórico).
      - Sem usuário autenticado mas enviando conversa_id -> 401.
      - Com usuário autenticado -> usa conversa existente (validando dono) ou cria
        nova conversa automaticamente, retornando (conversa_id, janela_de_mensagens).
    """
    if usuario is None:
        if conversa_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Faça login para continuar uma conversa salva.",
            )
        return None, []

    if conversa_id:
        conversa = _obter_conversa_do_usuario(db, conversa_id, usuario)
        janela = memory_store.get_window(conversa.id)
        if not janela and conversa.titulo == "Nova conversa":
            conversa.titulo = _gerar_titulo(pergunta)
            db.commit()
        return conversa.id, janela

    nova = Conversa(
        usuario_id=usuario.id,
        titulo=_gerar_titulo(pergunta),
        profile=profile,
    )
    db.add(nova)
    db.commit()
    db.refresh(nova)
    return nova.id, []


# ============================================================
# CONVERSAS — BARRA LATERAL E HISTÓRICO (estilo ChatGPT/Claude)
# ============================================================

@app.post("/conversas", status_code=status.HTTP_201_CREATED)
def criar_conversa(
    data: CriarConversaRequest,
    usuario: Usuario = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    titulo = (data.titulo or "").strip() or "Nova conversa"
    conversa = Conversa(
        usuario_id=usuario.id,
        titulo=titulo,
        profile=data.profile,
    )
    db.add(conversa)
    db.commit()
    db.refresh(conversa)
    return _serializar_conversa(conversa)


@app.get("/conversas")
def listar_conversas(
    usuario: Usuario = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conversas = (
        db.query(Conversa)
        .filter(Conversa.usuario_id == usuario.id)
        .order_by(desc(Conversa.atualizada_em))
        .all()
    )
    return {"conversas": [_serializar_conversa(c) for c in conversas]}


@app.get("/conversas/{conversa_id}")
def obter_conversa(
    conversa_id: str,
    usuario: Usuario = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conversa = _obter_conversa_do_usuario(db, conversa_id, usuario)
    return {
        **_serializar_conversa(conversa),
        "mensagens": [_serializar_mensagem(m) for m in conversa.mensagens],
    }


@app.patch("/conversas/{conversa_id}")
def renomear_conversa(
    conversa_id: str,
    data: RenomearConversaRequest,
    usuario: Usuario = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conversa = _obter_conversa_do_usuario(db, conversa_id, usuario)
    titulo = data.titulo.strip()
    if not titulo:
        raise HTTPException(status_code=400, detail="O título não pode ser vazio.")
    conversa.titulo = titulo
    db.commit()
    db.refresh(conversa)
    return _serializar_conversa(conversa)


@app.delete("/conversas/{conversa_id}", status_code=status.HTTP_204_NO_CONTENT)
def deletar_conversa(
    conversa_id: str,
    usuario: Usuario = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conversa = _obter_conversa_do_usuario(db, conversa_id, usuario)
    db.delete(conversa)
    db.commit()
    memory_store.invalidate(conversa_id)
    return None


# ============================================================
# STREAMING — USADO PELO CHAT
# ============================================================

@app.post("/perguntar/stream")
async def fazer_pergunta_stream(
    data: PerguntaStreamRequest,
    usuario: Optional[Usuario] = Depends(get_optional_user),
    db: Session = Depends(get_db),
):

    response_mode = None
    if "response_mode" in data.model_fields_set:
        response_mode = data.response_mode
        if (
            not isinstance(response_mode, str)
            or response_mode not in RESPONSE_MODE_TEMPERATURES
        ):
            modos_validos = ", ".join(RESPONSE_MODE_TEMPERATURES)
            raise HTTPException(
                status_code=400,
                detail=f"response_mode inválido. Valores permitidos: {modos_validos}.",
            )

    if not data.pergunta:
        return {
            "erro": "O campo 'pergunta' é obrigatório."
        }

    pergunta = data.pergunta
    profile = data.profile
    conversa_ativa_id, janela = _resolver_conversa_e_janela(
        usuario=usuario,
        conversa_id=data.conversa_id,
        pergunta=pergunta,
        profile=profile,
        db=db,
    )

    print(
        f"[API] /perguntar/stream | perfil={profile} | conversa={conversa_ativa_id or 'anon'} | turnos_janela={len(janela) // 2}",
        flush=True,
    )
    modo_log = (
        response_mode
        if response_mode is not None
        else "não informado (padrão atual)"
    )
    print(
        f"[API] Modo de resposta recebido em /perguntar/stream: {modo_log}",
        flush=True,
    )

    async def gerar():
        if response_mode is None:
            stream = perguntar_stream(
                pergunta,
                profile=profile,
                historico=janela,
                conversa_id=conversa_ativa_id,
            )
        else:
            stream = perguntar_stream(
                pergunta,
                profile=profile,
                temperature=RESPONSE_MODE_TEMPERATURES[response_mode],
                historico=janela,
                conversa_id=conversa_ativa_id,
            )

        partes_resposta: list[str] = []

        try:
            async for evento in stream:
                if evento.get("tipo") == "token":
                    partes_resposta.append(evento.get("conteudo", ""))
                    yield json.dumps(evento, ensure_ascii=False) + "\n"
                elif evento.get("tipo") == "metadata":
                    if conversa_ativa_id:
                        resposta_final = normalize_markdown("".join(partes_resposta))
                        await asyncio.to_thread(
                            memory_store.append_turn,
                            conversa_ativa_id,
                            pergunta,
                            resposta_final,
                            evento,
                        )
                        evento = {**evento, "conversa_id": conversa_ativa_id}
                    yield json.dumps(evento, ensure_ascii=False) + "\n"
                else:
                    yield json.dumps(evento, ensure_ascii=False) + "\n"

        except Exception as e:
            print(f"[API] Erro em /perguntar/stream: {e!r}", flush=True)
            yield json.dumps({
                "tipo": "metadata",
                "conversa_id": conversa_ativa_id,
                "referencias_principais": [],
                "chunks": [],
                "hallucination_flag": None,
                "erro_metadata": str(e)
            }, ensure_ascii=False) + "\n"

    return StreamingResponse(
        gerar(),
        media_type="application/x-ndjson; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


@app.post("/perguntar/avaliador/stream")
async def perguntar_avaliador_stream_endpoint(data: AvaliadorStreamRequest):
    if not data.pergunta.strip():
        raise HTTPException(status_code=400, detail="O campo 'pergunta' é obrigatório.")

    print(
        f"[API] Perfil recebido em /perguntar/avaliador/stream: {data.profile}",
        flush=True,
    )

    async def gerar():
        try:
            async for evento in perguntar_avaliador_stream(
                data.pergunta,
                ground_truth=data.ground_truth,
                profile=data.profile,
            ):
                yield json.dumps(evento, ensure_ascii=False) + "\n"
        except Exception as e:
            print(f"[API] Erro em /perguntar/avaliador/stream: {e!r}", flush=True)
            yield json.dumps(
                {"tipo": "erro", "mensagem": "Falha ao processar a pergunta."},
                ensure_ascii=False,
            ) + "\n"

    return StreamingResponse(
        gerar(),
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ============================================================
# FLUXO SÍNCRONO — TESTES / BATCH
# ============================================================

@app.post("/perguntar")
async def fazer_pergunta(
    data: PerguntaRequest,
    usuario: Optional[Usuario] = Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    profile = data.profile
    print(f"[API] Perfil recebido em /perguntar: {profile}", flush=True)

    # --------------------------------------------
    # MODO AVALIADOR / LOTE
    # --------------------------------------------

    if data.perguntas:

        resultados = perguntar_lote(
            perguntas=data.perguntas,
            ground_truths=data.ground_truths,
            profile=profile,
        )

        return {
            "modo": "avaliador",
            "resultados": resultados
        }

    # --------------------------------------------
    # MODO SÍNCRONO INDIVIDUAL
    # --------------------------------------------

    if not data.pergunta:

        return {
            "erro": "Informe 'pergunta' ou 'perguntas'."
        }

    conversa_ativa_id, janela = _resolver_conversa_e_janela(
        usuario=usuario,
        conversa_id=data.conversa_id,
        pergunta=data.pergunta,
        profile=profile,
        db=db,
    )

    resposta, chunks, refs_principais, h_flag = perguntar(
        data.pergunta,
        profile=profile,
        historico=janela,
        conversa_id=conversa_ativa_id,
    )

    if conversa_ativa_id:
        memory_store.append_turn(
            conversa_ativa_id,
            data.pergunta,
            resposta,
            metadata={
                "referencias_principais": refs_principais,
                "hallucination_flag": h_flag,
            },
        )

    retorno = {
        "modo": "chat",
        "pergunta": data.pergunta,
        "resposta": resposta,
        "referencias_principais": refs_principais,
        "chunks": chunks,
        "hallucination_flag": h_flag,
    }
    if conversa_ativa_id:
        retorno["conversa_id"] = conversa_ativa_id
    return retorno


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
def health():

    return {
        "status": "ok",
        "service": "SB100 RAG API",
        "database": db_backend(),
        "db_ok": db_ok(),
        "redis": memory_store.redis_ok(),
    }
