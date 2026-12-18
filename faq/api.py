"""Endpoints `/faq` (contrato em FAQ_MONITORAMENTO.md).

Os corpos são validados manualmente para que erros devolvam uma mensagem
fixa: o 422 padrão do FastAPI ecoa a entrada (padrão do recadastramento).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from auth import get_current_user
from database import Usuario, get_db
from faq import coleta, consulta, saude
from faq.catalogo import ESCOPO_USUARIO, EVENTOS, VERSAO_SCHEMA_ATUAL
from faq.configuracao import ConfiguracaoFaqMonitoramento, obter_configuracao
from faq.consulta import FiltrosConsulta
from faq.historico import LIMITE_MAXIMO, LIMITE_PADRAO, perguntas_frequentes
from faq.permissoes import exigir_permissao_monitoramento
from faq.saude import como_utc

router = APIRouter(prefix="/faq", tags=["faq"])

MAX_EVENTOS_POR_LOTE = 50
MENSAGEM_DADOS_INVALIDOS = "Dados inválidos para o monitoramento do FAQ."
MENSAGEM_FALHA_LISTA = "Não foi possível carregar as perguntas frequentes."
MENSAGEM_FALHA_REGISTRO = "Não foi possível registrar os eventos. Tente novamente."
MENSAGEM_PERIODO_INVALIDO = "Período inválido para a consulta do monitoramento."


# ── SCHEMAS ──


class LoteEventosRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Cada evento é validado contra o catálogo em `faq.coleta`.
    eventos: list[Any] = Field(min_length=1, max_length=MAX_EVENTOS_POR_LOTE)
    descartados_cliente: int = Field(default=0, ge=0, le=100_000)


def _agora() -> datetime:
    return datetime.now(UTC)


def _sessao_valida(valor: str | None) -> str:
    try:
        return str(uuid.UUID(valor)) if valor else str(uuid.uuid4())
    except ValueError:
        return str(uuid.uuid4())


# ── DEPENDÊNCIAS ──

SessaoDb = Annotated[Session, Depends(get_db)]
UsuarioLogado = Annotated[Usuario, Depends(get_current_user)]
Configuracao = Annotated[ConfiguracaoFaqMonitoramento, Depends(obter_configuracao)]


# ── FAQ DO USUÁRIO ──


@router.get("/perguntas")
def listar_perguntas_frequentes(
    usuario: UsuarioLogado,
    db: SessaoDb,
    config: Configuracao,
    limite: Annotated[int, Query(ge=1, le=LIMITE_MAXIMO)] = LIMITE_PADRAO,
    sessao_faq_id: Annotated[str | None, Query(max_length=36)] = None,
):
    sessao = _sessao_valida(sessao_faq_id)
    try:
        perguntas = perguntas_frequentes(db, usuario.id, config, limite)
    except SQLAlchemyError:
        db.rollback()
        print("[FAQ] ERRO ao montar a lista de perguntas frequentes.", flush=True)
        coleta.registrar_evento_servidor(
            db,
            usuario.id,
            "faq_lista_falhou_servidor",
            sessao,
            config,
            _agora(),
            codigo_erro="erro_banco",
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=MENSAGEM_FALHA_LISTA,
        ) from None

    coleta.registrar_evento_servidor(
        db,
        usuario.id,
        "faq_lista_servida",
        sessao,
        config,
        _agora(),
        quantidade_itens=len(perguntas),
        lista_vazia=not perguntas,
    )
    return {
        "escopo": ESCOPO_USUARIO,
        "sessao_faq_id": sessao,
        "perguntas": [
            {"id": p.id, "texto": p.texto, "total": p.total} for p in perguntas
        ],
        "monitoramento": {
            "habilitado": config.habilitado,
            "versao_schema": VERSAO_SCHEMA_ATUAL,
            "guardar_texto": config.guardar_texto_pergunta,
        },
    }


# ── INGESTÃO ──


@router.post("/eventos", status_code=status.HTTP_202_ACCEPTED)
def registrar_eventos(
    usuario: UsuarioLogado,
    db: SessaoDb,
    config: Configuracao,
    corpo: Annotated[Any, Body()] = None,
):
    try:
        dados = LoteEventosRequest.model_validate(corpo if corpo is not None else {})
    except ValidationError:
        raise HTTPException(status_code=422, detail=MENSAGEM_DADOS_INVALIDOS) from None
    try:
        resultado = coleta.registrar_eventos(
            db,
            usuario.id,
            dados.eventos,
            config,
            _agora(),
            descartados_cliente=dados.descartados_cliente,
        )
    except coleta.FalhaPersistencia:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=MENSAGEM_FALHA_REGISTRO,
        ) from None
    return {
        "aceitos": resultado.aceitos,
        "rejeitados": resultado.total_rejeitados,
        "duplicados": resultado.duplicados,
        "habilitado": config.habilitado,
    }


# ── MONITORAMENTO (perfis autorizados) ──

Monitor = Annotated[Usuario, Depends(exigir_permissao_monitoramento)]
EventoCatalogo = Literal[tuple(EVENTOS)]  # type: ignore[valid-type]
Escopo = Literal["usuario", "global"]
Origem = Literal["front", "back"]
TextoFiltro = Annotated[str | None, Query(max_length=64)]


def _data(valor: str | None) -> datetime | None:
    """ISO-8601; sem fuso é tratado como UTC. Inválida -> 422 com mensagem fixa."""
    if valor is None:
        return None
    try:
        instante = datetime.fromisoformat(valor)
    except ValueError:
        raise HTTPException(status_code=422, detail=MENSAGEM_PERIODO_INVALIDO) from None
    return como_utc(instante)


def _filtros(
    inicio: TextoFiltro = None,
    fim: TextoFiltro = None,
    evento: Annotated[EventoCatalogo | None, Query()] = None,
    usuario_ref: TextoFiltro = None,
    pergunta_id: TextoFiltro = None,
    escopo: Annotated[Escopo | None, Query()] = None,
    origem: Annotated[Origem | None, Query()] = None,
) -> FiltrosConsulta:
    return FiltrosConsulta(
        inicio=_data(inicio),
        fim=_data(fim),
        evento=evento,
        usuario_ref=usuario_ref,
        pergunta_id=pergunta_id,
        escopo=escopo,
        origem=origem,
    )


Filtros = Annotated[FiltrosConsulta, Depends(_filtros)]


@router.get("/monitoramento/eventos")
def consultar_eventos(
    _monitor: Monitor,
    db: SessaoDb,
    filtros: Filtros,
    limite: Annotated[int, Query(ge=1, le=200)] = 50,
    deslocamento: Annotated[int, Query(ge=0)] = 0,
):
    eventos, total = consulta.listar_eventos(db, filtros, limite, deslocamento)
    return {"eventos": eventos, "total": total}


@router.get("/monitoramento/indicadores")
def consultar_indicadores(_monitor: Monitor, db: SessaoDb, filtros: Filtros):
    return consulta.indicadores(db, filtros)


@router.get("/monitoramento/saude")
def consultar_saude(
    _monitor: Monitor,
    db: SessaoDb,
    config: Configuracao,
    inicio: TextoFiltro = None,
    fim: TextoFiltro = None,
):
    fim_dt = _data(fim) or _agora()
    inicio_dt = _data(inicio) or fim_dt - timedelta(hours=24)
    try:
        janelas = saude.status_coleta(db, inicio_dt, fim_dt, config)
    except saude.PeriodoInvalido:
        raise HTTPException(status_code=422, detail=MENSAGEM_PERIODO_INVALIDO) from None
    resumo = dict.fromkeys(saude.STATUS_JANELA, 0)
    for janela in janelas:
        resumo[janela["status"]] += 1
    return {
        "habilitado": config.habilitado,
        "intervalo_heartbeat_seg": config.intervalo_heartbeat_seg,
        "janelas": janelas,
        "resumo": resumo,
    }
