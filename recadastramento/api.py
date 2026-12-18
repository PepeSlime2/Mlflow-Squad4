"""Endpoints `/recadastramento` (contrato em RECADASTRAMENTO.md).

Os corpos são validados manualmente para que erros de validação devolvam
uma mensagem fixa: o 422 padrão do FastAPI ecoa a entrada, o que exporia o
texto das perguntas (C8/C9).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, TypeVar

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from sqlalchemy.orm import Session

from auth import get_optional_user
from database import Usuario, get_db
from recadastramento import servico
from recadastramento.modelos import RecadastroPerfil
from recadastramento.permissoes import (
    PERMISSAO_CONSULTAR,
    PERMISSAO_REVISAR,
    exigir_permissao,
)
from recadastramento.regras import ConfiguracaoRecadastro

router = APIRouter(prefix="/recadastramento", tags=["recadastramento"])

MAX_PERGUNTAS_REQUISICAO = 20
MAX_TERMOS_RESPOSTA = 10
MENSAGEM_DADOS_INVALIDOS = "Dados inválidos para o recadastramento de perfil."

Perfil = Literal[
    "produtor_rural",
    "cooperativa",
    "empresa",
    "pesquisador_universitario",
    "tecnico",
    "instituicao_publica",
    "visitante",
]
StatusRegistro = Literal[
    "PENDENTE", "ACEITA", "RECUSADA", "AGUARDANDO_REVISAO", "APROVADA", "REJEITADA"
]
TextoPergunta = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


# ── SCHEMAS ──


class _Estrito(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SugestaoLogadoRequest(_Estrito):
    conversa_id: str | None = Field(default=None, min_length=1, max_length=36)


class SugestaoAnonimaRequest(_Estrito):
    perfil_atual: Perfil
    perguntas: list[TextoPergunta] = Field(
        min_length=1, max_length=MAX_PERGUNTAS_REQUISICAO
    )
    total_perguntas: int | None = Field(default=None, ge=0, le=1_000_000)
    recusas: list[str] = Field(
        default_factory=list, max_length=MAX_PERGUNTAS_REQUISICAO
    )


class DecisaoRequest(_Estrito):
    decisao: Literal["ACEITAR", "RECUSAR"]


class RevisaoRequest(_Estrito):
    decisao: Literal["APROVAR", "REJEITAR"]
    justificativa: str | None = Field(default=None, max_length=500)


Modelo = TypeVar("Modelo", bound=BaseModel)


def _validar(modelo: type[Modelo], corpo: Any) -> Modelo:
    try:
        return modelo.model_validate(corpo if corpo is not None else {})
    except ValidationError:
        raise HTTPException(status_code=422, detail=MENSAGEM_DADOS_INVALIDOS) from None


def obter_configuracao() -> ConfiguracaoRecadastro:
    """Configuração vigente (variáveis `RECADASTRO_*`)."""
    return ConfiguracaoRecadastro.do_ambiente()


# ── SERIALIZAÇÃO ──


def _iso(valor: datetime | None) -> str | None:
    return valor.isoformat() if isinstance(valor, datetime) else valor


def _serializar_sugestao(r: RecadastroPerfil) -> dict:
    """Visão do próprio usuário: só o necessário para o modal."""
    return {
        "id": r.id,
        "perfil_atual": r.perfil_atual,
        "perfil_sugerido": r.perfil_sugerido,
        "termos_identificados": r.termos.get(r.perfil_sugerido, [])[
            :MAX_TERMOS_RESPOSTA
        ],
        "perguntas_analisadas": r.perguntas_analisadas,
        "criada_em": _iso(r.criada_em),
    }


def _serializar_registro(r: RecadastroPerfil) -> dict:
    """Visão do gestor (C7): registro completo da trilha."""
    return {
        "id": r.id,
        "usuario_id": r.usuario_id,
        "origem": r.origem,
        "conversa_id": r.conversa_id,
        "perfil_atual": r.perfil_atual,
        "perfil_sugerido": r.perfil_sugerido,
        "perfil_aplicado": r.perfil_aplicado,
        "regra": r.regra,
        "versao_regras": r.versao_regras,
        "pontuacao": r.pontuacao,
        "termos_identificados": r.termos,
        "perguntas_analisadas": r.perguntas_analisadas,
        "total_perguntas": r.total_perguntas,
        "status": r.status,
        "revisao_exigida": r.revisao_exigida,
        "criada_em": _iso(r.criada_em),
        "decidida_em": _iso(r.decidida_em),
        "revisada_por": r.revisada_por,
        "revisada_em": _iso(r.revisada_em),
        "justificativa": r.justificativa,
    }


def _serializar_decisao(r: RecadastroPerfil) -> dict:
    return {"id": r.id, "status": r.status, "perfil_vigente": servico.perfil_vigente(r)}


def _erro_http(exc: servico.ErroRecadastro) -> HTTPException:
    return HTTPException(status_code=exc.status_http, detail=exc.mensagem)


# ── DEPENDÊNCIAS ──

CorpoJson = Annotated[Any, Body()]
SessaoDb = Annotated[Session, Depends(get_db)]
UsuarioOpcional = Annotated[Usuario | None, Depends(get_optional_user)]
Configuracao = Annotated[ConfiguracaoRecadastro, Depends(obter_configuracao)]
Consultor = Annotated[Usuario, Depends(exigir_permissao(PERMISSAO_CONSULTAR))]
Revisor = Annotated[Usuario, Depends(exigir_permissao(PERMISSAO_REVISAR))]


# ── USUÁRIO (logado ou anônimo) ──


@router.post("/perfil/sugestao")
def solicitar_sugestao(
    usuario: UsuarioOpcional,
    db: SessaoDb,
    config: Configuracao,
    corpo: CorpoJson = None,
):
    try:
        if usuario is not None:
            dados = _validar(SugestaoLogadoRequest, corpo)
            avaliacao = servico.avaliar_logado(
                db, usuario.id, dados.conversa_id, config
            )
        else:
            dados = _validar(SugestaoAnonimaRequest, corpo)
            avaliacao = servico.avaliar_anonimo(
                db,
                dados.perfil_atual,
                dados.perguntas,
                total_perguntas=dados.total_perguntas,
                recusas=dados.recusas,
                config=config,
            )
    except servico.ErroRecadastro as exc:
        raise _erro_http(exc) from None
    return {
        "status": avaliacao.status,
        "sugestao": _serializar_sugestao(avaliacao.sugestao)
        if avaliacao.sugestao
        else None,
    }


@router.post("/perfil/sugestoes/{sugestao_id}/decisao")
def decidir_sugestao(
    sugestao_id: str,
    usuario: UsuarioOpcional,
    db: SessaoDb,
    config: Configuracao,
    corpo: CorpoJson = None,
):
    dados = _validar(DecisaoRequest, corpo)
    try:
        registro = servico.decidir(
            db, sugestao_id, usuario.id if usuario else None, dados.decisao, config
        )
    except servico.ErroRecadastro as exc:
        raise _erro_http(exc) from None
    return _serializar_decisao(registro)


# ── GESTOR ──


@router.post("/perfil/sugestoes/{sugestao_id}/revisao")
def revisar_sugestao(
    sugestao_id: str,
    revisor: Revisor,
    db: SessaoDb,
    corpo: CorpoJson = None,
):
    dados = _validar(RevisaoRequest, corpo)
    try:
        registro = servico.revisar(
            db, sugestao_id, revisor.id, dados.decisao, dados.justificativa
        )
    except servico.ErroRecadastro as exc:
        raise _erro_http(exc) from None
    return _serializar_decisao(registro)


@router.get("/perfil/sugestoes")
def listar_sugestoes(
    _gestor: Consultor,
    db: SessaoDb,
    status: Annotated[StatusRegistro | None, Query()] = None,
    usuario_id: Annotated[str | None, Query(max_length=36)] = None,
    limite: Annotated[int, Query(ge=1, le=200)] = 50,
    deslocamento: Annotated[int, Query(ge=0)] = 0,
):
    registros, total = servico.listar(db, status, usuario_id, limite, deslocamento)
    return {"sugestoes": [_serializar_registro(r) for r in registros], "total": total}


@router.get("/perfil/sugestoes/{sugestao_id}")
def obter_sugestao(sugestao_id: str, _gestor: Consultor, db: SessaoDb):
    try:
        return _serializar_registro(servico.obter(db, sugestao_id))
    except servico.ErroRecadastro as exc:
        raise _erro_http(exc) from None
