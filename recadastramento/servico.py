"""Serviço do recadastramento de perfil: avaliar, decidir, revisar e consultar.

Fluxo (RECADASTRAMENTO.md):
1. `avaliar_*` aplica a regra ativa às perguntas. Só uma sugestão (status
   `SUGERIDO`) gera registro `PENDENTE`; nada é alterado no cadastro.
2. `decidir` registra o aceite ou a recusa do próprio usuário. Com a revisão
   de gestor ligada, o aceite de um usuário logado fica `AGUARDANDO_REVISAO`.
3. `revisar` (gestor) aprova ou rejeita os aceites aguardando revisão.

Logs só levam ids e status: nunca perguntas, termos ou perfis (C8/C9).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from database import Conversa
from recadastramento.fontes import (
    ConversaNaoEncontrada,
    PerfilAtual,
    perfil_atual_do_usuario,
    perguntas_do_usuario,
    total_perguntas_do_usuario,
)
from recadastramento.modelos import (
    ACEITA,
    AGUARDANDO_REVISAO,
    APROVADA,
    ORIGEM_ANONIMO,
    ORIGEM_AUTENTICADO,
    PENDENTE,
    RECUSADA,
    REJEITADA,
    RecadastroPerfil,
)
from recadastramento.regras import (
    STATUS_DADOS_INSUFICIENTES,
    STATUS_SUGERIDO,
    ConfiguracaoRecadastro,
    ResultadoClassificacao,
    classificar,
    transicao_permitida,
)

DecisaoUsuario = Literal["ACEITAR", "RECUSAR"]
DecisaoGestor = Literal["APROVAR", "REJEITAR"]

_STATUS_DE_RECUSA = (RECUSADA, REJEITADA)


# ── ERROS ──


class ErroRecadastro(Exception):
    """Erro de negócio com status HTTP e mensagem segura para o cliente."""

    status_http = 400
    mensagem = "Não foi possível processar o recadastramento."

    def __init__(self, mensagem: str | None = None) -> None:
        super().__init__(mensagem or self.mensagem)
        self.mensagem = mensagem or self.mensagem


class SugestaoNaoEncontrada(ErroRecadastro):
    status_http = 404
    mensagem = "Sugestão de perfil não encontrada."


class ConversaInvalida(ErroRecadastro):
    status_http = 404
    mensagem = "Conversa não encontrada."


class EstadoInvalido(ErroRecadastro):
    status_http = 409
    mensagem = "Esta sugestão não pode mais ser alterada."


# ── RESULTADOS ──


@dataclass(frozen=True)
class Avaliacao:
    status: str
    sugestao: RecadastroPerfil | None


def perfil_vigente(registro: RecadastroPerfil) -> str:
    """Perfil em vigor depois da decisão registrada."""
    return registro.perfil_aplicado or registro.perfil_atual


def _agora() -> datetime:
    return datetime.now(UTC)


def _log(evento: str, registro: RecadastroPerfil) -> None:
    print(
        f"[RECADASTRO] {evento} id={registro.id} origem={registro.origem} "
        f"status={registro.status}",
        flush=True,
    )


# ── AVALIAÇÃO ──


def _novo_registro(
    resultado: ResultadoClassificacao,
    *,
    usuario_id: str | None,
    conversa_id: str | None,
    total_perguntas: int,
    revisao_exigida: bool,
) -> RecadastroPerfil:
    return RecadastroPerfil(
        usuario_id=usuario_id,
        origem=ORIGEM_AUTENTICADO if usuario_id else ORIGEM_ANONIMO,
        conversa_id=conversa_id,
        perfil_atual=resultado.perfil_atual,
        perfil_sugerido=resultado.perfil_sugerido,
        regra=resultado.regra,
        versao_regras=resultado.versao_regras,
        pontuacao_json=json.dumps(resultado.pontuacao, ensure_ascii=False),
        termos_json=json.dumps(
            {p: list(t) for p, t in resultado.termos.items()}, ensure_ascii=False
        ),
        perguntas_analisadas=resultado.perguntas_analisadas,
        total_perguntas=total_perguntas,
        status=PENDENTE,
        revisao_exigida=revisao_exigida,
    )


def _perguntas_desde_recusa(
    registros: Sequence[RecadastroPerfil], total: int
) -> dict[str, int]:
    """Perfil recusado -> perguntas feitas desde a recusa mais recente."""
    desde: dict[str, int] = {}
    for registro in registros:
        decorridas = max(0, total - registro.total_perguntas)
        anterior = desde.get(registro.perfil_sugerido)
        desde[registro.perfil_sugerido] = (
            decorridas if anterior is None else min(anterior, decorridas)
        )
    return desde


def avaliar_logado(
    db: Session,
    usuario_id: str,
    conversa_id: str | None = None,
    config: ConfiguracaoRecadastro | None = None,
) -> Avaliacao:
    """Avalia as perguntas salvas do usuário e, se couber, cria a sugestão."""
    config = config or ConfiguracaoRecadastro()
    try:
        atual = perfil_atual_do_usuario(db, usuario_id, conversa_id)
    except ConversaNaoEncontrada as exc:
        raise ConversaInvalida() from exc
    if atual is None:
        return Avaliacao(STATUS_DADOS_INSUFICIENTES, None)

    total = total_perguntas_do_usuario(db, usuario_id)
    recusas = db.execute(
        select(RecadastroPerfil).where(
            RecadastroPerfil.usuario_id == usuario_id,
            RecadastroPerfil.status.in_(_STATUS_DE_RECUSA),
        )
    ).scalars()
    resultado = classificar(
        perguntas_do_usuario(db, usuario_id, config.max_perguntas),
        atual.perfil,
        perguntas_desde_recusa=_perguntas_desde_recusa(list(recusas), total),
        config=config,
    )
    if resultado.status != STATUS_SUGERIDO:
        return Avaliacao(resultado.status, None)

    pendente = db.execute(
        select(RecadastroPerfil).where(
            RecadastroPerfil.usuario_id == usuario_id,
            RecadastroPerfil.status == PENDENTE,
            RecadastroPerfil.conversa_id == atual.conversa_id,
            RecadastroPerfil.perfil_atual == atual.perfil,
            RecadastroPerfil.perfil_sugerido == resultado.perfil_sugerido,
            RecadastroPerfil.revisao_exigida == config.revisao_gestor,
        )
    ).scalar()
    if pendente is not None:
        return Avaliacao(STATUS_SUGERIDO, pendente)

    registro = _novo_registro(
        resultado,
        usuario_id=usuario_id,
        conversa_id=atual.conversa_id,
        total_perguntas=total,
        revisao_exigida=config.revisao_gestor,
    )
    db.add(registro)
    db.commit()
    _log("sugestao_criada", registro)
    return Avaliacao(STATUS_SUGERIDO, registro)


def avaliar_anonimo(
    db: Session,
    perfil_atual: str,
    perguntas: Sequence[str],
    total_perguntas: int | None = None,
    recusas: Sequence[str] = (),
    config: ConfiguracaoRecadastro | None = None,
) -> Avaliacao:
    """Avalia as perguntas da sessão anônima; o texto não é guardado."""
    config = config or ConfiguracaoRecadastro()
    total = max(total_perguntas or 0, len(perguntas))
    recusadas: list[RecadastroPerfil] = []
    if recusas:
        recusadas = list(
            db.execute(
                select(RecadastroPerfil).where(
                    RecadastroPerfil.id.in_(list(recusas)),
                    RecadastroPerfil.usuario_id.is_(None),
                    RecadastroPerfil.status == RECUSADA,
                )
            ).scalars()
        )
    resultado = classificar(
        perguntas,
        perfil_atual,
        perguntas_desde_recusa=_perguntas_desde_recusa(recusadas, total),
        config=config,
    )
    if resultado.status != STATUS_SUGERIDO:
        return Avaliacao(resultado.status, None)

    # Sugestões anônimas não passam por gestor: não há a quem aplicar depois.
    registro = _novo_registro(
        resultado,
        usuario_id=None,
        conversa_id=None,
        total_perguntas=total,
        revisao_exigida=False,
    )
    db.add(registro)
    db.commit()
    _log("sugestao_criada", registro)
    return Avaliacao(STATUS_SUGERIDO, registro)


# ── DECISÃO E REVISÃO ──


def _obter_registro(db: Session, sugestao_id: str) -> RecadastroPerfil:
    registro = db.get(RecadastroPerfil, sugestao_id)
    if registro is None:
        raise SugestaoNaoEncontrada()
    return registro


def _perfil_alvo(db: Session, registro: RecadastroPerfil) -> PerfilAtual | None:
    """Conversa cujo perfil será alterado: a da sugestão ou a mais recente."""
    if registro.usuario_id is None:
        return None
    try:
        return perfil_atual_do_usuario(db, registro.usuario_id, registro.conversa_id)
    except ConversaNaoEncontrada:
        return perfil_atual_do_usuario(db, registro.usuario_id)


def _aplicar_perfil(db: Session, registro: RecadastroPerfil, novo_status: str) -> None:
    """Grava o perfil sugerido, se o cadastro não mudou desde a sugestão (C6)."""
    if not transicao_permitida(registro.perfil_atual, registro.perfil_sugerido):
        raise EstadoInvalido("Transição de perfil não permitida.")
    alvo = _perfil_alvo(db, registro)
    if alvo is not None and alvo.perfil != registro.perfil_atual:
        raise EstadoInvalido(
            "O perfil mudou desde a sugestão. Faça uma nova avaliação."
        )
    if alvo is not None:
        # Atualização direta da coluna: não carrega título nem mensagens e
        # preserva `atualizada_em` (a ordem do histórico não muda).
        db.execute(
            update(Conversa)
            .where(Conversa.id == alvo.conversa_id)
            .values(
                profile=registro.perfil_sugerido, atualizada_em=Conversa.atualizada_em
            )
        )
    registro.status = novo_status
    registro.perfil_aplicado = registro.perfil_sugerido


def decidir(
    db: Session,
    sugestao_id: str,
    usuario_id: str | None,
    decisao: DecisaoUsuario,
    config: ConfiguracaoRecadastro | None = None,
) -> RecadastroPerfil:
    """Aceite ou recusa do próprio usuário (anônimo: `usuario_id=None`).

    A exigência de revisão vale se estava ligada na criação da sugestão **ou**
    se está ligada agora: um id antigo não serve para contornar a revisão.
    """
    config = config or ConfiguracaoRecadastro()
    registro = _obter_registro(db, sugestao_id)
    if registro.usuario_id != usuario_id:
        raise SugestaoNaoEncontrada()
    if registro.status != PENDENTE:
        raise EstadoInvalido("Esta sugestão já foi decidida.")

    if decisao == "RECUSAR":
        registro.status = RECUSADA
    elif registro.usuario_id is not None and (
        registro.revisao_exigida or config.revisao_gestor
    ):
        if not transicao_permitida(registro.perfil_atual, registro.perfil_sugerido):
            raise EstadoInvalido("Transição de perfil não permitida.")
        registro.status = AGUARDANDO_REVISAO
    else:
        _aplicar_perfil(db, registro, ACEITA)
    registro.decidida_em = _agora()
    db.commit()
    _log("sugestao_decidida", registro)
    return registro


def revisar(
    db: Session,
    sugestao_id: str,
    revisor_id: str,
    decisao: DecisaoGestor,
    justificativa: str | None = None,
) -> RecadastroPerfil:
    """Aprovação ou rejeição do gestor para aceites aguardando revisão."""
    registro = _obter_registro(db, sugestao_id)
    if registro.status != AGUARDANDO_REVISAO:
        raise EstadoInvalido("Esta sugestão não está aguardando revisão.")

    if decisao == "APROVAR":
        _aplicar_perfil(db, registro, APROVADA)
    else:
        registro.status = REJEITADA
    registro.revisada_por = revisor_id
    registro.revisada_em = _agora()
    registro.justificativa = justificativa
    db.commit()
    _log("sugestao_revisada", registro)
    return registro


# ── CONSULTA (GESTOR) ──


def listar(
    db: Session,
    status: str | None = None,
    usuario_id: str | None = None,
    limite: int = 50,
    deslocamento: int = 0,
) -> tuple[list[RecadastroPerfil], int]:
    """Registros da trilha, do mais recente para o mais antigo."""
    filtros = []
    if status:
        filtros.append(RecadastroPerfil.status == status)
    if usuario_id:
        filtros.append(RecadastroPerfil.usuario_id == usuario_id)
    total = db.execute(
        select(func.count(RecadastroPerfil.id)).where(*filtros)
    ).scalar_one()
    registros = db.execute(
        select(RecadastroPerfil)
        .where(*filtros)
        .order_by(RecadastroPerfil.criada_em.desc())
        .limit(limite)
        .offset(deslocamento)
    ).scalars()
    return list(registros), int(total)


def obter(db: Session, sugestao_id: str) -> RecadastroPerfil:
    return _obter_registro(db, sugestao_id)
