"""Consulta dos dados de monitoramento do FAQ (critério 4).

Dimensões: período (`recebido_em`, relógio do servidor), tipo de evento,
usuário (`usuario_ref`, valor opaco conforme o modo gravado), pergunta
(`pergunta_id`), escopo e origem. Nada aqui reverte um pseudônimo.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import distinct, func, select
from sqlalchemy.orm import Session

from faq.catalogo import ORIGEM_FRONT
from faq.modelos import FaqEvento
from faq.saude import como_utc

MAX_PERGUNTAS_RANKING = 10


@dataclass(frozen=True)
class FiltrosConsulta:
    inicio: datetime | None = None
    fim: datetime | None = None
    evento: str | None = None
    usuario_ref: str | None = None
    pergunta_id: str | None = None
    escopo: str | None = None
    origem: str | None = None

    def condicoes(self) -> list:
        condicoes = []
        if self.inicio is not None:
            condicoes.append(FaqEvento.recebido_em >= self.inicio)
        if self.fim is not None:
            condicoes.append(FaqEvento.recebido_em < self.fim)
        for coluna, valor in (
            (FaqEvento.evento, self.evento),
            (FaqEvento.usuario_ref, self.usuario_ref),
            (FaqEvento.pergunta_id, self.pergunta_id),
            (FaqEvento.escopo, self.escopo),
            (FaqEvento.origem, self.origem),
        ):
            if valor is not None:
                condicoes.append(coluna == valor)
        return condicoes


def _iso(valor: datetime | None) -> str | None:
    return como_utc(valor).isoformat() if isinstance(valor, datetime) else None


def serializar_evento(e: FaqEvento) -> dict:
    """Campos do catálogo + identificação gravada; sem a chave interna."""
    dados = {
        "evento_id": e.evento_id,
        "evento": e.evento,
        "versao_schema": e.versao_schema,
        "escopo": e.escopo,
        "origem": e.origem,
        "sessao_faq_id": e.sessao_faq_id,
        "usuario_ref": e.usuario_ref,
        "modo_id_usuario": e.modo_id_usuario,
        "ocorrido_em": _iso(e.ocorrido_em),
        "recebido_em": _iso(e.recebido_em),
    }
    for campo in (
        "pergunta_id",
        "posicao",
        "quantidade_itens",
        "lista_vazia",
        "duracao_ms",
        "motivo",
        "codigo_erro",
        "texto_pergunta",
    ):
        valor = getattr(e, campo)
        if valor is not None:
            dados[campo] = valor
    return dados


def listar_eventos(
    db: Session, filtros: FiltrosConsulta, limite: int, deslocamento: int
) -> tuple[list[dict], int]:
    """Eventos do mais recente para o mais antigo."""
    condicoes = filtros.condicoes()
    total = db.execute(select(func.count(FaqEvento.id)).where(*condicoes)).scalar_one()
    eventos = db.execute(
        select(FaqEvento)
        .where(*condicoes)
        .order_by(FaqEvento.recebido_em.desc(), FaqEvento.id.desc())
        .limit(limite)
        .offset(deslocamento)
    ).scalars()
    return [serializar_evento(e) for e in eventos], int(total)


def indicadores(db: Session, filtros: FiltrosConsulta) -> dict:
    """Indicadores do período (definições em FAQ_MONITORAMENTO.md)."""
    base = filtros.condicoes()

    def contar(evento: str, *extra) -> int:
        consulta = select(func.count(FaqEvento.id)).where(
            *base, FaqEvento.evento == evento, *extra
        )
        return int(db.execute(consulta).scalar_one())

    sessoes = db.execute(
        select(func.count(distinct(FaqEvento.sessao_faq_id))).where(
            *base, FaqEvento.origem == ORIGEM_FRONT
        )
    ).scalar_one()
    usuarios = db.execute(
        select(func.count(distinct(FaqEvento.usuario_ref))).where(
            *base, FaqEvento.usuario_ref.is_not(None)
        )
    ).scalar_one()
    sem_usuario = db.execute(
        select(func.count(FaqEvento.id)).where(*base, FaqEvento.usuario_ref.is_(None))
    ).scalar_one()
    ranking = db.execute(
        select(FaqEvento.pergunta_id, func.count(FaqEvento.id).label("total"))
        .where(*base, FaqEvento.evento == "faq_pergunta_selecionada")
        .group_by(FaqEvento.pergunta_id)
        .order_by(func.count(FaqEvento.id).desc(), FaqEvento.pergunta_id)
        .limit(MAX_PERGUNTAS_RANKING)
    ).all()
    duracao = db.execute(
        select(func.avg(FaqEvento.duracao_ms)).where(
            *base, FaqEvento.evento == "faq_fechado", FaqEvento.duracao_ms.is_not(None)
        )
    ).scalar_one()

    # Sessões em que o servidor entregou a lista e o front não confirmou nem
    # relatou falha: sinal de perda de eventos no cliente (critério 6).
    resposta_front = select(FaqEvento.sessao_faq_id).where(
        FaqEvento.evento.in_(("faq_lista_carregada", "faq_lista_falhou"))
    )
    sem_confirmacao = contar(
        "faq_lista_servida", FaqEvento.sessao_faq_id.not_in(resposta_front)
    )
    return {
        "total_aberturas": contar("faq_aberto"),
        "sessoes": int(sessoes),
        "usuarios_ativos": int(usuarios),
        "eventos_sem_usuario": int(sem_usuario),
        "perguntas_mais_consultadas": [
            {"pergunta_id": pid, "total": int(total)} for pid, total in ranking
        ],
        "selecoes_de_pergunta": contar("faq_pergunta_selecionada"),
        "listas_servidas": contar("faq_lista_servida"),
        "listas_carregadas": contar("faq_lista_carregada"),
        "listas_vazias": contar("faq_lista_carregada", FaqEvento.lista_vazia.is_(True)),
        "falhas_carregamento": contar("faq_lista_falhou")
        + contar("faq_lista_falhou_servidor"),
        "duracao_media_ms": round(float(duracao)) if duracao is not None else None,
        "listas_servidas_sem_confirmacao_front": sem_confirmacao,
    }
