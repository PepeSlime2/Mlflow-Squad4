"""Tabelas do monitoramento do FAQ (criadas por `init_db()` / `create_all`).

- `faq_eventos`: um registro por evento aceito do catálogo. Não tem coluna
  para e-mail, nome, token, IP ou id interno (o usuário só entra por
  `usuario_ref`, conforme o modo gravado em `modo_id_usuario`).
- `faq_saude_coleta`: uma linha por janela de heartbeat com os contadores da
  coleta (diferencia "sem eventos" de "falha de coleta").
Nenhuma tabela existente é alterada. Retenção: `faq/retencao.py`.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from sqlalchemy import Boolean, Column, DateTime, Index, Integer, String, Text

from database import Base


def _agora_utc() -> datetime:
    return datetime.now(UTC)


class FaqEvento(Base):
    __tablename__ = "faq_eventos"

    id = Column(Integer, primary_key=True, autoincrement=True)
    evento_id = Column(String(36), unique=True, nullable=False)
    evento = Column(String(40), nullable=False)
    versao_schema = Column(Integer, nullable=False)
    escopo = Column(String(16), nullable=False)
    origem = Column(String(8), nullable=False)
    sessao_faq_id = Column(String(36), nullable=False, index=True)
    usuario_ref = Column(String(64), nullable=True, index=True)
    modo_id_usuario = Column(String(16), nullable=False)
    pergunta_id = Column(String(64), nullable=True, index=True)
    posicao = Column(Integer, nullable=True)
    quantidade_itens = Column(Integer, nullable=True)
    lista_vazia = Column(Boolean, nullable=True)
    duracao_ms = Column(Integer, nullable=True)
    motivo = Column(String(16), nullable=True)
    codigo_erro = Column(String(32), nullable=True)
    texto_pergunta = Column(String(2000), nullable=True)
    ocorrido_em = Column(DateTime(timezone=True), nullable=False)
    recebido_em = Column(DateTime(timezone=True), nullable=False, default=_agora_utc)

    __table_args__ = (
        Index("idx_faq_eventos_recebido_evento", "recebido_em", "evento"),
    )


class FaqSaudeColeta(Base):
    __tablename__ = "faq_saude_coleta"

    id = Column(Integer, primary_key=True, autoincrement=True)
    inicio_janela = Column(DateTime(timezone=True), unique=True, nullable=False)
    heartbeat_em = Column(DateTime(timezone=True), nullable=True)
    eventos_aceitos = Column(Integer, nullable=False, default=0)
    eventos_rejeitados_json = Column(Text, nullable=False, default="{}")
    eventos_duplicados = Column(Integer, nullable=False, default=0)
    falhas_persistencia = Column(Integer, nullable=False, default=0)
    descartes_cliente = Column(Integer, nullable=False, default=0)

    @property
    def rejeitados(self) -> dict[str, int]:
        return json.loads(self.eventos_rejeitados_json or "{}")

    @property
    def total_rejeitados(self) -> int:
        return sum(self.rejeitados.values())
