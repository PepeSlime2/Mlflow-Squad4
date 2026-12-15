"""Tabelas do recadastramento de perfil (criadas por `init_db()` / `create_all`).

Nenhuma tabela existente é alterada: o perfil continua em `conversas.profile`.
- `recadastros_perfil`: trilha de auditoria (C7), sem texto de perguntas (C9).
- `permissoes_usuario`: permissões `recadastro:*` dos gestores (C8).
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
    inspect,
)

from database import Base

# ── STATUS DO REGISTRO ──

PENDENTE = "PENDENTE"
ACEITA = "ACEITA"
RECUSADA = "RECUSADA"
AGUARDANDO_REVISAO = "AGUARDANDO_REVISAO"
APROVADA = "APROVADA"
REJEITADA = "REJEITADA"
STATUS_REGISTRO: tuple[str, ...] = (
    PENDENTE,
    ACEITA,
    RECUSADA,
    AGUARDANDO_REVISAO,
    APROVADA,
    REJEITADA,
)

ORIGEM_AUTENTICADO = "AUTENTICADO"
ORIGEM_ANONIMO = "ANONIMO"

# Únicas transições aceitas pelo guarda de imutabilidade.
_TRANSICOES_REGISTRO: dict[str, frozenset[str]] = {
    PENDENTE: frozenset({ACEITA, RECUSADA, AGUARDANDO_REVISAO}),
    AGUARDANDO_REVISAO: frozenset({APROVADA, REJEITADA}),
}
_CAMPOS_DE_DECISAO = frozenset(
    {
        "status",
        "perfil_aplicado",
        "decidida_em",
        "revisada_por",
        "revisada_em",
        "justificativa",
    }
)


class RegistroImutavelError(Exception):
    """Tentativa de editar ou apagar um registro da trilha de auditoria."""


def _agora_utc() -> datetime:
    return datetime.now(UTC)


def _novo_uuid() -> str:
    return str(uuid.uuid4())


# ── TABELAS ──


class RecadastroPerfil(Base):
    __tablename__ = "recadastros_perfil"

    id = Column(String(36), primary_key=True, default=_novo_uuid)
    # Sem FK: a trilha sobrevive à exclusão do usuário ou da conversa.
    usuario_id = Column(String(36), nullable=True, index=True)
    origem = Column(String(16), nullable=False)
    conversa_id = Column(String(36), nullable=True)
    perfil_atual = Column(String(64), nullable=False)
    perfil_sugerido = Column(String(64), nullable=False)
    perfil_aplicado = Column(String(64), nullable=True)
    regra = Column(String(64), nullable=False)
    versao_regras = Column(String(32), nullable=False)
    pontuacao_json = Column(Text, nullable=False)
    termos_json = Column(Text, nullable=False)
    perguntas_analisadas = Column(Integer, nullable=False)
    total_perguntas = Column(Integer, nullable=False)
    status = Column(String(24), nullable=False, default=PENDENTE)
    revisao_exigida = Column(Boolean, nullable=False, default=False)
    criada_em = Column(DateTime(timezone=True), nullable=False, default=_agora_utc)
    decidida_em = Column(DateTime(timezone=True), nullable=True)
    revisada_por = Column(String(36), nullable=True)
    revisada_em = Column(DateTime(timezone=True), nullable=True)
    justificativa = Column(String(500), nullable=True)

    __table_args__ = (Index("idx_recadastros_status_criada", "status", "criada_em"),)

    @property
    def pontuacao(self) -> dict[str, int]:
        return json.loads(self.pontuacao_json)

    @property
    def termos(self) -> dict[str, list[str]]:
        return json.loads(self.termos_json)


class PermissaoUsuario(Base):
    __tablename__ = "permissoes_usuario"

    id = Column(Integer, primary_key=True, autoincrement=True)
    usuario_id = Column(
        String(36), ForeignKey("usuarios.id", ondelete="CASCADE"), nullable=False
    )
    permissao = Column(String(64), nullable=False)
    concedida_em = Column(DateTime(timezone=True), nullable=False, default=_agora_utc)

    __table_args__ = (
        UniqueConstraint("usuario_id", "permissao", name="uq_permissao_usuario"),
    )


# ── GUARDA DE IMUTABILIDADE (C7) ──


@event.listens_for(RecadastroPerfil, "before_update")
def _impedir_edicao(_mapper, _connection, alvo: RecadastroPerfil) -> None:
    """Só permite a transição de status válida com os campos da decisão."""
    estado = inspect(alvo)
    alterados = {attr.key for attr in estado.attrs if attr.history.has_changes()}
    if not alterados:
        return
    historico_status = estado.attrs.status.history
    anterior = historico_status.deleted[0] if historico_status.deleted else None
    transicao_valida = alvo.status in _TRANSICOES_REGISTRO.get(anterior, frozenset())
    if alterados - _CAMPOS_DE_DECISAO or not transicao_valida:
        raise RegistroImutavelError("Registro de recadastramento não pode ser editado.")


@event.listens_for(RecadastroPerfil, "before_delete")
def _impedir_exclusao(_mapper, _connection, _alvo: RecadastroPerfil) -> None:
    raise RegistroImutavelError("Registro de recadastramento não pode ser apagado.")
