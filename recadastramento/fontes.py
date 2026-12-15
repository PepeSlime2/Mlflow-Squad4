"""Camada de finalidade: único acesso do recadastramento às consultas (LGPD).

Só lê o que a finalidade aprovada exige (RECADASTRAMENTO.md, C2 e C9):
- o texto das **perguntas** (`mensagens.content` com `role = 'user'`) das
  conversas do próprio usuário, para contar termos do dicionário;
- o perfil (`conversas.profile`) e o id da conversa, para saber o perfil atual.

As consultas selecionam colunas explícitas e nunca carregam as entidades
`Conversa`/`Mensagem`, para que relacionamentos (títulos, respostas,
referências) não sejam lidos por carga preguiçosa.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from database import Conversa, Mensagem


class ConversaNaoEncontrada(Exception):
    """A conversa não existe ou não pertence ao usuário."""


@dataclass(frozen=True)
class PerfilAtual:
    conversa_id: str
    perfil: str


def _perguntas_do_dono(usuario_id: str):
    return (
        select(Mensagem.content)
        .join(Conversa, Conversa.id == Mensagem.conversa_id)
        .where(Conversa.usuario_id == usuario_id, Mensagem.role == "user")
    )


def perguntas_do_usuario(db: Session, usuario_id: str, limite: int) -> list[str]:
    """Últimas `limite` perguntas do usuário, da mais antiga para a mais nova."""
    consulta = _perguntas_do_dono(usuario_id).order_by(Mensagem.id.desc()).limit(limite)
    recentes = list(db.execute(consulta).scalars())
    recentes.reverse()
    return recentes


def total_perguntas_do_usuario(db: Session, usuario_id: str) -> int:
    """Quantas perguntas o usuário já fez (base da carência após recusa)."""
    consulta = (
        select(func.count(Mensagem.id))
        .join(Conversa, Conversa.id == Mensagem.conversa_id)
        .where(Conversa.usuario_id == usuario_id, Mensagem.role == "user")
    )
    return int(db.execute(consulta).scalar_one())


def perfil_atual_do_usuario(
    db: Session, usuario_id: str, conversa_id: str | None = None
) -> PerfilAtual | None:
    """Perfil da conversa indicada (do próprio usuário) ou da mais recente.

    Retorna None se o usuário ainda não tem conversas. Lança
    `ConversaNaoEncontrada` se `conversa_id` não for do usuário.
    """
    consulta = select(Conversa.id, Conversa.profile).where(
        Conversa.usuario_id == usuario_id
    )
    if conversa_id is not None:
        linha = db.execute(consulta.where(Conversa.id == conversa_id)).first()
        if linha is None:
            raise ConversaNaoEncontrada()
    else:
        linha = db.execute(
            consulta.order_by(Conversa.atualizada_em.desc()).limit(1)
        ).first()
        if linha is None:
            return None
    return PerfilAtual(conversa_id=linha[0], perfil=linha[1])
