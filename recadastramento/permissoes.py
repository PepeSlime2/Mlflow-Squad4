"""Permissões do recadastramento (C8), lidas da tabela a cada requisição."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from auth import get_current_user
from database import Usuario, get_db
from recadastramento.modelos import PermissaoUsuario

PERMISSAO_CONSULTAR = "recadastro:consultar"
PERMISSAO_REVISAR = "recadastro:revisar"
PERMISSOES: tuple[str, ...] = (PERMISSAO_CONSULTAR, PERMISSAO_REVISAR)

MENSAGEM_SEM_PERMISSAO = "Você não tem permissão para esta ação."


class PermissaoInvalida(Exception):
    """Permissão fora da lista `PERMISSOES`."""


class UsuarioInexistente(Exception):
    """Nenhum usuário com o e-mail informado."""


def permissoes_do_usuario(db: Session, usuario_id: str) -> frozenset[str]:
    consulta = select(PermissaoUsuario.permissao).where(
        PermissaoUsuario.usuario_id == usuario_id
    )
    return frozenset(db.execute(consulta).scalars())


def exigir_permissao(permissao: str) -> Callable[..., Usuario]:
    """Dependência FastAPI: 401 sem sessão válida, 403 sem a permissão."""

    def _dependencia(
        usuario: Annotated[Usuario, Depends(get_current_user)],
        db: Annotated[Session, Depends(get_db)],
    ) -> Usuario:
        if permissao not in permissoes_do_usuario(db, usuario.id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail=MENSAGEM_SEM_PERMISSAO
            )
        return usuario

    return _dependencia


def _usuario_por_email(db: Session, email: str, permissao: str) -> Usuario:
    if permissao not in PERMISSOES:
        raise PermissaoInvalida(permissao)
    usuario = db.execute(
        select(Usuario).where(Usuario.email == email.strip().lower())
    ).scalar_one_or_none()
    if usuario is None:
        raise UsuarioInexistente(email)
    return usuario


def conceder(db: Session, email: str, permissao: str) -> None:
    """Concede a permissão (idempotente)."""
    usuario = _usuario_por_email(db, email, permissao)
    if permissao not in permissoes_do_usuario(db, usuario.id):
        db.add(PermissaoUsuario(usuario_id=usuario.id, permissao=permissao))
        db.commit()


def revogar(db: Session, email: str, permissao: str) -> None:
    usuario = _usuario_por_email(db, email, permissao)
    db.execute(
        delete(PermissaoUsuario).where(
            PermissaoUsuario.usuario_id == usuario.id,
            PermissaoUsuario.permissao == permissao,
        )
    )
    db.commit()
