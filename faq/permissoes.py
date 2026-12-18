"""Acesso aos dados de monitoramento do FAQ (critério 7).

Reusa a tabela `permissoes_usuario` e a leitura `permissoes_do_usuario` do
recadastramento. Quem pode consultar é definido por
`FAQ_MONITORAMENTO_PERMISSOES_AUTORIZADAS` (padrão `faq:monitorar`): basta
ter **uma** das permissões da lista. A verificação é feita no backend a cada
requisição.
"""

from __future__ import annotations

import re
from typing import Annotated

from fastapi import Depends, HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from auth import get_current_user
from database import Usuario, get_db
from faq.configuracao import ConfiguracaoFaqMonitoramento, obter_configuracao
from recadastramento.modelos import PermissaoUsuario
from recadastramento.permissoes import (
    MENSAGEM_SEM_PERMISSAO,
    UsuarioInexistente,
    permissoes_do_usuario,
)

_PERMISSAO_RE = re.compile(r"^[a-z_]+:[a-z_]+$")


class PermissaoInvalida(Exception):
    """Permissão fora do formato `area:acao`."""


def exigir_permissao_monitoramento(
    usuario: Annotated[Usuario, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    config: Annotated[ConfiguracaoFaqMonitoramento, Depends(obter_configuracao)],
) -> Usuario:
    """401 sem sessão válida; 403 sem nenhuma das permissões autorizadas."""
    if not permissoes_do_usuario(db, usuario.id) & set(config.permissoes_autorizadas):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail=MENSAGEM_SEM_PERMISSAO
        )
    return usuario


def _usuario_por_email(db: Session, email: str, permissao: str) -> Usuario:
    if not _PERMISSAO_RE.match(permissao):
        raise PermissaoInvalida(permissao)
    usuario = db.execute(
        select(Usuario).where(Usuario.email == email.strip().lower())
    ).scalar_one_or_none()
    if usuario is None:
        raise UsuarioInexistente(email)
    return usuario


def conceder_permissao_faq(db: Session, email: str, permissao: str) -> None:
    """Concede a permissão (idempotente)."""
    usuario = _usuario_por_email(db, email, permissao)
    if permissao not in permissoes_do_usuario(db, usuario.id):
        db.add(PermissaoUsuario(usuario_id=usuario.id, permissao=permissao))
        db.commit()


def revogar_permissao_faq(db: Session, email: str, permissao: str) -> None:
    usuario = _usuario_por_email(db, email, permissao)
    db.execute(
        delete(PermissaoUsuario).where(
            PermissaoUsuario.usuario_id == usuario.id,
            PermissaoUsuario.permissao == permissao,
        )
    )
    db.commit()
