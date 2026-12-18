"""Concede ou revoga a permissão de consulta do monitoramento do FAQ.

Uso:
    python -m faq.conceder_permissao <email> [--permissao faq:monitorar] [--revogar]

Usa o banco configurado em `DATABASE_URL` / `CHAT_DB_PATH` (ver database.py).
Quais permissões dão acesso é definido por FAQ_MONITORAMENTO_PERMISSOES_AUTORIZADAS.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

from sqlalchemy.orm import Session

import faq.modelos  # noqa: F401  (registra as tabelas no create_all)
import recadastramento.modelos  # noqa: F401  (tabela permissoes_usuario)
from faq.configuracao import PERMISSAO_MONITORAR
from faq.permissoes import (
    PermissaoInvalida,
    conceder_permissao_faq,
    revogar_permissao_faq,
)
from recadastramento.permissoes import UsuarioInexistente


def main(
    argv: Sequence[str] | None = None,
    fabrica: Callable[[], Session] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="Permissão do monitoramento do FAQ.")
    parser.add_argument("email", help="e-mail do usuário já cadastrado")
    parser.add_argument("--permissao", default=PERMISSAO_MONITORAR)
    parser.add_argument("--revogar", action="store_true", help="remove a permissão")
    args = parser.parse_args(argv)

    if fabrica is None:
        from database import SessionLocal, init_db

        init_db()
        fabrica = SessionLocal
    with fabrica() as db:
        try:
            if args.revogar:
                revogar_permissao_faq(db, args.email, args.permissao)
            else:
                conceder_permissao_faq(db, args.email, args.permissao)
        except UsuarioInexistente:
            print("[FAQ] Usuario nao encontrado para o e-mail informado.", flush=True)
            return 1
        except PermissaoInvalida:
            print("[FAQ] Permissao invalida (formato area:acao).", flush=True)
            return 2
    acao = "revogada" if args.revogar else "concedida"
    print(f"[FAQ] Permissao {args.permissao} {acao}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
