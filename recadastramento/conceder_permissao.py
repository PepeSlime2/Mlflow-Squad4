"""Concede ou revoga permissões do recadastramento.

Uso:
    python -m recadastramento.conceder_permissao <email> <permissao> [--revogar]

Permissões: recadastro:consultar, recadastro:revisar.
Usa o banco configurado em `DATABASE_URL` / `CHAT_DB_PATH` (ver database.py).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import recadastramento.modelos  # noqa: F401  (registra as tabelas no create_all)
from database import SessionLocal, init_db
from recadastramento.permissoes import PERMISSOES, UsuarioInexistente, conceder, revogar


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Permissões do recadastramento de perfil."
    )
    parser.add_argument("email", help="e-mail do usuário já cadastrado")
    parser.add_argument("permissao", choices=PERMISSOES)
    parser.add_argument("--revogar", action="store_true", help="remove a permissão")
    args = parser.parse_args(argv)

    init_db()
    with SessionLocal() as db:
        try:
            if args.revogar:
                revogar(db, args.email, args.permissao)
            else:
                conceder(db, args.email, args.permissao)
        except UsuarioInexistente:
            print(
                "[RECADASTRO] Usuario nao encontrado para o e-mail informado.",
                flush=True,
            )
            return 1
    acao = "revogada" if args.revogar else "concedida"
    print(f"[RECADASTRO] Permissao {args.permissao} {acao}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
