"""Aplica a retenção do monitoramento do FAQ fora da API (ex.: cron diário).

Uso:
    python -m faq.expurgar

Lê `FAQ_MONITORAMENTO_RETENCAO_DIAS` e o banco de `DATABASE_URL` /
`CHAT_DB_PATH` (ver database.py).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy.orm import Session

import faq.modelos  # noqa: F401  (registra as tabelas no create_all)
from faq.configuracao import carregar_configuracao
from faq.retencao import expurgar


def main(fabrica: Callable[[], Session] | None = None) -> int:
    from database import SessionLocal, init_db

    if fabrica is None:
        init_db()
        fabrica = SessionLocal
    config = carregar_configuracao()
    with fabrica() as db:
        expurgar(db, datetime.now(UTC), config.retencao_dias)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
