"""Retenção e rotinas periódicas do monitoramento do FAQ (critérios 5, 6 e 8).

- `expurgar`: apaga eventos e janelas de saúde mais antigos que
  `FAQ_MONITORAMENTO_RETENCAO_DIAS` (pelo relógio do servidor).
- `executar_ciclo`: um passo da rotina (heartbeat + expurgo quando devido).
- `criar_ciclo_de_vida`: lifespan do FastAPI. Na subida, valida a
  configuração, roda o primeiro ciclo e mantém a rotina em segundo plano:
  heartbeat a cada janela e expurgo a cada 24 h. Para ambientes sem a API no
  ar, há o CLI `python -m faq.expurgar` (agendável no cron).
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from faq import saude
from faq.configuracao import ConfiguracaoFaqMonitoramento, carregar_configuracao
from faq.modelos import FaqEvento, FaqSaudeColeta

INTERVALO_EXPURGO = timedelta(hours=24)


def expurgar(db: Session, agora: datetime, dias: int) -> dict[str, int]:
    """Remove o que passou da retenção. Devolve quantos registros saíram."""
    limite = saude.como_utc(agora) - timedelta(days=dias)
    eventos = db.execute(delete(FaqEvento).where(FaqEvento.recebido_em < limite))
    janelas = db.execute(
        delete(FaqSaudeColeta).where(FaqSaudeColeta.inicio_janela < limite)
    )
    db.commit()
    removidos = {"eventos": eventos.rowcount or 0, "janelas": janelas.rowcount or 0}
    print(
        f"[FAQ] expurgo retencao={dias}d eventos={removidos['eventos']} "
        f"janelas={removidos['janelas']}",
        flush=True,
    )
    return removidos


def executar_ciclo(
    fabrica: Callable[[], Session],
    config: ConfiguracaoFaqMonitoramento,
    agora: datetime,
    *,
    expurgar_agora: bool,
) -> None:
    """Heartbeat (se habilitado) e expurgo. Falha de banco vira log, não derruba a API."""
    with fabrica() as db:
        try:
            if config.habilitado:
                saude.registrar_heartbeat(db, agora, config)
            if expurgar_agora:
                expurgar(db, agora, config.retencao_dias)
        except SQLAlchemyError:
            db.rollback()
            print("[FAQ] ERRO rotina de heartbeat/expurgo falhou.", flush=True)


async def _rotina(
    fabrica: Callable[[], Session], config: ConfiguracaoFaqMonitoramento
) -> None:
    ultimo_expurgo = datetime.now(UTC)
    while True:
        espera = saude.segundos_ate_proxima_janela(
            datetime.now(UTC), config.intervalo_heartbeat_seg
        )
        await asyncio.sleep(espera)
        agora = datetime.now(UTC)
        devido = agora - ultimo_expurgo >= INTERVALO_EXPURGO
        await asyncio.to_thread(
            executar_ciclo, fabrica, config, agora, expurgar_agora=devido
        )
        if devido:
            ultimo_expurgo = agora


def criar_ciclo_de_vida(
    fabrica: Callable[[], Session] | sessionmaker | None = None,
    obter_config: Callable[[], ConfiguracaoFaqMonitoramento] = carregar_configuracao,
):
    """Lifespan para `FastAPI(lifespan=...)`."""

    @contextlib.asynccontextmanager
    async def _ciclo_de_vida(_app) -> AsyncIterator[None]:
        if fabrica is None:
            from database import SessionLocal

            fabrica_efetiva = SessionLocal
        else:
            fabrica_efetiva = fabrica
        config = obter_config()
        await asyncio.to_thread(
            executar_ciclo,
            fabrica_efetiva,
            config,
            datetime.now(UTC),
            expurgar_agora=True,
        )
        tarefa = asyncio.create_task(_rotina(fabrica_efetiva, config))
        try:
            yield
        finally:
            tarefa.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await tarefa

    return _ciclo_de_vida
