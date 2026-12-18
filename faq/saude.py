"""Saúde da coleta do FAQ (critérios 5 e 6).

O tempo é dividido em janelas de `intervalo_heartbeat_seg`. Cada janela
guarda o heartbeat do coletor e os contadores da ingestão. Assim a consulta
distingue:
- `coletado`: chegaram eventos e não houve falha;
- `sem_eventos`: o coletor estava no ar (heartbeat) e nada chegou;
- `falha_coleta`: houve rejeição, falha de persistência ou descarte no cliente;
- `sem_sinal`: nenhum heartbeat nem evento (API parada ou banco fora);
- `desabilitado`: monitoramento desligado pela configuração vigente.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from faq.configuracao import ConfiguracaoFaqMonitoramento
from faq.modelos import FaqSaudeColeta

STATUS_COLETADO = "coletado"
STATUS_SEM_EVENTOS = "sem_eventos"
STATUS_FALHA_COLETA = "falha_coleta"
STATUS_SEM_SINAL = "sem_sinal"
STATUS_DESABILITADO = "desabilitado"
STATUS_JANELA: tuple[str, ...] = (
    STATUS_SEM_EVENTOS,
    STATUS_COLETADO,
    STATUS_FALHA_COLETA,
    STATUS_SEM_SINAL,
    STATUS_DESABILITADO,
)

MAX_JANELAS_CONSULTA = 2000

_EPOCA = datetime(1970, 1, 1, tzinfo=UTC)


class PeriodoInvalido(Exception):
    """Período vazio, invertido ou com janelas demais."""


def como_utc(valor: datetime) -> datetime:
    """O SQLite devolve datas sem fuso; todas são gravadas em UTC."""
    return valor.replace(tzinfo=UTC) if valor.tzinfo is None else valor.astimezone(UTC)


def inicio_janela(instante: datetime, intervalo_seg: int) -> datetime:
    decorridos = int((como_utc(instante) - _EPOCA).total_seconds())
    return _EPOCA + timedelta(seconds=decorridos - decorridos % intervalo_seg)


def segundos_ate_proxima_janela(agora: datetime, intervalo_seg: int) -> float:
    proxima = inicio_janela(agora, intervalo_seg) + timedelta(seconds=intervalo_seg)
    return max(1.0, (proxima - como_utc(agora)).total_seconds() + 1.0)


def _janela(db: Session, inicio: datetime) -> FaqSaudeColeta:
    janela = db.execute(
        select(FaqSaudeColeta).where(FaqSaudeColeta.inicio_janela == inicio)
    ).scalar_one_or_none()
    if janela is None:
        janela = FaqSaudeColeta(inicio_janela=inicio)
        db.add(janela)
    return janela


def contabilizar(
    db: Session,
    agora: datetime,
    config: ConfiguracaoFaqMonitoramento,
    *,
    aceitos: int = 0,
    rejeitados: Mapping[str, int] | None = None,
    duplicados: int = 0,
    descartes_cliente: int = 0,
    falhas_persistencia: int = 0,
    heartbeat: bool = False,
) -> None:
    """Soma os contadores na janela corrente (cria a janela se preciso)."""
    inicio = inicio_janela(agora, config.intervalo_heartbeat_seg)
    for tentativa in range(2):
        try:
            janela = _janela(db, inicio)
            janela.eventos_aceitos = (janela.eventos_aceitos or 0) + aceitos
            janela.eventos_duplicados = (janela.eventos_duplicados or 0) + duplicados
            janela.descartes_cliente = (
                janela.descartes_cliente or 0
            ) + descartes_cliente
            janela.falhas_persistencia = (
                janela.falhas_persistencia or 0
            ) + falhas_persistencia
            if rejeitados:
                atual = janela.rejeitados
                for motivo, total in rejeitados.items():
                    atual[motivo] = atual.get(motivo, 0) + total
                janela.eventos_rejeitados_json = json.dumps(atual, sort_keys=True)
            if heartbeat:
                janela.heartbeat_em = agora
            db.commit()
            return
        except IntegrityError:
            # Outro processo criou a mesma janela ao mesmo tempo: soma nela.
            db.rollback()
            if tentativa:
                raise


def registrar_heartbeat(
    db: Session, agora: datetime, config: ConfiguracaoFaqMonitoramento
) -> None:
    contabilizar(db, agora, config, heartbeat=True)


def _status(janela: FaqSaudeColeta | None) -> str:
    if janela is None:
        return STATUS_SEM_SINAL
    if (
        janela.falhas_persistencia
        or janela.total_rejeitados
        or janela.descartes_cliente
    ):
        return STATUS_FALHA_COLETA
    if janela.eventos_aceitos:
        return STATUS_COLETADO
    if janela.heartbeat_em is not None:
        return STATUS_SEM_EVENTOS
    return STATUS_SEM_SINAL


def status_coleta(
    db: Session,
    inicio: datetime,
    fim: datetime,
    config: ConfiguracaoFaqMonitoramento,
) -> list[dict]:
    """Uma entrada por janela de [inicio, fim), da mais antiga para a mais nova."""
    intervalo = config.intervalo_heartbeat_seg
    primeira = inicio_janela(inicio, intervalo)
    fim = como_utc(fim)
    if fim <= como_utc(inicio):
        raise PeriodoInvalido()
    total = int((fim - primeira).total_seconds() // intervalo) + 1
    if total > MAX_JANELAS_CONSULTA:
        raise PeriodoInvalido()

    registros = {
        como_utc(j.inicio_janela): j
        for j in db.execute(
            select(FaqSaudeColeta).where(
                FaqSaudeColeta.inicio_janela >= primeira,
                FaqSaudeColeta.inicio_janela < fim,
            )
        ).scalars()
    }
    janelas = []
    atual = primeira
    while atual < fim:
        janela = registros.get(atual)
        janelas.append(
            {
                "inicio": atual.isoformat(),
                "fim": (atual + timedelta(seconds=intervalo)).isoformat(),
                "status": STATUS_DESABILITADO
                if not config.habilitado
                else _status(janela),
                "eventos_aceitos": janela.eventos_aceitos if janela else 0,
                "eventos_rejeitados": janela.rejeitados if janela else {},
                "eventos_duplicados": janela.eventos_duplicados if janela else 0,
                "falhas_persistencia": janela.falhas_persistencia if janela else 0,
                "descartes_cliente": janela.descartes_cliente if janela else 0,
                "heartbeat_em": como_utc(janela.heartbeat_em).isoformat()
                if janela and janela.heartbeat_em
                else None,
            }
        )
        atual += timedelta(seconds=intervalo)
    return janelas
