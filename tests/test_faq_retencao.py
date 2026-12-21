"""Retenção efetiva e rotinas de heartbeat do monitoramento do FAQ (critérios 5, 6, 8)."""

import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from faq.catalogo import VERSAO_SCHEMA_ATUAL
from faq.modelos import FaqEvento, FaqSaudeColeta
from faq.retencao import criar_ciclo_de_vida, executar_ciclo, expurgar
from faq.saude import inicio_janela

AGORA = datetime(2026, 12, 18, 15, 0, tzinfo=UTC)


def _semear_evento(db, recebido_em: datetime) -> None:
    db.add(
        FaqEvento(
            evento_id=str(uuid.uuid4()),
            evento="faq_aberto",
            versao_schema=VERSAO_SCHEMA_ATUAL,
            escopo="usuario",
            origem="front",
            sessao_faq_id=str(uuid.uuid4()),
            usuario_ref=None,
            modo_id_usuario="anonimo",
            ocorrido_em=recebido_em,
            recebido_em=recebido_em,
        )
    )
    db.add(FaqSaudeColeta(inicio_janela=recebido_em, heartbeat_em=recebido_em))
    db.commit()


def _idades(db) -> list[int]:
    db.expire_all()
    datas = db.execute(select(FaqEvento.recebido_em)).scalars()
    return sorted(
        (AGORA.replace(tzinfo=None) - d.replace(tzinfo=None)).days for d in datas
    )


@pytest.mark.parametrize(
    ("dias", "restantes"),
    [(90, [1, 29, 30, 89]), (30, [1, 29]), (365, [1, 29, 30, 89, 91])],
)
def test_expurgo_apaga_eventos_e_janelas_fora_da_retencao_configurada(
    sessao_recadastro, dias, restantes
) -> None:
    import faq.modelos  # noqa: F401

    for idade in (1, 29, 30, 89, 91, 400):
        _semear_evento(sessao_recadastro, AGORA - timedelta(days=idade, hours=1))

    removidos = expurgar(sessao_recadastro, AGORA, dias)

    assert _idades(sessao_recadastro) == restantes
    assert removidos == {"eventos": 6 - len(restantes), "janelas": 6 - len(restantes)}


def test_ciclo_registra_heartbeat_e_aplica_a_retencao(
    engine_recadastro, sessao_recadastro, config_faq
) -> None:
    import faq.modelos  # noqa: F401

    _semear_evento(sessao_recadastro, AGORA - timedelta(days=120))
    _semear_evento(sessao_recadastro, AGORA - timedelta(days=2))
    fabrica = sessionmaker(bind=engine_recadastro, autoflush=False, future=True)

    executar_ciclo(fabrica, config_faq["atual"], AGORA, expurgar_agora=True)

    sessao_recadastro.expire_all()
    janelas = list(sessao_recadastro.execute(select(FaqSaudeColeta)).scalars())
    atual = inicio_janela(AGORA, config_faq["atual"].intervalo_heartbeat_seg)
    assert atual.replace(tzinfo=None) in [
        j.inicio_janela.replace(tzinfo=None) for j in janelas
    ]
    assert _idades(sessao_recadastro) == [2]


def test_ciclo_com_monitoramento_desligado_nao_registra_heartbeat_mas_expurga(
    engine_recadastro, sessao_recadastro, config_faq
) -> None:
    import faq.modelos  # noqa: F401

    _semear_evento(sessao_recadastro, AGORA - timedelta(days=120))
    fabrica = sessionmaker(bind=engine_recadastro, autoflush=False, future=True)

    executar_ciclo(
        fabrica,
        replace(config_faq["atual"], habilitado=False),
        AGORA,
        expurgar_agora=True,
    )

    sessao_recadastro.expire_all()
    assert list(sessao_recadastro.execute(select(FaqSaudeColeta)).scalars()) == []
    assert _idades(sessao_recadastro) == []


def test_subida_da_api_roda_o_primeiro_ciclo_e_encerra_a_rotina(
    engine_recadastro, sessao_recadastro, config_faq
) -> None:
    import database
    import faq.modelos  # noqa: F401

    database.Base.metadata.create_all(bind=engine_recadastro)
    _semear_evento(sessao_recadastro, datetime.now(UTC) - timedelta(days=200))
    fabrica = sessionmaker(bind=engine_recadastro, autoflush=False, future=True)
    app = FastAPI(lifespan=criar_ciclo_de_vida(fabrica, lambda: config_faq["atual"]))

    with TestClient(app):
        sessao_recadastro.expire_all()
        janelas = list(sessao_recadastro.execute(select(FaqSaudeColeta)).scalars())
        assert len(janelas) == 1
        assert janelas[0].heartbeat_em is not None
        assert _idades(sessao_recadastro) == []
