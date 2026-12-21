"""Scripts operacionais do monitoramento do FAQ (critérios 7 e 8)."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from faq.configuracao import carregar_configuracao


@pytest.fixture
def fabrica(engine_recadastro):
    import database
    import faq.modelos  # noqa: F401
    import recadastramento.modelos  # noqa: F401

    database.Base.metadata.create_all(bind=engine_recadastro)
    return sessionmaker(bind=engine_recadastro, autoflush=False, future=True)


@pytest.fixture
def ambiente(monkeypatch):
    """A configuração é lida uma vez por processo: limpa o cache em volta do teste."""
    carregar_configuracao.cache_clear()
    yield monkeypatch
    carregar_configuracao.cache_clear()


def test_cli_de_expurgo_usa_a_retencao_da_configuracao(fabrica, ambiente) -> None:
    from faq.expurgar import main
    from faq.modelos import FaqEvento

    ambiente.setenv("FAQ_MONITORAMENTO_RETENCAO_DIAS", "30")
    agora = datetime.now(UTC)
    with fabrica() as db:
        for idade in (10, 45):
            quando = agora - timedelta(days=idade)
            db.add(
                FaqEvento(
                    evento_id=str(uuid.uuid4()),
                    evento="faq_aberto",
                    versao_schema=1,
                    escopo="usuario",
                    origem="front",
                    sessao_faq_id=str(uuid.uuid4()),
                    modo_id_usuario="anonimo",
                    ocorrido_em=quando,
                    recebido_em=quando,
                )
            )
        db.commit()

    assert main(fabrica) == 0

    with fabrica() as db:
        assert len(list(db.execute(select(FaqEvento)).scalars())) == 1


def test_cli_concede_e_revoga_a_permissao_de_monitoramento(fabrica, capsys) -> None:
    from database import Usuario
    from faq.conceder_permissao import main
    from recadastramento.permissoes import permissoes_do_usuario

    with fabrica() as db:
        gestora = Usuario(
            nome="Beatriz Gestora", email="beatriz.gestora@exemplo.com", senha_hash="x"
        )
        db.add(gestora)
        db.commit()
        gestora_id = gestora.id

    assert main(["Beatriz.Gestora@exemplo.com"], fabrica) == 0
    with fabrica() as db:
        assert permissoes_do_usuario(db, gestora_id) == {"faq:monitorar"}

    assert main(["beatriz.gestora@exemplo.com", "--revogar"], fabrica) == 0
    with fabrica() as db:
        assert permissoes_do_usuario(db, gestora_id) == frozenset()

    assert main(["ninguem@exemplo.com"], fabrica) == 1
    saida = capsys.readouterr().out
    assert "ninguem@exemplo.com" not in saida
    assert "[FAQ] Permissao faq:monitorar concedida." in saida
