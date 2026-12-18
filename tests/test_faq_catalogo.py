"""Catálogo de eventos do monitoramento do FAQ (E07.027, critério 1)."""

from faq.catalogo import (
    CAMPOS_COMUNS,
    EVENTOS,
    ORIGEM_BACK,
    ORIGEM_FRONT,
    VERSAO_SCHEMA_ATUAL,
    VERSOES_SCHEMA_ACEITAS,
    campos_do_catalogo,
)


def test_catalogo_define_os_eventos_monitorados_com_origem_e_gatilho() -> None:
    assert set(EVENTOS) == {
        "faq_aberto",
        "faq_lista_servida",
        "faq_lista_falhou_servidor",
        "faq_lista_carregada",
        "faq_lista_falhou",
        "faq_pergunta_selecionada",
        "faq_fechado",
    }
    assert EVENTOS["faq_lista_servida"].origem == ORIGEM_BACK
    assert EVENTOS["faq_lista_falhou_servidor"].origem == ORIGEM_BACK
    assert EVENTOS["faq_aberto"].origem == ORIGEM_FRONT
    for especificacao in EVENTOS.values():
        assert especificacao.gatilho.strip()


def test_catalogo_fixa_campos_tipos_e_obrigatoriedade_de_cada_evento() -> None:
    selecionada = EVENTOS["faq_pergunta_selecionada"].campos
    assert selecionada["pergunta_id"].obrigatorio is True
    assert selecionada["pergunta_id"].tipo == "hash"
    assert selecionada["posicao"].tipo == "inteiro"
    assert selecionada["texto_pergunta"].obrigatorio is False

    fechado = EVENTOS["faq_fechado"].campos
    assert fechado["motivo"].valores == ("fechar", "selecao")
    assert fechado["duracao_ms"].maximo == 3_600_000

    assert EVENTOS["faq_aberto"].campos == {}
    assert set(CAMPOS_COMUNS) == {
        "evento_id",
        "evento",
        "versao_schema",
        "escopo",
        "sessao_faq_id",
        "ocorrido_em",
    }
    assert all(campo.obrigatorio for campo in CAMPOS_COMUNS.values())


def test_catalogo_ja_preve_escopo_global_e_versionamento_do_schema() -> None:
    assert CAMPOS_COMUNS["escopo"].valores == ("usuario", "global")
    assert VERSAO_SCHEMA_ATUAL == 1
    assert VERSOES_SCHEMA_ACEITAS == (1,)


def test_campos_do_catalogo_reune_comuns_e_especificos_sem_dados_pessoais() -> None:
    campos = campos_do_catalogo()

    assert {"evento_id", "pergunta_id", "posicao", "duracao_ms"} <= campos
    assert not campos & {"email", "nome", "token", "ip", "usuario_id", "user_agent"}
