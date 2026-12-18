"""Associação do evento ao usuário conforme a política (critérios 3 e 8)."""

import re

from faq.configuracao import (
    MODO_ANONIMO,
    MODO_ID_INTERNO,
    MODO_PSEUDONIMIZADO,
    ConfiguracaoFaqMonitoramento,
)
from faq.identidade import id_pergunta, normalizar_pergunta, referencia_usuario

USUARIO_ID = "7f1c2b9e-4d3a-4f6b-9a8e-1c2d3e4f5a6b"
SALT_A = "salt-de-teste-com-mais-de-32-caracteres-AAAA"
SALT_B = "salt-de-teste-com-mais-de-32-caracteres-BBBB"
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _config(modo: str, salt: str = SALT_A) -> ConfiguracaoFaqMonitoramento:
    return ConfiguracaoFaqMonitoramento(modo_id_usuario=modo, salt_id_usuario=salt)


def test_modo_pseudonimizado_grava_hmac_estavel_sem_o_id_interno() -> None:
    ref, modo = referencia_usuario(USUARIO_ID, _config(MODO_PSEUDONIMIZADO))
    de_novo, _ = referencia_usuario(USUARIO_ID, _config(MODO_PSEUDONIMIZADO))
    outro_salt, _ = referencia_usuario(USUARIO_ID, _config(MODO_PSEUDONIMIZADO, SALT_B))

    assert modo == MODO_PSEUDONIMIZADO
    assert HEX64.match(ref)
    assert ref == de_novo
    assert ref != outro_salt
    assert USUARIO_ID not in ref


def test_modo_id_interno_grava_o_id_do_cadastro() -> None:
    assert referencia_usuario(USUARIO_ID, _config(MODO_ID_INTERNO)) == (
        USUARIO_ID,
        MODO_ID_INTERNO,
    )


def test_modo_anonimo_nao_associa_o_evento_a_ninguem() -> None:
    assert referencia_usuario(USUARIO_ID, _config(MODO_ANONIMO)) == (None, MODO_ANONIMO)


def test_pseudonimizado_sem_salt_nunca_cai_para_o_id_interno() -> None:
    ref, modo = referencia_usuario(USUARIO_ID, _config(MODO_PSEUDONIMIZADO, salt=""))

    assert (ref, modo) == (None, MODO_ANONIMO)


def test_id_da_pergunta_ignora_caixa_acentos_e_espacos() -> None:
    config = _config(MODO_PSEUDONIMIZADO)
    a = id_pergunta(
        "Qual a meta de saturação por bases recomendada na calagem para citros?", config
    )
    b = id_pergunta(
        "  qual a META de saturacao por bases   recomendada na calagem para citros? ",
        config,
    )
    c = id_pergunta("Qual é a faixa adequada de fósforo foliar em citros?", config)

    assert HEX64.match(a)
    assert a == b
    assert a != c
    assert normalizar_pergunta("Fósforo  FOLIAR ") == "fosforo foliar"


def test_id_da_pergunta_depende_do_salt_e_nao_e_um_hash_simples_do_texto() -> None:
    import hashlib

    texto = "Qual é a faixa adequada de fósforo foliar em citros?"
    com_a = id_pergunta(texto, _config(MODO_PSEUDONIMIZADO, SALT_A))
    com_b = id_pergunta(texto, _config(MODO_PSEUDONIMIZADO, SALT_B))
    sem_salt = id_pergunta(texto, _config(MODO_ANONIMO, salt=""))

    assert com_a != com_b
    simples = hashlib.sha256(normalizar_pergunta(texto).encode()).hexdigest()
    assert simples not in (com_a, com_b, sem_salt)
    assert sem_salt == id_pergunta(texto, _config(MODO_ANONIMO, salt=""))
