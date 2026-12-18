"""Configurações do monitoramento do FAQ: padrões aprovados e fallbacks seguros."""

import pytest

import auth
from faq.catalogo import campos_do_catalogo
from faq.configuracao import (
    MODO_ANONIMO,
    MODO_ID_INTERNO,
    MODO_PSEUDONIMIZADO,
    ORIGEM_SALT_JWT,
    ORIGEM_SALT_NENHUMA,
    ORIGEM_SALT_PROPRIA,
    ConfiguracaoFaqMonitoramento,
)
from faq.identidade import referencia_usuario

SALT_VALIDO = "salt-de-teste-com-mais-de-32-caracteres-0001"
JWT_FORTE = "chave-jwt-de-teste-forte-com-mais-de-32-caracteres-01"
OUTRO_JWT_FORTE = "outra-chave-jwt-de-teste-forte-com-mais-de-32-chars"


def test_sem_variaveis_vale_a_politica_aprovada() -> None:
    config = ConfiguracaoFaqMonitoramento.do_ambiente(
        {"FAQ_MONITORAMENTO_SALT_ID_USUARIO": SALT_VALIDO}
    )

    assert config.habilitado is True
    assert config.modo_id_usuario == MODO_PSEUDONIMIZADO
    assert config.retencao_dias == 90
    assert config.permissoes_autorizadas == ("faq:monitorar",)
    assert config.guardar_texto_pergunta is False
    assert config.campos_permitidos == campos_do_catalogo()
    assert config.intervalo_heartbeat_seg == 300
    assert config.avisos == ()


def test_valores_validos_sao_aplicados() -> None:
    config = ConfiguracaoFaqMonitoramento.do_ambiente(
        {
            "FAQ_MONITORAMENTO_HABILITADO": "false",
            "FAQ_MONITORAMENTO_MODO_ID_USUARIO": "id_interno",
            "FAQ_MONITORAMENTO_RETENCAO_DIAS": "30",
            "FAQ_MONITORAMENTO_PERMISSOES_AUTORIZADAS": "faq:monitorar, recadastro:consultar",
            "FAQ_MONITORAMENTO_GUARDAR_TEXTO_PERGUNTA": "true",
            "FAQ_MONITORAMENTO_INTERVALO_HEARTBEAT_SEG": "60",
            "FAQ_MONITORAMENTO_SALT_ID_USUARIO": SALT_VALIDO,
        }
    )

    assert config.habilitado is False
    assert config.modo_id_usuario == MODO_ID_INTERNO
    assert config.retencao_dias == 30
    assert config.permissoes_autorizadas == ("faq:monitorar", "recadastro:consultar")
    assert config.guardar_texto_pergunta is True
    assert config.intervalo_heartbeat_seg == 60
    assert config.avisos == ()


def test_valores_invalidos_caem_no_fallback_mais_restritivo_com_aviso() -> None:
    config = ConfiguracaoFaqMonitoramento.do_ambiente(
        {
            "FAQ_MONITORAMENTO_HABILITADO": "talvez",
            "FAQ_MONITORAMENTO_MODO_ID_USUARIO": "email",
            "FAQ_MONITORAMENTO_RETENCAO_DIAS": "noventa",
            "FAQ_MONITORAMENTO_PERMISSOES_AUTORIZADAS": "admin, ;drop",
            "FAQ_MONITORAMENTO_GUARDAR_TEXTO_PERGUNTA": "sim por favor",
            "FAQ_MONITORAMENTO_INTERVALO_HEARTBEAT_SEG": "5",
            "FAQ_MONITORAMENTO_SALT_ID_USUARIO": SALT_VALIDO,
        }
    )

    assert config.habilitado is False
    assert config.modo_id_usuario == MODO_ANONIMO
    assert config.retencao_dias == 90
    assert config.permissoes_autorizadas == ("faq:monitorar",)
    assert config.guardar_texto_pergunta is False
    assert config.intervalo_heartbeat_seg == 300
    assert len(config.avisos) == 6
    assert all(aviso.startswith("FAQ_MONITORAMENTO_") for aviso in config.avisos)


def test_retencao_acima_do_teto_e_limitada_a_365_dias() -> None:
    config = ConfiguracaoFaqMonitoramento.do_ambiente(
        {
            "FAQ_MONITORAMENTO_RETENCAO_DIAS": "1000",
            "FAQ_MONITORAMENTO_SALT_ID_USUARIO": SALT_VALIDO,
        }
    )

    assert config.retencao_dias == 365
    assert len(config.avisos) == 1


def test_pseudonimizacao_sem_salt_vira_anonimo_e_salt_nao_aparece_no_repr() -> None:
    sem_salt = ConfiguracaoFaqMonitoramento.do_ambiente({})
    salt_curto = ConfiguracaoFaqMonitoramento.do_ambiente(
        {"FAQ_MONITORAMENTO_SALT_ID_USUARIO": "curto"}
    )
    com_salt = ConfiguracaoFaqMonitoramento.do_ambiente(
        {"FAQ_MONITORAMENTO_SALT_ID_USUARIO": SALT_VALIDO}
    )

    assert sem_salt.modo_id_usuario == MODO_ANONIMO
    assert salt_curto.modo_id_usuario == MODO_ANONIMO
    assert any("SALT" in aviso for aviso in sem_salt.avisos)
    assert SALT_VALIDO not in repr(com_salt)
    assert SALT_VALIDO not in " ".join(com_salt.avisos)


def test_allowlist_de_campos_aceita_so_campos_do_catalogo_e_mantem_obrigatorios() -> (
    None
):
    config = ConfiguracaoFaqMonitoramento.do_ambiente(
        {
            "FAQ_MONITORAMENTO_CAMPOS_PERMITIDOS": "posicao, email, duracao_ms",
            "FAQ_MONITORAMENTO_SALT_ID_USUARIO": SALT_VALIDO,
        }
    )

    assert "posicao" in config.campos_permitidos
    assert "duracao_ms" in config.campos_permitidos
    assert "email" not in config.campos_permitidos
    assert "texto_pergunta" not in config.campos_permitidos
    assert "motivo" not in config.campos_permitidos
    assert {"evento_id", "evento", "pergunta_id", "quantidade_itens"} <= (
        config.campos_permitidos
    )
    assert any("email" in aviso for aviso in config.avisos)


# ── CHAVE DERIVADA DA JWT_SECRET_KEY ──


def test_sem_salt_proprio_a_chave_e_derivada_da_jwt_secret_key() -> None:
    config = ConfiguracaoFaqMonitoramento.do_ambiente({"JWT_SECRET_KEY": JWT_FORTE})

    assert config.modo_id_usuario == MODO_PSEUDONIMIZADO
    assert config.origem_salt == ORIGEM_SALT_JWT
    assert config.avisos == ()
    # a chave do FAQ é derivada, nunca a própria chave do login
    assert config.salt_id_usuario != JWT_FORTE
    assert JWT_FORTE not in config.salt_id_usuario
    assert JWT_FORTE not in repr(config)


def test_chave_derivada_e_estavel_e_muda_com_a_jwt_secret_key() -> None:
    a = ConfiguracaoFaqMonitoramento.do_ambiente({"JWT_SECRET_KEY": JWT_FORTE})
    a_de_novo = ConfiguracaoFaqMonitoramento.do_ambiente({"JWT_SECRET_KEY": JWT_FORTE})
    b = ConfiguracaoFaqMonitoramento.do_ambiente({"JWT_SECRET_KEY": OUTRO_JWT_FORTE})

    assert referencia_usuario("42", a) == referencia_usuario("42", a_de_novo)
    assert referencia_usuario("42", a)[0] != referencia_usuario("42", b)[0]


def test_salt_proprio_do_faq_prevalece_sobre_a_jwt_secret_key() -> None:
    config = ConfiguracaoFaqMonitoramento.do_ambiente(
        {"JWT_SECRET_KEY": JWT_FORTE, "FAQ_MONITORAMENTO_SALT_ID_USUARIO": SALT_VALIDO}
    )

    assert config.origem_salt == ORIGEM_SALT_PROPRIA
    assert config.salt_id_usuario == SALT_VALIDO


def test_salt_proprio_curto_nao_cai_para_a_jwt_e_vira_anonimo() -> None:
    config = ConfiguracaoFaqMonitoramento.do_ambiente(
        {"JWT_SECRET_KEY": JWT_FORTE, "FAQ_MONITORAMENTO_SALT_ID_USUARIO": "curto"}
    )

    assert config.modo_id_usuario == MODO_ANONIMO
    assert config.origem_salt == ORIGEM_SALT_NENHUMA
    assert any("SALT" in aviso for aviso in config.avisos)


@pytest.mark.parametrize(
    "jwt", ["", "curta", auth.JWT_SECRET_KEY_PADRAO], ids=["vazia", "curta", "padrao"]
)
def test_jwt_secret_key_ausente_fraca_ou_padrao_publico_vira_anonimo(jwt: str) -> None:
    config = ConfiguracaoFaqMonitoramento.do_ambiente({"JWT_SECRET_KEY": jwt})

    assert config.modo_id_usuario == MODO_ANONIMO
    assert config.origem_salt == ORIGEM_SALT_NENHUMA
    assert config.salt_id_usuario == ""
    assert any("JWT_SECRET_KEY" in aviso for aviso in config.avisos)


def test_ambiente_real_usa_a_mesma_jwt_secret_key_do_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FAQ_MONITORAMENTO_SALT_ID_USUARIO", raising=False)
    monkeypatch.setattr(auth, "JWT_SECRET_KEY", JWT_FORTE)

    real = ConfiguracaoFaqMonitoramento.do_ambiente()
    esperado = ConfiguracaoFaqMonitoramento.do_ambiente({"JWT_SECRET_KEY": JWT_FORTE})

    assert real.origem_salt == ORIGEM_SALT_JWT
    assert real.salt_id_usuario == esperado.salt_id_usuario
