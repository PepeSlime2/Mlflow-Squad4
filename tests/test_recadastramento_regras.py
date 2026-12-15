"""Testes das regras de recadastramento de perfil (E07.026)."""

import pytest

from recadastramento.palavras_chave import VERSAO_REGRAS
from recadastramento.regras import (
    PERFIL_VISITANTE,
    PERFIS_DESTINO,
    PERFIS_VALIDOS,
    REGRA_ATIVA,
    ConfiguracaoRecadastro,
    classificar,
    transicao_permitida,
)


def _perguntas_do_perfil(perguntas_por_perfil, perfil: str) -> list[str]:
    """Perguntas do perfil completadas com perguntas neutras até chegar a 3."""
    proprias = perguntas_por_perfil[perfil]
    faltam = max(0, 3 - len(proprias))
    return proprias + perguntas_por_perfil["neutras"][:faltam]


# ── CRITÉRIO 3: campos que podem ser incluídos ou atualizados ──


def test_nenhum_perfil_pode_ir_para_visitante() -> None:
    for origem in PERFIS_VALIDOS:
        assert transicao_permitida(origem, PERFIL_VISITANTE) is False


def test_visitante_pode_ir_para_qualquer_perfil(perguntas_por_perfil) -> None:
    for perfil in PERFIS_DESTINO:
        assert transicao_permitida(PERFIL_VISITANTE, perfil) is True
        resultado = classificar(
            _perguntas_do_perfil(perguntas_por_perfil, perfil), PERFIL_VISITANTE
        )
        assert (resultado.status, resultado.perfil_sugerido) == ("SUGERIDO", perfil)


def test_perfil_pode_ir_para_outro_perfil(perguntas_por_perfil) -> None:
    resultado = classificar(perguntas_por_perfil["tecnico"], "produtor_rural")

    assert (resultado.status, resultado.perfil_sugerido) == ("SUGERIDO", "tecnico")


def test_nunca_sugere_visitante_mesmo_sem_termos(perguntas_por_perfil) -> None:
    for origem in PERFIS_DESTINO:
        resultado = classificar(perguntas_por_perfil["neutras"], origem)
        assert resultado.perfil_sugerido is None
        assert resultado.status != "SUGERIDO"


def test_perfil_atual_desconhecido_e_rejeitado(perguntas_por_perfil) -> None:
    with pytest.raises(ValueError):
        classificar(perguntas_por_perfil["tecnico"], "administrador")


# ── CRITÉRIO 4: apenas as regras de atualização aprovadas ──


def test_sugere_perfil_predominante_pelas_palavras_chave(perguntas_por_perfil) -> None:
    perguntas = (
        perguntas_por_perfil["produtor_rural"] + perguntas_por_perfil["tecnico"][:1]
    )

    resultado = classificar(perguntas, PERFIL_VISITANTE)

    assert resultado.status == "SUGERIDO"
    assert resultado.perfil_sugerido == "produtor_rural"
    assert resultado.pontuacao == {"produtor_rural": 4, "tecnico": 1}
    assert set(resultado.termos["produtor_rural"]) == {
        "meu pomar",
        "minha propriedade",
        "minha lavoura",
        "meu talhão",
    }
    assert resultado.regra == REGRA_ATIVA
    assert resultado.versao_regras == VERSAO_REGRAS
    assert resultado.perguntas_analisadas == 5


def test_termos_ignoram_acentos_maiusculas_e_aceitam_plural() -> None:
    perguntas = [
        "NO MEU POMAR as folhas estão amarelas, o que fazer?",
        "No meu talhao de lima ácida, qual a dose de N?",
        "Li dois artigos sobre calagem; e no meu sitio, o que muda?",
    ]

    resultado = classificar(perguntas, PERFIL_VISITANTE)

    assert resultado.pontuacao == {"produtor_rural": 3, "pesquisador_universitario": 1}
    assert resultado.perfil_sugerido == "produtor_rural"


def test_termo_dentro_de_outra_palavra_nao_conta() -> None:
    perguntas = [
        "Qual a síntese das recomendações de calagem para citros?",
        "Existe protese... digo, proteção foliar contra cancro cítrico?",
        "Qual a dose anual de boro para laranjeira?",
    ]

    resultado = classificar(perguntas, PERFIL_VISITANTE)

    assert resultado.pontuacao == {}
    assert resultado.status == "DADOS_INSUFICIENTES"


def test_janela_considera_somente_as_ultimas_perguntas(perguntas_por_perfil) -> None:
    config = ConfiguracaoRecadastro(max_perguntas=4)
    perguntas = perguntas_por_perfil["tecnico"] + perguntas_por_perfil["produtor_rural"]

    resultado = classificar(perguntas, PERFIL_VISITANTE, config=config)

    assert resultado.perguntas_analisadas == 4
    assert resultado.perfil_sugerido == "produtor_rural"


def test_limiares_vem_das_variaveis_de_ambiente(
    monkeypatch, perguntas_por_perfil
) -> None:
    monkeypatch.setenv("RECADASTRO_MIN_PERGUNTAS", "5")
    monkeypatch.setenv("RECADASTRO_REVISAO_GESTOR", "true")
    config = ConfiguracaoRecadastro.do_ambiente()

    resultado = classificar(
        perguntas_por_perfil["produtor_rural"], PERFIL_VISITANTE, config=config
    )

    assert config.revisao_gestor is True
    assert resultado.status == "DADOS_INSUFICIENTES"


# ── CRITÉRIO 5: cadastros sem dados suficientes ──


def test_menos_de_tres_perguntas_e_dados_insuficientes(perguntas_por_perfil) -> None:
    resultado = classificar(
        perguntas_por_perfil["produtor_rural"][:2], PERFIL_VISITANTE
    )

    assert resultado.status == "DADOS_INSUFICIENTES"
    assert resultado.perfil_sugerido is None


def test_perguntas_sem_termos_suficientes_sao_dados_insuficientes(
    perguntas_por_perfil,
) -> None:
    perguntas = perguntas_por_perfil["neutras"] + perguntas_por_perfil["tecnico"][:1]

    resultado = classificar(perguntas, PERFIL_VISITANTE)

    assert resultado.status == "DADOS_INSUFICIENTES"
    assert resultado.pontuacao == {"tecnico": 1}
    assert resultado.perfil_sugerido is None


# ── CRITÉRIO 6: conflitos sinalizados ou resolvidos pela regra ──


def test_perfil_divergente_do_atual_e_sinalizado_como_sugestao(
    perguntas_por_perfil,
) -> None:
    resultado = classificar(
        perguntas_por_perfil["pesquisador_universitario"], "empresa"
    )

    assert resultado.status == "SUGERIDO"
    assert (resultado.perfil_atual, resultado.perfil_sugerido) == (
        "empresa",
        "pesquisador_universitario",
    )


def test_empate_entre_perfis_fica_indefinido(perguntas_por_perfil) -> None:
    perguntas = (
        perguntas_por_perfil["produtor_rural"][:2] + perguntas_por_perfil["tecnico"][:2]
    )

    resultado = classificar(perguntas, PERFIL_VISITANTE)

    assert resultado.status == "INDEFINIDO"
    assert resultado.perfil_sugerido is None


def test_lider_abaixo_da_proporcao_minima_fica_indefinido(perguntas_por_perfil) -> None:
    perguntas = (
        perguntas_por_perfil["produtor_rural"][:3]
        + perguntas_por_perfil["tecnico"][:2]
        + perguntas_por_perfil["pesquisador_universitario"][:2]
    )

    resultado = classificar(perguntas, PERFIL_VISITANTE)

    assert resultado.pontuacao == {
        "produtor_rural": 3,
        "tecnico": 2,
        "pesquisador_universitario": 2,
    }
    assert resultado.status == "INDEFINIDO"


def test_perfil_inferido_igual_ao_atual_fica_sem_alteracao(
    perguntas_por_perfil,
) -> None:
    resultado = classificar(perguntas_por_perfil["tecnico"], "tecnico")

    assert resultado.status == "SEM_ALTERACAO"
    assert resultado.perfil_sugerido is None


def test_perfil_recusado_respeita_carencia(perguntas_por_perfil) -> None:
    perguntas = perguntas_por_perfil["produtor_rural"]

    em_carencia = classificar(
        perguntas, PERFIL_VISITANTE, perguntas_desde_recusa={"produtor_rural": 4}
    )
    apos_carencia = classificar(
        perguntas, PERFIL_VISITANTE, perguntas_desde_recusa={"produtor_rural": 10}
    )

    assert (em_carencia.status, em_carencia.perfil_sugerido) == ("EM_CARENCIA", None)
    assert (apos_carencia.status, apos_carencia.perfil_sugerido) == (
        "SUGERIDO",
        "produtor_rural",
    )
