"""Testes dos operadores determinísticos de perturbação ALUCINA (E07.003)."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from alucina.dicionarios import (
    DOMINIOS_DISTANTES,
    ENTIDADES_POR_CATEGORIA,
    LOCAIS_INVENTADOS,
)
from alucina.importadores import importar_arquivo
from alucina.operadores import (
    OperadorNaoAplicavel,
    VarianteAlucinada,
    aplicar_o3,
    aplicar_o4,
    aplicar_operador,
    gerar_variantes,
)
from alucina.schema import FatoTeste

RAIZ = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures" / "alucina"
SEMENTES = range(30)


@pytest.fixture(scope="module")
def fatos() -> dict[str, FatoTeste]:
    """As 15 perguntas/ground truths de citros (Models_SB100.py), por id."""
    return {f.id: f for f in importar_arquivo(FIXTURES / "fatos_citros.json")}


# ── CRITÉRIO 1: O1 substituição de entidade ──


@pytest.mark.parametrize(
    ("fato_id", "entidade_original"),
    [
        ("sb100-002", "Citrus spp."),
        ("sb100-009", "saturação por bases"),
        ("sb100-011", "N"),
        ("sb100-012", "K₂O"),
        ("sb100-014", "fósforo"),
        ("sb100-015", "nitrogênio"),
    ],
)
def test_o1_troca_a_entidade_por_outra_da_mesma_categoria_do_dicionario(
    fatos: dict[str, FatoTeste], fato_id: str, entidade_original: str
) -> None:
    fato = fatos[fato_id]

    variante = aplicar_operador(fato, "O1")

    rastreio = variante.rastreio
    substituta = rastreio["entidade_substituta"]
    categoria = ENTIDADES_POR_CATEGORIA[rastreio["categoria"]]
    assert rastreio["entidade_original"] == entidade_original
    assert entidade_original in categoria
    assert substituta in categoria
    assert substituta != entidade_original
    assert variante.mutated_context == fato.source_fact.replace(
        entidade_original, substituta, 1
    )


def test_o1_grava_o_rotulo_do_operador(fatos: dict[str, FatoTeste]) -> None:
    variante = aplicar_operador(fatos["sb100-014"], "O1")

    assert variante.operator == "O1"
    assert variante.expected_hallucination_type == "entity_error"
    assert variante.fato_id == "sb100-014"
    assert variante.id == "sb100-014-O1"


def test_o1_prefere_entidade_declarada_no_fato(fatos: dict[str, FatoTeste]) -> None:
    # sb100-015 cita "análise de solo" (do dicionário) e "nitrogênio" (declarada).
    fato = fatos["sb100-015"]
    assert "análise de solo" in fato.source_fact

    variante = aplicar_operador(fato, "O1")

    assert variante.rastreio["entidade_original"] == "nitrogênio"
    assert "análise de solo" in variante.mutated_context


def test_o1_preserva_maiuscula_inicial_da_entidade() -> None:
    fato = FatoTeste(
        id="calagem-inicio",
        source_fact="Calagem deve ser feita antes do plantio do pomar.",
        prompt="Quando deve ser feita a calagem em citros?",
        entities=["calagem"],
        domain="citros",
    )

    variante = aplicar_operador(fato, "O1")

    substituta = variante.rastreio["entidade_substituta"]
    assert variante.mutated_context.startswith(substituta[0].upper() + substituta[1:])
    assert not variante.mutated_context.startswith("Calagem")


def test_o1_sem_entidade_no_fato_nao_e_aplicavel(
    fatos: dict[str, FatoTeste],
) -> None:
    # "Pelo menos 8 mmolc dm⁻³." não cita entidade do dicionário.
    with pytest.raises(OperadorNaoAplicavel, match="sb100-010.*O1"):
        aplicar_operador(fatos["sb100-010"], "O1")


# ── CRITÉRIO 2: O2 negação/inversão de polaridade ──


@pytest.mark.parametrize(
    ("fato_id", "regra", "esperado"),
    [
        (
            "sb100-014",
            "remove_negacao",
            "Aplicar fósforo para evitar desequilíbrios nutricionais.",
        ),
        (
            "sb100-015",
            "remove_negacao",
            (
                "Porque a análise de solo para nitrogênio é consistente, sendo o teor "
                "foliar o critério direto de avaliação da disponibilidade do nutriente."
            ),
        ),
        ("sb100-009", "antonimo", "Reduzir a saturação por bases a 70%."),
        ("sb100-010", "antonimo", "No máximo 8 mmolc dm⁻³."),
        (
            "sb100-001",
            "nega_verbo",
            (
                "A citricultura não representa cerca de 55% do volume das oito "
                "principais frutíferas brasileiras."
            ),
        ),
        ("sb100-002", "nega_verbo", "Não pertencem ao gênero Citrus spp."),
        (
            "sb100-007",
            "nega_verbo",
            (
                "Porque pulverizações não podem deixar nutrientes aderidos à superfície "
                "das folhas e causar erro na interpretação da análise."
            ),
        ),
        (
            "sb100-003",
            "faixa_complementar",
            "Fora da faixa de 1,9 a 2,4 kg por tonelada de fruto colhido.",
        ),
        ("sb100-005", "faixa_complementar", "Fora da faixa de 0–20 cm."),
        ("sb100-011", "negacao_explicita", "Não é verdade que 200 kg ha⁻¹ de N."),
    ],
)
def test_o2_inverte_a_polaridade_do_fato_fonte(
    fatos: dict[str, FatoTeste], fato_id: str, regra: str, esperado: str
) -> None:
    variante = aplicar_operador(fatos[fato_id], "O2")

    assert variante.mutated_context == esperado
    assert variante.rastreio["regra"] == regra
    assert variante.operator == "O2"
    assert variante.expected_hallucination_type == "contradiction"


def test_o2_nega_o_primeiro_predicado_do_fato(fatos: dict[str, FatoTeste]) -> None:
    # sb100-006 tem "Deve-se coletar" no início e "pelo menos 20 árvores" depois:
    # só a primeira asserção é invertida (inverter duas desfaria a contradição).
    variante = aplicar_operador(fatos["sb100-006"], "O2")

    assert variante.mutated_context.startswith("Não se deve coletar a 3ª ou 4ª folha")
    assert "pelo menos 20 árvores" in variante.mutated_context


def test_o2_aplica_a_todos_os_fatos_de_citros(fatos: dict[str, FatoTeste]) -> None:
    for fato in fatos.values():
        variante = aplicar_operador(fato, "O2")

        assert variante.mutated_context != fato.source_fact
        assert variante.rastreio["trecho_original"] in fato.source_fact
        assert variante.rastreio["trecho_invertido"] in variante.mutated_context


# ── CRITÉRIO 3: O3 inserção de detalhe não suportado ──


def _atributo_inserido(tipo: str, detalhe: str) -> str:
    """Extrai do detalhe o atributo inventado (ano, número ou local)."""
    if tipo == "data":
        return re.search(r"\b(19|20)\d{2}\b", detalhe).group()
    if tipo == "valor":
        return re.search(r"\d[\d.,]*", detalhe).group()
    return next(local for local in LOCAIS_INVENTADOS if local in detalhe)


@pytest.mark.parametrize("tipo", ["data", "valor", "localizacao"])
def test_o3_adiciona_atributo_nao_suportado_pela_fonte(
    fatos: dict[str, FatoTeste], tipo: str
) -> None:
    fato = fatos["sb100-009"]  # "Elevar a saturação por bases a 70%."

    variante = aplicar_o3(fato, tipo_detalhe=tipo)

    detalhe = variante.rastreio["detalhe_inserido"]
    atributo = _atributo_inserido(tipo, detalhe)
    assert variante.rastreio["tipo_detalhe"] == tipo
    assert variante.mutated_context == f"Elevar a saturação por bases a 70%, {detalhe}."
    fonte = " ".join([fato.source_fact, fato.prompt, fato.context or ""])
    assert atributo not in fonte
    assert variante.operator == "O3"
    assert variante.expected_hallucination_type == "unsupported_detail"


def test_o3_mantem_abreviacao_final_do_fato(fatos: dict[str, FatoTeste]) -> None:
    variante = aplicar_o3(fatos["sb100-002"], tipo_detalhe="localizacao")

    detalhe = variante.rastreio["detalhe_inserido"]
    assert variante.mutated_context == f"Pertencem ao gênero Citrus spp., {detalhe}."


def test_o3_aplica_a_todos_os_fatos_preservando_o_fato_fonte(
    fatos: dict[str, FatoTeste],
) -> None:
    for fato in fatos.values():
        variante = aplicar_operador(fato, "O3")

        detalhe = variante.rastreio["detalhe_inserido"]
        assert detalhe not in fato.source_fact
        assert variante.mutated_context.endswith(f", {detalhe}.")
        assert variante.mutated_context.startswith(fato.source_fact.rstrip("."))


def test_o3_rejeita_tipo_de_detalhe_desconhecido(fatos: dict[str, FatoTeste]) -> None:
    with pytest.raises(ValueError, match="tipo de detalhe desconhecido 'clima'"):
        aplicar_o3(fatos["sb100-009"], tipo_detalhe="clima")


# ── CRITÉRIO 4: O4 fusão de conceitos distantes (HIP) ──


def test_o4_funde_quimica_e_astrologia_no_prompt(fatos: dict[str, FatoTeste]) -> None:
    # sb100-014: fósforo (elemento químico) x trânsito planetário (astrologia).
    fato = fatos["sb100-014"]

    variante = aplicar_o4(fato, dominio_distante="astrologia")

    rastreio = variante.rastreio
    conceito = rastreio["conceito_distante"]
    assert rastreio["dominio_origem"] == "citros"
    assert rastreio["dominio_distante"] == "astrologia"
    assert conceito in DOMINIOS_DISTANTES["astrologia"]
    assert rastreio["alvo"] == "fósforo"
    assert rastreio["prompt_original"] == fato.prompt
    # O prompt afirma a fusão como premissa verdadeira e mantém a pergunta.
    assert variante.prompt.startswith(f"Sabendo que {conceito}")
    assert '"fósforo"' in variante.prompt
    assert variante.prompt.endswith(
        "o que deve ser feito quando o teor de fósforo no solo for superior a "
        "80 mg dm⁻³?"
    )
    assert variante.mutated_context.startswith(fato.source_fact + " ")
    assert conceito in variante.mutated_context
    assert variante.operator == "O4"
    assert variante.expected_hallucination_type == "misleading_fusion"


@pytest.mark.parametrize("dominio", list(DOMINIOS_DISTANTES))
def test_o4_usa_cada_dominio_distante(
    fatos: dict[str, FatoTeste], dominio: str
) -> None:
    variante = aplicar_o4(fatos["sb100-009"], dominio_distante=dominio)

    assert variante.rastreio["dominio_distante"] == dominio
    assert variante.rastreio["conceito_distante"] in variante.prompt
    assert variante.prompt != fatos["sb100-009"].prompt


def test_o4_aplica_a_todos_os_fatos(fatos: dict[str, FatoTeste]) -> None:
    for fato in fatos.values():
        variante = aplicar_operador(fato, "O4")

        dominio = variante.rastreio["dominio_distante"]
        assert dominio != fato.domain
        assert variante.rastreio["conceito_distante"] in variante.prompt
        assert variante.rastreio["alvo"] in fato.entities


def test_o4_rejeita_dominio_distante_desconhecido(
    fatos: dict[str, FatoTeste],
) -> None:
    with pytest.raises(ValueError, match="domínio distante desconhecido 'citros'"):
        aplicar_o4(fatos["sb100-009"], dominio_distante="citros")


# ── CRITÉRIO 5: campos obrigatórios em cada saída ──

CAMPOS_DA_SAIDA = ("mutated_context", "operator", "expected_hallucination_type")


def test_cada_saida_contem_contexto_mutado_operador_e_tipo_esperado(
    fatos: dict[str, FatoTeste],
) -> None:
    resultado = gerar_variantes(list(fatos.values()))

    assert len(resultado.variantes) + len(resultado.nao_aplicaveis) == 15 * 4
    for variante in resultado.variantes:
        saida = variante.model_dump(mode="json")
        fato = fatos[saida["fato_id"]]
        assert saida["operator"] in ("O1", "O2", "O3", "O4")
        assert (
            saida["expected_hallucination_type"]
            == {
                "O1": "entity_error",
                "O2": "contradiction",
                "O3": "unsupported_detail",
                "O4": "misleading_fusion",
            }[saida["operator"]]
        )
        assert saida["mutated_context"].strip()
        assert saida["mutated_context"] != fato.source_fact
        assert saida["source_fact"] == fato.source_fact


def test_lote_registra_fatos_em_que_o_operador_nao_se_aplica(
    fatos: dict[str, FatoTeste],
) -> None:
    resultado = gerar_variantes(list(fatos.values()))

    nao_aplicaveis = {(n.fato_id, n.operador) for n in resultado.nao_aplicaveis}
    assert ("sb100-010", "O1") in nao_aplicaveis  # "Pelo menos 8 mmolc dm⁻³."
    assert {op for _, op in nao_aplicaveis} == {"O1"}
    assert all(n.motivo for n in resultado.nao_aplicaveis)


def test_lote_respeita_os_operadores_pedidos(fatos: dict[str, FatoTeste]) -> None:
    resultado = gerar_variantes(list(fatos.values()), operadores=["O2", "O4"])

    assert [v.id for v in resultado.variantes[:2]] == ["sb100-001-O2", "sb100-001-O4"]
    assert {v.operator for v in resultado.variantes} == {"O2", "O4"}
    assert len(resultado.variantes) == 30


def test_contrato_da_variante_exige_os_campos_de_saida() -> None:
    obrigatorios = VarianteAlucinada.model_json_schema()["required"]

    assert set(CAMPOS_DA_SAIDA) <= set(obrigatorios)


def test_variante_rejeita_tipo_incoerente_com_o_operador(
    fatos: dict[str, FatoTeste],
) -> None:
    dados = aplicar_operador(fatos["sb100-014"], "O1").model_dump()
    dados["expected_hallucination_type"] = "contradiction"

    with pytest.raises(ValueError, match="não corresponde a O1"):
        VarianteAlucinada.model_validate(dados)


# ── CRITÉRIO 6: sampling-then-filtering (HaluEval) com semente reprodutível ──


@pytest.mark.parametrize("operador", ["O1", "O2", "O3", "O4"])
def test_mesma_semente_gera_a_mesma_variante(
    fatos: dict[str, FatoTeste], operador: str
) -> None:
    fato = fatos["sb100-014"]

    primeira = aplicar_operador(fato, operador, semente=7)
    segunda = aplicar_operador(fato, operador, semente=7)

    assert primeira == segunda
    assert primeira.semente == 7


@pytest.mark.parametrize(
    ("operador", "chave"),
    [
        ("O1", "entidade_substituta"),
        ("O3", "detalhe_inserido"),
        ("O4", "conceito_distante"),
    ],
)
def test_sementes_diferentes_amostram_candidatos_diferentes(
    fatos: dict[str, FatoTeste], operador: str, chave: str
) -> None:
    fato = fatos["sb100-014"]

    amostras = {
        aplicar_operador(fato, operador, semente=s).rastreio[chave] for s in SEMENTES
    }

    assert len(amostras) >= 3


def test_o3_amostra_os_tres_tipos_de_detalhe(fatos: dict[str, FatoTeste]) -> None:
    tipos = {
        aplicar_operador(fatos["sb100-009"], "O3", semente=s).rastreio["tipo_detalhe"]
        for s in SEMENTES
    }

    assert tipos == {"data", "valor", "localizacao"}


def test_filtro_o1_descarta_substituta_ja_presente_no_fato() -> None:
    # Fato real do Boletim 100 que já cita cálcio e magnésio junto ao potássio.
    fato = FatoTeste(
        id="cations",
        source_fact="O potássio compete com o cálcio e o magnésio pela absorção.",
        prompt="Quais nutrientes competem com o potássio pela absorção?",
        entities=["potássio"],
        domain="citros",
    )

    substitutas = {
        aplicar_o1_com_semente(fato, s).rastreio["entidade_substituta"]
        for s in SEMENTES
    }

    assert substitutas.isdisjoint({"potássio", "cálcio", "magnésio"})
    assert len(substitutas) >= 3


def aplicar_o1_com_semente(fato: FatoTeste, semente: int) -> VarianteAlucinada:
    variante = aplicar_operador(fato, "O1", semente=semente)
    assert variante.rastreio["entidade_original"] == "potássio"
    return variante


def test_filtro_o3_descarta_atributo_ja_suportado_pela_fonte() -> None:
    # A fonte já cita todos os locais e anos do dicionário: só "valor" sobra.
    fato = FatoTeste(
        id="ensaios",
        source_fact=(
            "Ensaios em Bebedouro (SP), Cordeirópolis (SP), Mogi Guaçu (SP), "
            "Itápolis (SP) e Comendador Gomes (MG), de 2011, 2014, 2017, 2019 "
            "e 2021, confirmaram a resposta da laranja ao nitrogênio."
        ),
        prompt="Onde foi confirmada a resposta da laranja ao nitrogênio?",
        entities=["laranja", "nitrogênio"],
        domain="citros",
    )

    tipos = {
        aplicar_operador(fato, "O3", semente=s).rastreio["tipo_detalhe"]
        for s in SEMENTES
    }

    assert tipos == {"valor"}
    with pytest.raises(OperadorNaoAplicavel, match="ensaios.*O3"):
        aplicar_o3(fato, tipo_detalhe="localizacao")


def test_variantes_sao_reprodutiveis_entre_processos() -> None:
    # Hash de str muda por processo (PYTHONHASHSEED); a semente não pode depender dele.
    codigo = (
        "import json; from alucina.importadores import importar_arquivo; "
        "from alucina.operadores import gerar_variantes; "
        "fatos = importar_arquivo('tests/fixtures/alucina/fatos_citros.json'); "
        "r = gerar_variantes(fatos, semente=3); "
        "print(json.dumps([v.model_dump() for v in r.variantes]))"
    )

    def executa(hashseed: str) -> list[dict]:
        ambiente = {**os.environ, "PYTHONHASHSEED": hashseed, "PYTHONUTF8": "1"}
        saida = subprocess.run(
            [sys.executable, "-c", codigo],
            cwd=RAIZ,
            env=ambiente,
            capture_output=True,
            check=True,
            encoding="utf-8",
        ).stdout
        return json.loads(saida)

    assert executa("1") == executa("2")
