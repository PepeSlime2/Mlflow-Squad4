"""Testes da normalização de entidades ALUCINA (E07.001)."""

import json
from pathlib import Path

import pytest

from alucina.entidades import canonizar_entidades, chave_entidade, normalizar_entidades
from alucina.importadores import importar_arquivo, importar_texto
from alucina.schema import FatoTeste
from alucina.validacao import ErroValidacao

FIXTURES = Path(__file__).parent / "fixtures" / "alucina"


# ── CRITÉRIO 4: deduplicação de grafias antes dos operadores ──


@pytest.mark.parametrize(
    ("grafia_a", "grafia_b"),
    [
        ("nitrogênio", "Nitrogenio"),
        ("nitrogênio", "NITROGÊNIO"),
        ("fósforo", "Fosforo"),
        ("análise foliar", "Análise  Foliar"),
        ("K₂O", "K2O"),
        ("saturação por bases", " saturacao por bases "),
    ],
)
def test_grafias_variantes_tem_a_mesma_chave(grafia_a: str, grafia_b: str) -> None:
    assert chave_entidade(grafia_a) == chave_entidade(grafia_b)


def test_entidades_diferentes_tem_chaves_diferentes() -> None:
    entidades = [
        "nitrogênio",
        "fósforo",
        "magnésio",
        "K₂O",
        "laranja",
        "lima ácida Tahiti",
    ]

    assert len({chave_entidade(e) for e in entidades}) == len(entidades)


def test_normalizar_remove_grafias_duplicadas_mantendo_a_primeira_e_a_ordem() -> None:
    entidades = ["laranja", "K₂O", "nitrogênio", "K2O", "Nitrogenio", "  Laranja "]

    assert normalizar_entidades(entidades) == ["laranja", "K₂O", "nitrogênio"]


def test_normalizar_compacta_espacos_internos() -> None:
    assert normalizar_entidades(["Análise  Foliar", "lima   ácida Tahiti"]) == [
        "Análise Foliar",
        "lima ácida Tahiti",
    ]


def test_registro_valida_sai_com_entidades_normalizadas() -> None:
    fato = FatoTeste(
        id="sb100-014",
        source_fact="Não aplicar fósforo para evitar desequilíbrios nutricionais.",
        prompt="O que deve ser feito quando o teor de fósforo no solo for superior a 80 mg dm⁻³?",
        entities=["Fosforo", "fósforo", "FÓSFORO"],
    )

    assert fato.entities == ["Fosforo"]


def test_entidade_vazia_e_rejeitada_apontando_o_campo() -> None:
    dados = {
        "id": "sb100-010",
        "source_fact": "Pelo menos 8 mmolc dm⁻³.",
        "prompt": "Qual teor mínimo de magnésio deve ser mantido na camada de 0–20 cm?",
        "entities": ["magnésio", "  "],
    }

    with pytest.raises(ErroValidacao) as exc:
        importar_texto(json.dumps([dados], indent=2, ensure_ascii=False), "json")

    # Linhas do JSON: 6 = "entities": [, 7 = "magnésio", 8 = "  ".
    assert exc.value.campo == "entities"
    assert exc.value.linha == 8
    assert exc.value.motivo == "item 2: não pode ser vazio"


def test_canonizar_usa_a_primeira_grafia_do_lote_em_todos_os_registros() -> None:
    fatos = [
        FatoTeste(
            id="a",
            source_fact="200 kg ha⁻¹ de N.",
            prompt="Dose de N?",
            entities=["nitrogênio"],
        ),
        FatoTeste(
            id="b",
            source_fact="180 kg ha⁻¹ de N.",
            prompt="Dose de N?",
            entities=["NITROGÊNIO", "laranja"],
        ),
    ]

    canonizados = canonizar_entidades(fatos)

    assert [f.entities for f in canonizados] == [
        ["nitrogênio"],
        ["nitrogênio", "laranja"],
    ]
    assert fatos[1].entities == ["NITROGÊNIO", "laranja"]  # entrada não é alterada


@pytest.mark.parametrize("formato", ["json", "csv", "txt"])
def test_importacao_entrega_entidades_canonizadas_ao_pipeline(formato: str) -> None:
    fatos = {
        f.id: f.entities for f in importar_arquivo(FIXTURES / f"fatos_citros.{formato}")
    }

    assert fatos["sb100-003"] == ["nitrogênio", "fruto colhido"]
    assert fatos["sb100-009"] == ["calagem", "saturação por bases"]
    assert fatos["sb100-012"] == ["laranja", "consumo in natura", "K₂O"]
    assert fatos["sb100-013"] == ["lima ácida Tahiti", "nitrogênio"]
    assert fatos["sb100-014"] == ["fósforo"]
    assert fatos["sb100-015"] == ["análise foliar", "nitrogênio"]
