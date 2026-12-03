"""Testes do schema canônico ALUCINA (E07.001)."""

import json
from pathlib import Path

import jsonschema
import pytest

from alucina.importadores import importar_texto
from alucina.schema import ARQUIVO_JSON_SCHEMA, FatoTeste, gerar_json_schema
from alucina.validacao import ErroValidacao

FIXTURES = Path(__file__).parent / "fixtures" / "alucina"

FATO_MINIMO = {
    "id": "sb100-010",
    "source_fact": "Pelo menos 8 mmolc dm⁻³.",
    "prompt": "Qual teor mínimo de magnésio deve ser mantido na camada de 0–20 cm?",
}


# ── CRITÉRIO 3: campos obrigatórios e opcionais ──


def test_json_schema_versionado_define_obrigatorios_e_opcionais() -> None:
    schema = json.loads(ARQUIVO_JSON_SCHEMA.read_text(encoding="utf-8"))

    assert schema["required"] == ["id", "source_fact", "prompt"]
    assert set(schema["properties"]) == {
        "id",
        "source_fact",
        "prompt",
        "context",
        "entities",
        "domain",
    }
    assert schema["additionalProperties"] is False


def test_json_schema_versionado_esta_em_sincronia_com_o_modelo() -> None:
    schema = json.loads(ARQUIVO_JSON_SCHEMA.read_text(encoding="utf-8"))

    assert schema == gerar_json_schema()


def test_fixture_json_respeita_o_json_schema_publicado() -> None:
    schema = json.loads(ARQUIVO_JSON_SCHEMA.read_text(encoding="utf-8"))
    fatos = json.loads((FIXTURES / "fatos_citros.json").read_text(encoding="utf-8"))

    for fato in fatos:
        jsonschema.validate(fato, schema)


def test_fato_so_com_obrigatorios_e_valido_e_opcionais_tem_padrao() -> None:
    fato = FatoTeste.model_validate(FATO_MINIMO)

    assert fato.context is None
    assert fato.entities == []
    assert fato.domain is None


@pytest.mark.parametrize("campo", ["id", "source_fact", "prompt"])
def test_cada_campo_obrigatorio_ausente_e_rejeitado(campo: str) -> None:
    dados = {k: v for k, v in FATO_MINIMO.items() if k != campo}

    with pytest.raises(ErroValidacao) as exc:
        importar_texto(json.dumps([dados], indent=2, ensure_ascii=False), "json")

    assert exc.value.campo == campo
    assert "obrigatório" in exc.value.motivo


@pytest.mark.parametrize("campo", ["id", "source_fact", "prompt"])
def test_campo_obrigatorio_so_com_espacos_e_rejeitado(campo: str) -> None:
    dados = {**FATO_MINIMO, campo: "   "}

    with pytest.raises(ErroValidacao) as exc:
        importar_texto(json.dumps([dados], indent=2, ensure_ascii=False), "json")

    assert exc.value.campo == campo
    assert exc.value.motivo == "não pode ser vazio"
