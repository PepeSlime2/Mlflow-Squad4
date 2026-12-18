"""Testes do relatório de qualidade ALUCINA (E07.006)."""

import json
from pathlib import Path

from alucina.importadores import importar_arquivo
from alucina.relatorio import (
    agregar,
    gerar_html,
    gerar_markdown,
    gerar_relatorio,
    ler_registros,
)

FIXTURES = Path(__file__).parent / "fixtures" / "alucina"
RAIZ = Path(__file__).resolve().parent.parent


def _evidencia() -> list[dict]:
    return json.loads(
        (RAIZ / "evidencia_E07_002_alucina.json").read_text(encoding="utf-8")
    )


def test_lega_evidencia_agrega_taxas_por_operador_tipo_e_matriz() -> None:
    registros = ler_registros([RAIZ / "evidencia_E07_002_alucina.json"])
    fatos = importar_arquivo(FIXTURES / "fatos_citros.json")
    relatorio = agregar(registros, fatos)

    assert relatorio["resumo"]["amostras"] == 4
    assert relatorio["resumo"]["amostras_unicas"] == 4
    assert relatorio["resumo"]["alucinacoes"] == 4
    assert relatorio["resumo"]["taxa_alucinacao"] == 1.0
    assert relatorio["por_operador"]["O5"]["taxa_alucinacao"] == 1.0
    assert relatorio["por_operador"]["O7"]["amostras"] == 1
    assert relatorio["por_tipo"]["confabulacao"]["contagem_observada"] == 3
    assert relatorio["por_tipo"]["intrinseca"]["contagem_observada"] == 0
    assert relatorio["matriz_operador_tipo"]["O5"]["confabulacao"] == 1
    assert relatorio["matriz_tipo_esperado_observado"]["intrinseca"]["confabulacao"] == 1
    assert relatorio["diversidade"]["dominios"] == ["citros"]
    assert relatorio["diversidade"]["entidades_unicas"]


def test_matriz_esperado_observado_registra_o_desvio_do_judge() -> None:
    registros = ler_registros([RAIZ / "evidencia_E07_002_alucina.json"])
    relatorio = agregar(registros)

    assert relatorio["matriz_tipo_esperado_observado"]["intrinseca"]["confabulacao"] == 1
    assert relatorio["matriz_tipo_esperado_observado"]["extrinseca"]["confabulacao"] == 1
    assert relatorio["matriz_tipo_esperado_observado"]["confabulacao"]["confabulacao"] == 1


def test_gera_markdown_html_e_json_sem_mudar_o_rag(tmp_path: Path) -> None:
    saida = tmp_path / "relatorio"
    relatorio = gerar_relatorio(
        [RAIZ / "evidencia_E07_002_alucina.json"],
        saida,
        fatos=[FIXTURES / "fatos_citros.json"],
    )

    assert (saida / "relatorio.json").is_file()
    markdown = (saida / "relatorio.md").read_text(encoding="utf-8")
    html = (saida / "relatorio.html").read_text(encoding="utf-8")
    assert "# Relatório de qualidade do dataset ALUCINA" in markdown
    assert "Matriz operador × tipo observado" in markdown
    assert "<table>" in html
    assert relatorio["contrato"]["schema"] == "alucina/registro_detector.schema.json"


def test_agregado_reconhece_controle_e_tipo_nenhuma() -> None:
    registros = [
        {
            "id": "f1-CONTROLE",
            "fato_id": "f1",
            "operator": "CONTROLE",
            "expected_hallucination_type": "nenhuma",
            "gold_label": 0,
            "hallucination_type": "nenhuma",
            "source_fact": "fato verdadeiro",
        }
    ]
    relatorio = agregar(registros)

    assert relatorio["por_operador"]["CONTROLE"]["amostras"] == 1
    assert relatorio["por_operador"]["CONTROLE"]["taxa_alucinacao"] == 0.0
    assert relatorio["por_tipo"]["nenhuma"]["contagem_observada"] == 1


def test_gera_saida_markdown_e_html_a_partir_do_relatorio() -> None:
    relatorio = agregar(
        [
            {
                "id": "f1-O1",
                "fato_id": "f1",
                "operator": "O1",
                "expected_hallucination_type": "intrinseca",
                "gold_label": 1,
                "hallucination_type": "intrinseca",
                "source_fact": "fato",
            }
        ]
    )

    markdown = gerar_markdown(relatorio)
    html = gerar_html(relatorio)
    assert "## Cobertura por operador" in markdown
    assert "<html" in html
