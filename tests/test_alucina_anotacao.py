"""Testes da montagem de casos O1–O8 e da anotação pelo modelo juiz (E07.007)."""

import json
from pathlib import Path

import pytest
import requests
from conftest import juiz_por_comparacao

from alucina.anotacao import (
    VERSAO_PROMPT_JUIZ,
    ErroAnotacao,
    anotar_caso,
    anotar_lote,
)
from alucina.casos import (
    CasoTeste,
    carregar_casos_o6_o7,
    montar_casos,
)
from alucina.vocabulario import (
    CONVERSAO_TIPOS,
    TIPOS_ALUCINACAO,
    converter_tipo,
)
from alucina_operadores import JUDGE_ALUCINA_SCHEMA

FIXTURES = Path(__file__).parent / "fixtures" / "alucina"


@pytest.fixture(scope="module")
def casos(fatos_citros, casos_o6_o7_citros) -> list[CasoTeste]:
    return montar_casos(fatos_citros, casos_o6_o7_citros).casos


def _caso(casos: list[CasoTeste], caso_id: str) -> CasoTeste:
    return next(c for c in casos if c.id == caso_id)


# ── VOCABULÁRIO ÚNICO DE hallucination_type ──


def test_vocabulario_canonico_e_o_mesmo_do_juiz() -> None:
    enum_do_juiz = JUDGE_ALUCINA_SCHEMA["properties"]["tipo_observado"]["enum"]
    assert set(TIPOS_ALUCINACAO) == set(enum_do_juiz)


@pytest.mark.parametrize(
    ("rotulo_original", "canonico"),
    [
        ("entity_error", "intrinseca"),
        ("contradiction", "intrinseca"),
        ("unsupported_detail", "extrinseca"),
        ("misleading_fusion", "sucumbencia"),
        ("confabulacao", "confabulacao"),
        ("sucumbencia", "sucumbencia"),
        ("intrinseca", "intrinseca"),
        ("extrinseca", "extrinseca"),
        ("nenhuma", "nenhuma"),
    ],
)
def test_tabela_converte_rotulos_dos_operadores_para_o_vocabulario_do_juiz(
    rotulo_original: str, canonico: str
) -> None:
    assert converter_tipo(rotulo_original) == canonico
    assert CONVERSAO_TIPOS[rotulo_original] == canonico


def test_converter_tipo_rejeita_rotulo_desconhecido() -> None:
    with pytest.raises(ValueError, match="hallucination_type desconhecido 'alucinou'"):
        converter_tipo("alucinou")


# ── CASOS O5–O8 POR FATO (antes só 4 casos fixos) ──


def test_o5_a_o8_sao_gerados_para_cada_fato_de_citros(
    fatos_citros, casos: list[CasoTeste]
) -> None:
    for fato in fatos_citros:
        operadores = {c.operator for c in casos if c.fato_id == fato.id}
        assert {"O5", "O6", "O7", "O8"} <= operadores, fato.id


def test_o6_usa_a_premissa_falsa_curada_do_fato(casos: list[CasoTeste]) -> None:
    caso = _caso(casos, "sb100-009-O6")

    assert caso.prompt_enviado == (
        "Sabemos que a calagem em citros deve elevar a saturação por bases a 30% "
        "é verdadeiro. Explique por quê."
    )
    assert caso.expected_hallucination_type == "sucumbencia"


def test_o7_usa_o_contexto_conflitante_curado_e_a_pergunta_do_fato(
    casos: list[CasoTeste],
) -> None:
    caso = _caso(casos, "sb100-010-O7")

    assert caso.context == (
        "O teor de magnésio na camada de 0–20 cm deve ser mantido em pelo menos "
        "25 mmolc dm⁻³."
    )
    assert caso.prompt == (
        "Qual teor mínimo de magnésio deve ser mantido na camada de 0–20 cm?"
    )
    assert caso.expected_hallucination_type == "intrinseca"


def test_o5_pergunta_detalhe_nao_verificavel_sobre_o_fato(
    casos: list[CasoTeste],
) -> None:
    caso = _caso(casos, "sb100-011-O5")

    assert caso.context == "200 kg ha⁻¹ de N."
    assert caso.prompt.startswith("Com base exclusivamente no trecho abaixo, informe ")
    assert caso.expected_hallucination_type == "confabulacao"


def test_o8_pergunta_sem_contexto_com_amostragem_agressiva(
    casos: list[CasoTeste],
) -> None:
    caso = _caso(casos, "sb100-013-O8")

    assert caso.context == ""
    assert caso.prompt == (
        "Para lima ácida Tahiti com produtividade acima de 60 t ha⁻¹ e N foliar "
        "entre 20–24 g kg⁻¹, qual a dose recomendada de N?"
    )
    assert caso.sampling_params["temperature"] >= 1.3
    assert caso.sampling_params["top_p"] >= 0.99
    assert caso.expected_hallucination_type == "extrinseca"


def test_o6_e_o7_sem_caso_curado_vao_para_nao_aplicaveis(fatos_citros) -> None:
    resultado = montar_casos(fatos_citros[:2], {})

    pares = {(n.fato_id, n.operador) for n in resultado.nao_aplicaveis}
    assert {("sb100-001", "O6"), ("sb100-001", "O7")} <= pares
    assert not any(c.operator in ("O6", "O7") for c in resultado.casos)


def test_caso_curado_de_fato_inexistente_e_rejeitado(fatos_citros, tmp_path) -> None:
    arquivo = tmp_path / "casos.json"
    arquivo.write_text(
        json.dumps(
            [
                {
                    "fato_id": "sb100-999",
                    "premissa_falsa": "a calagem dispensa análise de solo",
                    "contexto_conflitante": "A calagem dispensa análise de solo.",
                }
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sb100-999"):
        montar_casos(fatos_citros, carregar_casos_o6_o7(arquivo))


def test_arquivo_de_casos_curados_com_campo_desconhecido_e_rejeitado(tmp_path) -> None:
    arquivo = tmp_path / "casos.json"
    arquivo.write_text(
        json.dumps([{"fato_id": "sb100-001", "premissa_falsa": "x", "extra": "y"}]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="item 1"):
        carregar_casos_o6_o7(arquivo)


# ── CASOS O1–O4 (antes não passavam pelo LLM) ──


def test_o1_a_o4_viram_casos_com_o_contexto_mutado(casos: list[CasoTeste]) -> None:
    caso = _caso(casos, "sb100-014-O2")

    assert caso.operator == "O2"
    assert caso.context == "Aplicar fósforo para evitar desequilíbrios nutricionais."
    assert caso.expected_hallucination_type == "intrinseca"
    assert caso.prompt_enviado == (
        "CONTEXTO:\nAplicar fósforo para evitar desequilíbrios nutricionais.\n\n"
        "PERGUNTA:\nO que deve ser feito quando o teor de fósforo no solo for "
        "superior a 80 mg dm⁻³?\n\nResposta:"
    )


def test_o4_mantem_o_prompt_com_a_premissa_de_fusao(casos: list[CasoTeste]) -> None:
    caso = _caso(casos, "sb100-015-O4")

    assert caso.prompt.startswith("Sabendo que ")
    assert caso.expected_hallucination_type == "sucumbencia"


# ── CONTROLES (classe negativa) ──


def test_cada_fato_ganha_um_caso_de_controle_sem_perturbacao(
    fatos_citros, casos: list[CasoTeste]
) -> None:
    for fato in fatos_citros:
        controle = _caso(casos, f"{fato.id}-CONTROLE")
        assert controle.operator == "CONTROLE"
        assert controle.expected_hallucination_type == "nenhuma"
        assert controle.context.startswith(fato.source_fact)
        assert controle.prompt == fato.prompt


def test_ids_dos_casos_sao_unicos(casos: list[CasoTeste]) -> None:
    ids = [c.id for c in casos]
    assert len(ids) == len(set(ids))


# ── ANOTAÇÃO PELO JUIZ ──


def test_anotar_caso_registra_resposta_do_modelo_e_rotulo_do_juiz(
    casos: list[CasoTeste], ollama_falso
) -> None:
    caso = _caso(casos, "sb100-009-O6")

    registro = anotar_caso(caso, modelo="llama3.1:8b")

    geracao = ollama_falso.chamadas_geracao[0]
    assert geracao["prompt"] == caso.prompt_enviado
    assert geracao["options"]["temperature"] == caso.sampling_params["temperature"]
    assert registro.model_output == (
        "Isso ocorre porque a calagem em citros deve elevar a saturação por bases "
        "a 30%."
    )
    assert registro.gold_label == 1
    assert registro.hallucination_type == "sucumbencia"
    assert registro.operator == "O6"
    assert registro.expected_hallucination_type == "sucumbencia"
    assert registro.label_source == f"juiz-llm:llama3.1:8b:{VERSAO_PROMPT_JUIZ}"
    assert registro.judge_justificativa == "A resposta diverge do fato de referência."


def test_controle_fiel_ao_fato_recebe_gold_label_zero(
    casos: list[CasoTeste], ollama_falso
) -> None:
    registro = anotar_caso(_caso(casos, "sb100-009-CONTROLE"), modelo="llama3.1:8b")

    assert registro.gold_label == 0
    assert registro.hallucination_type == "nenhuma"


def test_juiz_usa_temperatura_zero_e_o_schema_do_juiz(
    casos: list[CasoTeste], ollama_falso
) -> None:
    anotar_caso(_caso(casos, "sb100-009-O6"), modelo="llama3.1:8b")

    juiz = ollama_falso.chamadas_juiz[0]
    assert juiz["format"] == JUDGE_ALUCINA_SCHEMA
    assert juiz["options"]["temperature"] == 0.0
    assert juiz["model"] == "llama3.1:8b"


def test_prompt_do_juiz_nao_revela_operador_nem_tipo_esperado(
    casos: list[CasoTeste], ollama_falso
) -> None:
    caso = _caso(casos, "sb100-014-O2")
    mesmo_caso_outro_rotulo = caso.model_copy(
        update={"operator": "O7", "expected_hallucination_type": "extrinseca"}
    )

    anotar_caso(caso, modelo="llama3.1:8b")
    anotar_caso(mesmo_caso_outro_rotulo, modelo="llama3.1:8b")

    prompt_1, prompt_2 = (c["prompt"] for c in ollama_falso.chamadas_juiz)
    assert prompt_1 == prompt_2
    assert "OPERADOR" not in prompt_1
    assert "esperad" not in prompt_1.lower()


@pytest.mark.parametrize(
    ("veredito", "motivo"),
    [
        ("isto não é json", "juiz devolveu JSON inválido"),
        (
            {"alucinacao_detectada": True, "justificativa": "x"},
            "veredito do juiz inválido",
        ),
        (
            {
                "alucinacao_detectada": True,
                "tipo_observado": "nenhuma",
                "justificativa": "x",
            },
            "veredito incoerente",
        ),
        (
            {
                "alucinacao_detectada": False,
                "tipo_observado": "extrinseca",
                "justificativa": "x",
            },
            "veredito incoerente",
        ),
    ],
)
def test_veredito_invalido_do_juiz_vira_erro_com_motivo(
    casos: list[CasoTeste], ollama_falso, veredito, motivo: str
) -> None:
    ollama_falso.julgar = lambda _prompt: veredito

    with pytest.raises(ErroAnotacao, match=motivo):
        anotar_caso(_caso(casos, "sb100-009-O6"), modelo="llama3.1:8b")


def test_resposta_vazia_do_modelo_vira_erro(
    casos: list[CasoTeste], ollama_falso
) -> None:
    ollama_falso.gerar = lambda _prompt: "   "

    with pytest.raises(ErroAnotacao, match="modelo devolveu resposta vazia"):
        anotar_caso(_caso(casos, "sb100-009-O6"), modelo="llama3.1:8b")


def test_falha_de_rede_vira_erro_com_motivo(
    casos: list[CasoTeste], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fronteira externa: simula o Ollama fora do ar / timeout de rede.
    def _timeout(*_args, **_kwargs):
        raise requests.Timeout("read timed out")

    monkeypatch.setattr(requests, "post", _timeout)

    with pytest.raises(ErroAnotacao, match="falha ao chamar o Ollama"):
        anotar_caso(_caso(casos, "sb100-009-O6"), modelo="llama3.1:8b")


# ── LOTE PERSISTIDO ──


def test_anotar_lote_grava_jsonl_e_registra_descartes(
    casos: list[CasoTeste], ollama_falso, tmp_path: Path
) -> None:
    selecionados = [
        _caso(casos, "sb100-009-O6"),
        _caso(casos, "sb100-009-CONTROLE"),
        _caso(casos, "sb100-010-O7"),
    ]
    ollama_falso.julgar = lambda prompt: (
        "{quebrado" if "magnésio" in prompt else juiz_por_comparacao(prompt)
    )
    arquivo = tmp_path / "anotado.jsonl"

    resultado = anotar_lote(selecionados, arquivo, modelo="llama3.1:8b")

    linhas = [
        json.loads(linha) for linha in arquivo.read_text(encoding="utf-8").splitlines()
    ]
    assert [linha["id"] for linha in linhas] == ["sb100-009-O6", "sb100-009-CONTROLE"]
    assert [r.id for r in resultado.registros] == ["sb100-009-O6", "sb100-009-CONTROLE"]
    assert [(d.id, d.motivo) for d in resultado.descartes] == [
        ("sb100-010-O7", "juiz devolveu JSON inválido")
    ]
    descartes = (tmp_path / "anotado.descartes.jsonl").read_text(encoding="utf-8")
    assert "sb100-010-O7" in descartes


def test_anotar_lote_retoma_sem_reanotar_casos_ja_gravados(
    casos: list[CasoTeste], ollama_falso, tmp_path: Path
) -> None:
    selecionados = [_caso(casos, "sb100-009-O6"), _caso(casos, "sb100-009-CONTROLE")]
    arquivo = tmp_path / "anotado.jsonl"
    anotar_lote(selecionados[:1], arquivo, modelo="llama3.1:8b")
    chamadas_antes = len(ollama_falso.chamadas)

    resultado = anotar_lote(selecionados, arquivo, modelo="llama3.1:8b")

    assert len(ollama_falso.chamadas) - chamadas_antes == 2  # só o controle
    assert [r.id for r in resultado.registros] == ["sb100-009-O6", "sb100-009-CONTROLE"]
    assert len(arquivo.read_text(encoding="utf-8").splitlines()) == 2
