"""Testes do exemplo de uso (baseline do detector) e do pipeline de ponta a ponta (E07.007)."""

import json
from pathlib import Path

import pytest

from alucina.anotacao import anotar_lote
from alucina.casos import montar_casos
from alucina.exemplo_detector import (
    MetricasBaseline,
    avaliar_baselines,
    treinar_e_avaliar,
)
from alucina.gerar_dataset import main as gerar_dataset_main

FIXTURES = Path(__file__).parent / "fixtures" / "alucina"


@pytest.fixture(scope="module")
def registros(fatos_citros, casos_o6_o7_citros, tmp_path_factory):
    """Dataset anotado dos 15 fatos de citros, com o Ollama falso (fronteira)."""
    from conftest import OllamaFalso

    falso = OllamaFalso()
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("requests.post", falso.post)
    try:
        casos = montar_casos(fatos_citros, casos_o6_o7_citros).casos
        arquivo = tmp_path_factory.mktemp("anotado") / "anotado.jsonl"
        return anotar_lote(casos, arquivo, modelo="llama3.1:8b").registros
    finally:
        monkeypatch.undo()


# ── CRITÉRIO 4: classificador binário e multiclasse com métricas baseline ──


def test_binario_reporta_precisao_recall_e_f1_da_classe_alucinou(registros) -> None:
    metricas = treinar_e_avaliar(registros, registros, alvo="binario")

    assert isinstance(metricas, MetricasBaseline)
    assert metricas.alvo == "binario"
    assert metricas.classes == ["0", "1"]
    assert set(metricas.por_classe) == {"0", "1"}
    for valor in (metricas.precisao, metricas.recall, metricas.f1):
        assert 0.0 <= valor <= 1.0
    assert metricas.precisao == metricas.por_classe["1"]["precision"]
    assert metricas.recall == metricas.por_classe["1"]["recall"]
    assert metricas.f1 == metricas.por_classe["1"]["f1-score"]


def test_multiclasse_reporta_metricas_macro_por_tipo(registros) -> None:
    metricas = treinar_e_avaliar(registros, registros, alvo="multiclasse")

    tipos = sorted({r.hallucination_type for r in registros})
    assert metricas.classes == tipos
    assert set(metricas.por_classe) == set(tipos)
    assert metricas.f1 == metricas.relatorio["macro avg"]["f1-score"]


@pytest.mark.parametrize("alvo", ["binario", "multiclasse"])
def test_baseline_aprende_o_sinal_do_treino(registros, alvo: str) -> None:
    # Avaliado no próprio treino: um pipeline que aprende o sinal fica perto de 1;
    # um que ignora as features (ex.: sempre a classe majoritária) não.
    metricas = treinar_e_avaliar(registros, registros, alvo=alvo)

    assert metricas.f1 >= 0.9


def test_classe_do_teste_ausente_do_treino_entra_no_relatorio_com_zero(
    registros,
) -> None:
    treino = [r for r in registros if r.hallucination_type != "confabulacao"]
    teste = [r for r in registros if r.hallucination_type == "confabulacao"]

    metricas = treinar_e_avaliar(treino, teste, alvo="multiclasse")

    assert metricas.por_classe["confabulacao"]["recall"] == 0.0


def test_treino_com_uma_unica_classe_e_rejeitado(registros) -> None:
    so_positivos = [r for r in registros if r.gold_label == 1]

    with pytest.raises(ValueError, match="ao menos duas classes"):
        treinar_e_avaliar(so_positivos, registros, alvo="binario")


def test_avaliar_baselines_le_os_splits_exportados(registros, tmp_path: Path) -> None:
    from alucina.exportacao import exportar_dataset

    exportar_dataset(registros, tmp_path, aceite_uso_etico=True)

    resultado = avaliar_baselines(tmp_path)

    assert {m.alvo for m in resultado} == {"binario", "multiclasse"}
    assert all(m.n_treino > 0 and m.n_teste > 0 for m in resultado)


# ── PIPELINE DE PONTA A PONTA (CLI) ──


def test_cli_gera_anotado_splits_e_manifesto(ollama_falso, tmp_path: Path) -> None:
    codigo = gerar_dataset_main(
        [
            "--fatos",
            str(FIXTURES / "fatos_citros.json"),
            "--casos-o6-o7",
            str(FIXTURES / "casos_o6_o7_citros.json"),
            "--saida",
            str(tmp_path),
            "--aceito-uso-etico",
        ]
    )

    assert codigo == 0
    anotado = (tmp_path / "anotado.jsonl").read_text(encoding="utf-8").splitlines()
    manifesto = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert sum(c["total"] for c in manifesto["contagens"].values()) == len(anotado)
    assert len(ollama_falso.chamadas_juiz) == len(anotado)


def test_cli_sem_aceite_de_uso_etico_nao_chama_o_modelo(
    ollama_falso, tmp_path: Path
) -> None:
    codigo = gerar_dataset_main(["--saida", str(tmp_path)])

    assert codigo == 2
    assert ollama_falso.chamadas == []
    assert list(tmp_path.iterdir()) == []
