"""Testes da exportação do dataset anotado para o detector (E07.007)."""

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import jsonschema
import pytest

from alucina.anotacao import VERSAO_PROMPT_JUIZ, anotar_lote
from alucina.casos import montar_casos
from alucina.contrato_detector import (
    ARQUIVO_JSON_SCHEMA,
    AVISO_USO_ETICO,
    RegistroDetector,
    gerar_json_schema,
)
from alucina.exportacao import (
    DIRETORIO_PADRAO,
    DestinoNaoPermitido,
    UsoEticoNaoConfirmado,
    exportar_dataset,
    exportar_jsonl,
    particionar,
    validar_dataset,
)
from alucina.vocabulario import CONVERSAO_TIPOS, TIPOS_ALUCINACAO

RAIZ = Path(__file__).parent.parent
CAMPOS_DO_DETECTOR = (
    "context",
    "prompt",
    "model_output",
    "gold_label",
    "hallucination_type",
    "operator",
)


@pytest.fixture(scope="module")
def registros(
    fatos_citros, casos_o6_o7_citros, tmp_path_factory
) -> list[RegistroDetector]:
    """Dataset anotado dos 15 fatos de citros, com o Ollama falso (fronteira)."""
    from conftest import OllamaFalso

    falso = OllamaFalso()
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("requests.post", falso.post)
    try:
        casos = montar_casos(fatos_citros, casos_o6_o7_citros).casos
        arquivo = tmp_path_factory.mktemp("anotado") / "anotado.jsonl"
        resultado = anotar_lote(casos, arquivo, modelo="llama3.1:8b")
    finally:
        monkeypatch.undo()
    assert not resultado.descartes
    return resultado.registros


def _ler_linhas(caminho: Path) -> list[dict]:
    return [
        json.loads(linha) for linha in caminho.read_text(encoding="utf-8").splitlines()
    ]


def _exportar(registros, destino: Path, semente: int = 0) -> dict:
    return exportar_dataset(registros, destino, aceite_uso_etico=True, semente=semente)


# ── CRITÉRIO 1: jsonl com schema compatível com o detector ──


def test_exporta_jsonl_com_os_campos_do_detector(registros, tmp_path: Path) -> None:
    caminho = tmp_path / "dataset.jsonl"

    exportar_jsonl(registros, caminho)

    linhas = _ler_linhas(caminho)
    assert len(linhas) == len(registros)
    for linha in linhas:
        assert set(CAMPOS_DO_DETECTOR) <= set(linha)
        assert linha["gold_label"] in (0, 1)
        assert linha["hallucination_type"] in TIPOS_ALUCINACAO
        assert isinstance(linha["context"], str)
        assert linha["model_output"].strip()


def test_cada_linha_exportada_valida_contra_o_json_schema_publicado(
    registros, tmp_path: Path
) -> None:
    caminho = tmp_path / "dataset.jsonl"
    exportar_jsonl(registros, caminho)
    schema = json.loads(ARQUIVO_JSON_SCHEMA.read_text(encoding="utf-8"))

    for linha in _ler_linhas(caminho):
        jsonschema.validate(linha, schema)


def test_dataset_tem_exemplos_positivos_negativos_e_de_todos_os_operadores(
    registros,
) -> None:
    assert {r.gold_label for r in registros} == {0, 1}
    assert {r.operator for r in registros} == {
        "O1",
        "O2",
        "O3",
        "O4",
        "O5",
        "O6",
        "O7",
        "O8",
        "CONTROLE",
    }


def test_json_schema_rejeita_linha_sem_campo_do_detector(registros) -> None:
    schema = json.loads(ARQUIVO_JSON_SCHEMA.read_text(encoding="utf-8"))
    linha = registros[0].model_dump()
    del linha["model_output"]

    with pytest.raises(jsonschema.ValidationError, match="model_output"):
        jsonschema.validate(linha, schema)


# ── CRITÉRIO 2: particionamento estratificado por tipo de alucinação ──


def test_particao_nao_repete_fato_entre_splits(registros) -> None:
    splits = particionar(registros)

    fatos_por_split = {nome: {r.fato_id for r in regs} for nome, regs in splits.items()}
    assert not fatos_por_split["train"] & fatos_por_split["val"]
    assert not fatos_por_split["train"] & fatos_por_split["test"]
    assert not fatos_por_split["val"] & fatos_por_split["test"]
    assert sum(len(regs) for regs in splits.values()) == len(registros)


@pytest.mark.parametrize("semente", range(10))
def test_cada_tipo_aparece_em_todos_os_splits_na_proporcao(
    registros, semente: int
) -> None:
    splits = particionar(registros, semente=semente)

    total = Counter(r.hallucination_type for r in registros)
    for nome, proporcao in (("train", 0.6), ("val", 0.2), ("test", 0.2)):
        no_split = Counter(r.hallucination_type for r in splits[nome])
        for tipo, quantidade in total.items():
            assert no_split[tipo] > 0, (nome, tipo)
            assert abs(no_split[tipo] / quantidade - proporcao) <= 0.2, (nome, tipo)


@pytest.mark.parametrize("semente", range(20))
def test_tipo_raro_e_espalhado_pelos_tres_splits(registros, semente: int) -> None:
    # Só 3 dos 15 fatos têm confabulação: uma divisão aleatória por fato
    # costuma deixar val ou test sem nenhum exemplo do tipo.
    raros = {"sb100-002", "sb100-007", "sb100-012"}
    dataset = [
        r
        if r.hallucination_type != "confabulacao" or r.fato_id in raros
        else r.model_copy(update={"hallucination_type": "extrinseca"})
        for r in registros
    ]

    splits = particionar(dataset, semente=semente)

    for nome, regs in splits.items():
        assert any(r.hallucination_type == "confabulacao" for r in regs), nome


def test_particao_e_reprodutivel_pela_semente(registros) -> None:
    def _ids(semente: int) -> dict[str, list[str]]:
        return {
            n: [r.id for r in regs]
            for n, regs in particionar(registros, semente=semente).items()
        }

    assert _ids(7) == _ids(7)
    assert _ids(7) != _ids(8)


def test_particao_rejeita_proporcoes_que_nao_somam_um(registros) -> None:
    with pytest.raises(ValueError, match="somar 1"):
        particionar(registros, proporcoes={"train": 0.7, "val": 0.2, "test": 0.2})


# ── CRITÉRIO 3: contrato de integração (campos, tipos, invariantes) ──


def test_json_schema_publicado_esta_em_dia_com_o_contrato() -> None:
    publicado = json.loads(ARQUIVO_JSON_SCHEMA.read_text(encoding="utf-8"))
    assert publicado == gerar_json_schema()


def test_documento_do_contrato_cobre_campos_vocabulario_e_tabela_de_conversao() -> None:
    documento = (RAIZ / "alucina" / "CONTRATO_DETECTOR.md").read_text(encoding="utf-8")

    for campo in RegistroDetector.model_fields:
        assert f"`{campo}`" in documento, campo
    for original, canonico in CONVERSAO_TIPOS.items():
        assert f"| `{original}` | `{canonico}` |" in documento, original


def test_registro_com_gold_label_e_tipo_incoerentes_e_rejeitado(registros) -> None:
    positivo = next(r for r in registros if r.gold_label == 1).model_dump()

    with pytest.raises(ValueError, match="incoerentes"):
        RegistroDetector.model_validate({**positivo, "gold_label": 0})


def test_validar_dataset_rejeita_id_repetido(registros) -> None:
    splits = particionar(registros)
    splits["val"].append(splits["train"][0])

    with pytest.raises(ValueError, match="id repetido"):
        validar_dataset(splits)


def test_validar_dataset_rejeita_fato_em_dois_splits(registros) -> None:
    splits = particionar(registros)
    intruso = splits["train"][0].model_copy(update={"id": "sb100-intruso"})
    splits["test"].append(intruso)

    with pytest.raises(ValueError, match="em mais de um split"):
        validar_dataset(splits)


# ── CRITÉRIO 5: segurança e uso ético ──


def test_exportacao_exige_aceite_de_uso_etico(registros, tmp_path: Path) -> None:
    with pytest.raises(UsoEticoNaoConfirmado):
        exportar_dataset(registros, tmp_path / "saida", aceite_uso_etico=False)

    assert not (tmp_path / "saida").exists()


def test_cada_linha_exportada_carrega_a_marcacao_de_uso_etico(
    registros, tmp_path: Path
) -> None:
    _exportar(registros, tmp_path)

    for nome in ("train", "val", "test"):
        for linha in _ler_linhas(tmp_path / f"{nome}.jsonl"):
            assert linha["uso"] == AVISO_USO_ETICO


def test_manifesto_registra_aviso_semente_contagens_e_hashes(
    registros, tmp_path: Path
) -> None:
    _exportar(registros, tmp_path, semente=3)

    manifesto = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifesto["aviso_uso"] == AVISO_USO_ETICO
    assert manifesto["semente"] == 3
    assert manifesto["tabela_conversao_tipos"] == CONVERSAO_TIPOS
    assert manifesto["label_source"] == [f"juiz-llm:llama3.1:8b:{VERSAO_PROMPT_JUIZ}"]
    for nome in ("train", "val", "test"):
        conteudo = (tmp_path / f"{nome}.jsonl").read_bytes()
        assert (
            manifesto["arquivos"][f"{nome}.jsonl"]
            == hashlib.sha256(conteudo).hexdigest()
        )
        assert manifesto["contagens"][nome]["total"] == len(conteudo.splitlines())


def test_exportacao_recusa_destino_versionado_no_repositorio(registros) -> None:
    with pytest.raises(DestinoNaoPermitido):
        _exportar(registros, RAIZ / "alucina" / "dataset_exportado")

    assert not (RAIZ / "alucina" / "dataset_exportado").exists()


def test_diretorio_padrao_de_saida_e_ignorado_pelo_git() -> None:
    resultado = subprocess.run(
        ["git", "check-ignore", "-q", str(DIRETORIO_PADRAO / "train.jsonl")],
        cwd=RAIZ,
        check=False,
    )
    assert resultado.returncode == 0
