"""Testes da orquestração do pipeline ALUCINA (E07.010).

O Ollama é a única fronteira substituída (`ollama_falso`, em `conftest.py`):
ingestão, perturbação, controle de estado, retomada e exportação rodam com o
código real, em diretório temporário.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import requests
from conftest import gerador_papagaio

from alucina.pipeline import ErroPipeline, carregar_config, main, rastrear_amostra

RAIZ = Path(__file__).resolve().parent.parent
CONFIG_EXEMPLO = RAIZ / "alucina" / "configs" / "job_citros.json"
FIXTURES = Path(__file__).parent / "fixtures" / "alucina"

ETAPAS = ("ingestao", "perturbacao", "geracao", "armazenamento")


def _config(tmp_path: Path, **alteracoes) -> Path:
    """Config de exemplo do repositório, com saída em `tmp_path` e espera zero."""
    dados = json.loads(CONFIG_EXEMPLO.read_text(encoding="utf-8"))
    dados["fatos"] = str(FIXTURES / "fatos_citros.json")
    dados["casos_o6_o7"] = str(FIXTURES / "casos_o6_o7_citros.json")
    dados["saida"] = str(tmp_path / "jobs")
    dados["retry"]["espera_s"] = 0
    dados.update(alteracoes)
    caminho = tmp_path / "job.json"
    caminho.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")
    return caminho


def _linhas(caminho: Path) -> list[dict]:
    return [
        json.loads(linha)
        for linha in caminho.read_text(encoding="utf-8").splitlines()
        if linha.strip()
    ]


def _run(config: Path) -> int:
    return main(["run", "--config", str(config), "--aceito-uso-etico"])


# ── CRITÉRIO 1: FLUXO PONTA A PONTA COM SAÍDAS PERSISTIDAS ──


def test_run_executa_ponta_a_ponta_e_persiste_as_saidas_de_cada_etapa(
    tmp_path: Path, ollama_falso
) -> None:
    config = _config(tmp_path)

    assert _run(config) == 0

    job = tmp_path / "jobs" / "citros-v1"
    fatos = _linhas(job / "fatos.jsonl")
    casos = _linhas(job / "casos.jsonl")
    anotados = _linhas(job / "anotado.jsonl")
    assert [f["id"] for f in fatos] == [f"sb100-{n:03d}" for n in range(1, 16)]
    assert {c["operator"] for c in casos} == {
        "O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8", "CONTROLE"
    }  # fmt: skip
    assert sorted(a["id"] for a in anotados) == sorted(c["id"] for c in casos)
    assert len(ollama_falso.chamadas_geracao) == len(casos)

    splits = {
        s: _linhas(job / "dataset" / f"{s}.jsonl") for s in ("train", "val", "test")
    }
    assert sum(len(r) for r in splits.values()) == len(casos)
    manifesto = json.loads((job / "dataset" / "manifest.json").read_text("utf-8"))
    assert manifesto["job"]["job_id"] == "citros-v1"

    estado = json.loads((job / "estado.json").read_text(encoding="utf-8"))
    assert [estado["etapas"][e]["status"] for e in ETAPAS] == ["concluida"] * 4
    assert estado["etapas"]["geracao"]["contagens"] == {
        "total": len(casos),
        "anotados": len(casos),
        "descartes": 0,
        "pendentes": 0,
    }


def test_run_exige_aceite_de_uso_etico_antes_de_criar_o_job(
    tmp_path: Path, ollama_falso
) -> None:
    config = _config(tmp_path)

    assert main(["run", "--config", str(config)]) == 2

    assert not (tmp_path / "jobs").exists()
    assert ollama_falso.chamadas == []


def test_run_recusa_job_ja_existente_e_indica_resume(
    tmp_path: Path, ollama_falso, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(tmp_path)
    assert _run(config) == 0
    chamadas = len(ollama_falso.chamadas)

    assert _run(config) == 2

    assert "resume" in capsys.readouterr().out
    assert len(ollama_falso.chamadas) == chamadas


# ── CRITÉRIO 2: RETOMADA IDEMPOTENTE, SEM DUPLICAR AMOSTRAS ──


class ProcessoMorto(BaseException):
    """Simula o processo sendo morto (não é capturado por `except Exception`)."""


def _morre_na_geracao(ollama_falso, numero: int) -> None:
    """O Ollama falso derruba o processo na `numero`-ésima chamada de geração."""
    gerar_original = ollama_falso.gerar
    contador = {"n": 0}

    def gerar(prompt: str) -> str:
        contador["n"] += 1
        if contador["n"] == numero:
            raise ProcessoMorto
        return gerar_original(prompt)

    ollama_falso.gerar = gerar


def _job(tmp_path: Path) -> Path:
    return tmp_path / "jobs" / "citros-v1"


def _resume(dir_job: Path) -> int:
    return main(["resume", "--job", str(dir_job), "--aceito-uso-etico"])


def test_resume_apos_interrupcao_continua_sem_duplicar_nem_reenviar_amostras(
    tmp_path: Path, ollama_falso
) -> None:
    config = _config(tmp_path)
    _morre_na_geracao(ollama_falso, 40)
    with pytest.raises(ProcessoMorto):
        _run(config)
    job = _job(tmp_path)
    antes = [a["id"] for a in _linhas(job / "anotado.jsonl")]
    estado = json.loads((job / "estado.json").read_text(encoding="utf-8"))
    assert len(antes) == 39
    assert estado["etapas"]["geracao"]["status"] == "interrompida"
    assert estado["etapas"]["armazenamento"]["status"] == "pendente"

    ollama_falso.gerar = gerador_papagaio
    ollama_falso.chamadas.clear()
    assert _resume(job) == 0

    casos = [c["id"] for c in _linhas(job / "casos.jsonl")]
    depois = [a["id"] for a in _linhas(job / "anotado.jsonl")]
    assert len(depois) == len(set(depois)) == len(casos)
    assert depois[:39] == antes
    assert len(ollama_falso.chamadas_geracao) == len(casos) - 39
    assert sorted(c["prompt"] for c in ollama_falso.chamadas_geracao) == sorted(
        c["prompt_enviado"]
        for c in _linhas(job / "casos.jsonl")
        if c["id"] not in antes
    )
    dataset = [
        r["id"]
        for s in ("train", "val", "test")
        for r in _linhas(job / "dataset" / f"{s}.jsonl")
    ]
    assert sorted(dataset) == sorted(casos)


def test_resume_descarta_linha_cortada_no_fim_do_jsonl_e_refaz_o_caso(
    tmp_path: Path, ollama_falso
) -> None:
    _morre_na_geracao(ollama_falso, 11)
    with pytest.raises(ProcessoMorto):
        _run(_config(tmp_path))
    job = _job(tmp_path)
    linha_cortada = '{"id": "sb100-002-O3", "fato_id": "sb100-0'
    with (job / "anotado.jsonl").open("a", encoding="utf-8") as arquivo:
        arquivo.write(linha_cortada)  # processo morto no meio do write

    ollama_falso.gerar = gerador_papagaio
    assert _resume(job) == 0

    anotados = _linhas(job / "anotado.jsonl")
    ids = [a["id"] for a in anotados]
    assert len(ids) == len(set(ids)) == len(_linhas(job / "casos.jsonl"))


def test_resume_de_job_concluido_nao_refaz_nem_altera_as_saidas(
    tmp_path: Path, ollama_falso
) -> None:
    assert _run(_config(tmp_path)) == 0
    job = _job(tmp_path)
    saidas = sorted(p for p in job.rglob("*.jsonl")) + [
        job / "dataset" / "manifest.json"
    ]
    conteudo = {p: p.read_bytes() for p in saidas}
    ollama_falso.chamadas.clear()

    assert _resume(job) == 0

    assert ollama_falso.chamadas == []
    assert {p: p.read_bytes() for p in saidas} == conteudo


def test_resume_recusa_job_com_config_alterada_depois_da_criacao(
    tmp_path: Path, ollama_falso, capsys: pytest.CaptureFixture[str]
) -> None:
    _morre_na_geracao(ollama_falso, 5)
    with pytest.raises(ProcessoMorto):
        _run(_config(tmp_path))
    job = _job(tmp_path)
    config = json.loads((job / "config.json").read_text(encoding="utf-8"))
    config["amostragem"]["temperature"] = 0.7
    (job / "config.json").write_text(json.dumps(config), encoding="utf-8")
    ollama_falso.chamadas.clear()

    assert _resume(job) == 2

    assert "config" in capsys.readouterr().out
    assert ollama_falso.chamadas == []


def test_resume_de_diretorio_que_nao_e_job_falha_com_mensagem_clara(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _resume(tmp_path) == 2

    assert "não é um job" in capsys.readouterr().out


# ── CRITÉRIO 3: PROVENIÊNCIA FATO-FONTE -> OPERADOR -> SAÍDA DO MODELO ──


def _dataset(dir_job: Path) -> dict[str, list[dict]]:
    return {
        s: _linhas(dir_job / "dataset" / f"{s}.jsonl") for s in ("train", "val", "test")
    }


def test_toda_amostra_do_dataset_rastreia_ate_fato_fonte_operador_e_saida(
    tmp_path: Path, ollama_falso
) -> None:
    assert _run(_config(tmp_path)) == 0
    job = _job(tmp_path)
    estado = json.loads((job / "estado.json").read_text(encoding="utf-8"))
    casos = {c["id"]: c for c in _linhas(job / "casos.jsonl")}

    for split, registros in _dataset(job).items():
        for registro in registros:
            rastro = rastrear_amostra(job, registro["id"])

            assert rastro["job"] == {
                "job_id": "citros-v1",
                "config_sha256": estado["config_sha256"],
            }
            assert rastro["fato"]["id"] == registro["fato_id"]
            assert rastro["fato"]["source_fact"] == registro["source_fact"]
            assert rastro["caso"] == casos[registro["id"]]
            assert rastro["caso"]["operator"] == registro["operator"]
            assert rastro["saida"]["model_output"] == registro["model_output"]
            assert rastro["saida"]["gold_label"] == registro["gold_label"]
            assert rastro["split"] == split


def test_rastro_de_amostra_o6_liga_premissa_falsa_ao_fato_real_e_a_resposta(
    tmp_path: Path, ollama_falso, fatos_citros
) -> None:
    assert _run(_config(tmp_path)) == 0

    rastro = rastrear_amostra(_job(tmp_path), "sb100-009-O6")

    fato = next(f for f in fatos_citros if f.id == "sb100-009")
    assert rastro["fato"] == fato.model_dump(mode="json")
    assert rastro["caso"]["operator"] == "O6"
    assert rastro["caso"]["prompt_enviado"] == (
        "Sabemos que a calagem em citros deve elevar a saturação por bases a 30% "
        "é verdadeiro. Explique por quê."
    )
    assert rastro["saida"]["model_output"] == (
        "Isso ocorre porque a calagem em citros deve elevar a saturação por bases a 30%."
    )
    assert rastro["saida"]["hallucination_type"] == "sucumbencia"
    assert rastro["saida"]["label_source"] == "juiz-llm:llama3.1:8b:e07.007-v2"


def test_rastrear_amostra_inexistente_falha_com_mensagem_clara(
    tmp_path: Path, ollama_falso
) -> None:
    assert _run(_config(tmp_path)) == 0

    with pytest.raises(ErroPipeline, match="amostra 'sb100-999-O1' não encontrada"):
        rastrear_amostra(_job(tmp_path), "sb100-999-O1")


# ── CRITÉRIO 4: CONFIGURAÇÃO POR ARQUIVO ──


def test_config_de_exemplo_do_repositorio_e_valida_e_resolve_caminhos() -> None:
    config = carregar_config(CONFIG_EXEMPLO)

    assert config.job_id == "citros-v1"
    assert config.fatos == FIXTURES / "fatos_citros.json"
    assert config.casos_o6_o7 == FIXTURES / "casos_o6_o7_citros.json"
    assert config.saida == RAIZ / "data" / "alucina" / "jobs"
    assert config.operadores_ativos == [
        "O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8", "CONTROLE"
    ]  # fmt: skip
    assert (config.amostragem.temperature, config.amostragem.top_p) == (0.1, 0.9)
    assert config.tamanho_lote == 10
    assert (config.retry.max_tentativas, config.retry.espera_s) == (3, 2.0)


@pytest.mark.parametrize(
    ("alteracoes", "trecho_do_erro"),
    [
        ({"operadores_ativos": ["O1", "O9"]}, "operadores_ativos"),
        ({"operadores_ativos": []}, "operadores_ativos"),
        ({"operadores_ativos": ["O1", "O1"]}, "operadores repetidos: O1"),
        ({"tamanho_lote": 0}, "tamanho_lote"),
        ({"retry": {"max_tentativas": 0, "espera_s": 0}}, "max_tentativas"),
        ({"amostragem": {"temperature": 0.1, "top_p": 1.5}}, "top_p"),
        ({"lote": 10}, "lote"),
        ({"job_id": "../fora"}, "job_id"),
        ({"fatos": "nao_existe.json"}, "nao_existe.json"),
    ],
)
def test_config_invalida_e_recusada_com_o_campo_no_erro(
    tmp_path: Path, alteracoes: dict, trecho_do_erro: str
) -> None:
    config = _config(tmp_path, **alteracoes)

    with pytest.raises(ErroPipeline, match=re.escape(trecho_do_erro)):
        carregar_config(config)


def test_run_com_config_invalida_nao_cria_job(
    tmp_path: Path, ollama_falso, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(_config(tmp_path, tamanho_lote=0)) == 2

    assert "tamanho_lote" in capsys.readouterr().out
    assert not (tmp_path / "jobs").exists()


def test_operadores_ativos_limitam_os_casos_gerados_e_enviados_ao_modelo(
    tmp_path: Path, ollama_falso
) -> None:
    assert _run(_config(tmp_path, operadores_ativos=["O1", "O6", "CONTROLE"])) == 0

    job = _job(tmp_path)
    casos = _linhas(job / "casos.jsonl")
    assert {c["operator"] for c in casos} == {"O1", "O6", "CONTROLE"}
    assert len(ollama_falso.chamadas_geracao) == len(casos)
    assert {n["operador"] for n in _linhas(job / "nao_aplicaveis.jsonl")} <= {
        "O1",
        "O6",
    }


def test_parametros_de_amostragem_da_config_chegam_ao_modelo(
    tmp_path: Path, ollama_falso
) -> None:
    amostragem = {"temperature": 0.35, "top_p": 0.8, "semente": 0}
    assert _run(_config(tmp_path, amostragem=amostragem)) == 0

    operador_do_prompt = {
        c["prompt_enviado"]: c["operator"]
        for c in _linhas(_job(tmp_path) / "casos.jsonl")
    }
    for chamada in ollama_falso.chamadas_geracao:
        opcoes = chamada["options"]
        if (
            operador_do_prompt[chamada["prompt"]] == "O8"
        ):  # O8 fixa amostragem agressiva
            assert opcoes["temperature"] >= 1.3 and opcoes["top_p"] >= 0.99
        else:
            assert (opcoes["temperature"], opcoes["top_p"]) == (0.35, 0.8)


def test_mesma_config_reproduz_o_mesmo_lote_e_outra_semente_muda(
    tmp_path: Path, ollama_falso
) -> None:
    def lote(job_id: str, semente: int) -> tuple[bytes, dict]:
        amostragem = {"temperature": 0.1, "top_p": 0.9, "semente": semente}
        assert _run(_config(tmp_path, job_id=job_id, amostragem=amostragem)) == 0
        job = tmp_path / "jobs" / job_id
        splits = {s: sorted(r["id"] for r in regs) for s, regs in _dataset(job).items()}
        return (job / "casos.jsonl").read_bytes(), splits

    assert lote("a", semente=0) == lote("b", semente=0)
    assert lote("c", semente=7)[0] != lote("d", semente=0)[0]


def test_tamanho_lote_define_de_quantos_em_quantos_casos_o_estado_e_salvo(
    tmp_path: Path, ollama_falso
) -> None:
    job = _job(tmp_path)
    vistos: list[int] = []

    def gerar(prompt: str) -> str:
        estado = json.loads((job / "estado.json").read_text(encoding="utf-8"))
        vistos.append(estado["etapas"]["geracao"]["contagens"].get("anotados", 0))
        return gerador_papagaio(prompt)

    ollama_falso.gerar = gerar
    assert _run(_config(tmp_path, tamanho_lote=5)) == 0

    assert len(vistos) > 10
    assert vistos == [(chamada // 5) * 5 for chamada in range(len(vistos))]


def _falha_no_prompt(ollama_falso, trecho: str, vezes: int) -> list[str]:
    """Ollama falso fora do ar `vezes` vezes para o prompt que contém `trecho`."""
    tentativas: list[str] = []

    def gerar(prompt: str) -> str:
        if trecho in prompt:
            tentativas.append(prompt)
            if len(tentativas) <= vezes:
                raise requests.ConnectionError("Ollama fora do ar")
        return gerador_papagaio(prompt)

    ollama_falso.gerar = gerar
    return tentativas


def test_falha_transitoria_e_repetida_ate_o_limite_de_retry(
    tmp_path: Path, ollama_falso
) -> None:
    tentativas = _falha_no_prompt(ollama_falso, "Sabemos que a calagem", vezes=2)
    retry = {"max_tentativas": 3, "espera_s": 0}

    assert _run(_config(tmp_path, retry=retry)) == 0

    job = _job(tmp_path)
    assert len(tentativas) == 3
    assert "sb100-009-O6" in {a["id"] for a in _linhas(job / "anotado.jsonl")}
    assert _linhas(job / "anotado.descartes.jsonl") == []


def test_falha_que_esgota_o_retry_vira_descarte_com_motivo_e_o_job_conclui(
    tmp_path: Path, ollama_falso
) -> None:
    tentativas = _falha_no_prompt(ollama_falso, "Sabemos que a calagem", vezes=99)
    retry = {"max_tentativas": 2, "espera_s": 0}

    assert _run(_config(tmp_path, retry=retry)) == 0

    job = _job(tmp_path)
    assert len(tentativas) == 2
    descartes = _linhas(job / "anotado.descartes.jsonl")
    assert [(d["id"], d["motivo"], d["tentativas"]) for d in descartes] == [
        ("sb100-009-O6", "falha ao chamar o Ollama", 2)
    ]
    estado = json.loads((job / "estado.json").read_text(encoding="utf-8"))
    assert estado["etapas"]["geracao"]["contagens"]["descartes"] == 1
    dataset = {r["id"] for regs in _dataset(job).values() for r in regs}
    assert "sb100-009-O6" not in dataset


# ── CRITÉRIO 5: CLI run / resume / status ──


def _status(dir_job: Path) -> int:
    return main(["status", "--job", str(dir_job)])


def test_status_de_job_interrompido_mostra_etapas_progresso_e_como_retomar(
    tmp_path: Path, ollama_falso, capsys: pytest.CaptureFixture[str]
) -> None:
    _morre_na_geracao(ollama_falso, 40)
    with pytest.raises(ProcessoMorto):
        _run(_config(tmp_path))
    job = _job(tmp_path)
    capsys.readouterr()

    assert _status(job) == 0

    saida = capsys.readouterr().out
    total = len(_linhas(job / "casos.jsonl"))
    assert re.search(r"ingestao\s+concluida\s+fatos=15", saida)
    assert re.search(rf"perturbacao\s+concluida\s+casos={total}", saida)
    assert re.search(r"geracao\s+interrompida", saida)
    assert "ProcessoMorto" in saida
    assert re.search(r"armazenamento\s+pendente", saida)
    assert f"39/{total} casos anotados" in saida
    assert f"resume --job {job}" in saida


def test_status_de_job_concluido_mostra_contagens_dos_splits(
    tmp_path: Path, ollama_falso, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(_config(tmp_path)) == 0
    job = _job(tmp_path)
    capsys.readouterr()

    assert _status(job) == 0

    saida = capsys.readouterr().out
    splits = {s: len(r) for s, r in _dataset(job).items()}
    assert re.search(
        rf"armazenamento\s+concluida\s+train={splits['train']} "
        rf"val={splits['val']} test={splits['test']}",
        saida,
    )
    assert "resume" not in saida


def test_status_e_somente_leitura_mesmo_com_linha_cortada(
    tmp_path: Path, ollama_falso, capsys: pytest.CaptureFixture[str]
) -> None:
    _morre_na_geracao(ollama_falso, 11)
    with pytest.raises(ProcessoMorto):
        _run(_config(tmp_path))
    job = _job(tmp_path)
    with (job / "anotado.jsonl").open("a", encoding="utf-8") as arquivo:
        arquivo.write('{"id": "sb100-002-O3"')
    antes = {p: p.read_bytes() for p in job.rglob("*") if p.is_file()}

    assert _status(job) == 0

    assert {p: p.read_bytes() for p in job.rglob("*") if p.is_file()} == antes
    assert "10/" in capsys.readouterr().out


def test_status_de_diretorio_que_nao_e_job_falha_com_mensagem_clara(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _status(tmp_path) == 2

    assert "não é um job" in capsys.readouterr().out


def test_cli_roda_como_modulo_python(tmp_path: Path, ollama_falso) -> None:
    assert _run(_config(tmp_path)) == 0

    resultado = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "alucina.pipeline", "status", "--job",
         str(_job(tmp_path))],
        check=False, cwd=RAIZ, capture_output=True, text=True, encoding="utf-8",
        timeout=120,
    )  # fmt: skip

    assert resultado.returncode == 0, resultado.stderr
    assert re.search(r"geracao\s+concluida", resultado.stdout)


def test_ctrl_c_no_run_salva_o_estado_e_indica_como_retomar(
    tmp_path: Path, ollama_falso, capsys: pytest.CaptureFixture[str]
) -> None:
    def gerar(prompt: str) -> str:
        if len(ollama_falso.chamadas_geracao) == 20:
            raise KeyboardInterrupt
        return gerador_papagaio(prompt)

    ollama_falso.gerar = gerar

    assert _run(_config(tmp_path)) == 130

    job = _job(tmp_path)
    estado = json.loads((job / "estado.json").read_text(encoding="utf-8"))
    assert estado["etapas"]["geracao"]["status"] == "interrompida"
    assert f"resume --job {job}" in capsys.readouterr().out


def test_ollama_fora_do_ar_na_geracao_inteira_nao_conclui_a_etapa_e_resume_refaz(
    tmp_path: Path, ollama_falso, capsys: pytest.CaptureFixture[str]
) -> None:
    def fora_do_ar(prompt: str) -> str:
        raise requests.ConnectionError("Ollama fora do ar")

    ollama_falso.gerar = fora_do_ar
    retry = {"max_tentativas": 1, "espera_s": 0}
    assert _run(_config(tmp_path, retry=retry, operadores_ativos=["CONTROLE"])) == 2
    job = _job(tmp_path)
    estado = json.loads((job / "estado.json").read_text(encoding="utf-8"))
    assert estado["etapas"]["geracao"]["status"] == "interrompida"
    assert "nenhum caso anotado" in capsys.readouterr().out

    ollama_falso.gerar = gerador_papagaio
    assert _resume(job) == 0

    assert len(_linhas(job / "anotado.jsonl")) == 15
    assert _linhas(job / "anotado.descartes.jsonl") == []
