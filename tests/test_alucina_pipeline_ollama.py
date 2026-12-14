"""Integração do pipeline ALUCINA com o Ollama REAL (E07.010).

Fora da suíte padrão (`pytest.ini`: `-m "not ollama"`). Para rodar:

    ollama serve                      # se ainda não estiver no ar
    .venv/Scripts/python -m pytest -m ollama -v

Sem mocks: a CLI roda em subprocesso, chama o Ollama de verdade (modelo
`OLLAMA_MODEL`, padrão llama3.1:8b) e é morta à força no meio da geração,
como numa queda real. Duração típica: 1 a 2 minutos.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

from alucina.pipeline import rastrear_amostra
from alucina_operadores import OLLAMA_MODEL, OLLAMA_URL

pytestmark = pytest.mark.ollama

RAIZ = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).parent / "fixtures" / "alucina"
N_FATOS = 4
OPERADORES = ["O2", "CONTROLE"]
TOTAL_CASOS = N_FATOS * len(OPERADORES)
MATAR_COM = 3  # casos gravados no disco quando o processo é morto
LIMITE_S = 600


@pytest.fixture(scope="module")
def ollama_no_ar() -> None:
    """Falha (não pula) se o Ollama ou o modelo não estiverem disponíveis."""
    url_tags = OLLAMA_URL.rsplit("/api/", 1)[0] + "/api/tags"
    try:
        modelos = requests.get(url_tags, timeout=5).json().get("models", [])
    except requests.RequestException as exc:
        pytest.fail(
            f"Ollama não responde em {url_tags} ({exc}). Suba com 'ollama serve'."
        )
    nomes = {m.get("name") for m in modelos}
    if OLLAMA_MODEL not in nomes:
        pytest.fail(
            f"modelo '{OLLAMA_MODEL}' ausente no Ollama ({sorted(nomes)}). "
            f"Rode 'ollama pull {OLLAMA_MODEL}'."
        )


def _cli(*args: str) -> list[str]:
    return [sys.executable, "-X", "utf8", "-m", "alucina.pipeline", *args]


def _linhas(caminho: Path) -> list[dict]:
    return [
        json.loads(linha)
        for linha in caminho.read_text(encoding="utf-8").splitlines()
        if linha.strip()
    ]


def _completas(caminho: Path) -> int:
    return caminho.read_bytes().count(b"\n") if caminho.exists() else 0


def test_job_real_morto_no_meio_e_retomado_conclui_sem_duplicar(
    tmp_path: Path, ollama_no_ar: None
) -> None:
    # Lote pequeno com fatos reais de citros (os 4 primeiros do Boletim 100).
    fatos = json.loads((FIXTURES / "fatos_citros.json").read_text(encoding="utf-8"))
    arquivo_fatos = tmp_path / "fatos.json"
    arquivo_fatos.write_text(json.dumps(fatos[:N_FATOS], ensure_ascii=False), "utf-8")
    config = tmp_path / "job.json"
    config.write_text(
        json.dumps(
            {
                "job_id": "integracao-ollama",
                "fatos": str(arquivo_fatos),
                "saida": str(tmp_path / "jobs"),
                "operadores_ativos": OPERADORES,
                "tamanho_lote": 2,
                "retry": {"max_tentativas": 3, "espera_s": 2.0},
                "modelo": OLLAMA_MODEL,
                "url_ollama": OLLAMA_URL,
            }
        ),
        encoding="utf-8",
    )
    job = tmp_path / "jobs" / "integracao-ollama"
    anotado = job / "anotado.jsonl"

    # 1. run em subprocesso, morto à força com MATAR_COM casos no disco.
    processo = subprocess.Popen(
        _cli("run", "--config", str(config), "--aceito-uso-etico"),
        cwd=RAIZ,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        prazo = time.monotonic() + LIMITE_S
        while _completas(anotado) < MATAR_COM:
            assert processo.poll() is None, "o run terminou antes de ser morto"
            assert time.monotonic() < prazo, "geração real lenta demais"
            time.sleep(0.2)
    finally:
        processo.kill()  # queda real: sem chance de gravar o estado
        processo.wait(timeout=30)
    antes = anotado.read_bytes()
    feitos_antes = antes.count(b"\n")
    assert MATAR_COM <= feitos_antes < TOTAL_CASOS

    estado = json.loads((job / "estado.json").read_text(encoding="utf-8"))
    assert estado["etapas"]["geracao"]["status"] == "em_andamento"
    assert estado["etapas"]["armazenamento"]["status"] == "pendente"

    # 2. status mostra o progresso real e como retomar.
    status = subprocess.run(
        _cli("status", "--job", str(job)),
        cwd=RAIZ, capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip
    assert status.returncode == 0, status.stderr
    assert f"{_completas(anotado)}/{TOTAL_CASOS} casos anotados" in status.stdout
    assert "resume --job" in status.stdout

    # 3. resume conclui o job chamando o modelo só para o que faltava.
    resume = subprocess.run(
        _cli("resume", "--job", str(job), "--aceito-uso-etico"),
        cwd=RAIZ, capture_output=True, text=True, encoding="utf-8", check=False,
        timeout=LIMITE_S,
    )  # fmt: skip
    assert resume.returncode == 0, resume.stdout + resume.stderr

    registros = _linhas(anotado)
    ids = [r["id"] for r in registros]
    casos = [c["id"] for c in _linhas(job / "casos.jsonl")]
    assert len(ids) == len(set(ids)) == TOTAL_CASOS
    assert sorted(ids) == sorted(casos)
    assert anotado.read_bytes().startswith(antes)  # nada regravado

    # 4. Saídas reais do modelo e do juiz, válidas e rastreáveis.
    for registro in registros:
        assert registro["model_output"].strip()
        assert registro["gold_label"] in (0, 1)
        assert registro["modelo_gerador"] == OLLAMA_MODEL
        assert registro["label_source"].startswith(f"juiz-llm:{OLLAMA_MODEL}:")
        assert registro["judge_justificativa"].strip()
    dataset = [
        r["id"]
        for split in ("train", "val", "test")
        for r in _linhas(job / "dataset" / f"{split}.jsonl")
    ]
    assert sorted(dataset) == sorted(casos)
    manifesto = json.loads((job / "dataset" / "manifest.json").read_text("utf-8"))
    assert manifesto["job"]["job_id"] == "integracao-ollama"

    rastro = rastrear_amostra(job, f"{fatos[0]['id']}-CONTROLE")
    assert rastro["fato"]["source_fact"] == fatos[0]["source_fact"]
    assert rastro["saida"]["model_output"] == next(
        r["model_output"] for r in registros if r["id"] == rastro["caso"]["id"]
    )
    assert rastro["split"] in ("train", "val", "test")

    # 5. resume de job concluído não chama o modelo de novo.
    final = anotado.read_bytes()
    de_novo = subprocess.run(
        _cli("resume", "--job", str(job), "--aceito-uso-etico"),
        cwd=RAIZ, capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip
    assert de_novo.returncode == 0
    assert "etapa geracao" not in de_novo.stdout
    assert anotado.read_bytes() == final
