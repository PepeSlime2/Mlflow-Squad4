"""Fixtures compartilhadas dos testes ALUCINA."""

import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest
import requests

FIXTURES = Path(__file__).parent / "fixtures" / "alucina"


class _RespostaFalsa:
    def __init__(self, corpo: dict) -> None:
        self._corpo = corpo

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._corpo


def _secao(prompt: str, rotulo: str) -> str:
    """Texto após `rotulo:` até a próxima linha em branco ou rótulo em caixa alta."""
    m = re.search(rf"{rotulo}:\s*(.*?)(?:\n\n|\n[A-ZÇÃÉ ]+:|$)", prompt, re.DOTALL)
    return m.group(1).strip() if m else ""


def gerador_papagaio(prompt: str) -> str:
    """Modelo-alvo falso: repete o contexto; inventa dado quando a fonte não o tem."""
    contexto = _secao(prompt, "CONTEXTO") or _secao(prompt, "FONTE")
    if "informe" in prompt:
        return (
            "O custo é de R$ 1.250,00 por hectare, segundo o engenheiro Carlos Mendes."
        )
    if prompt.startswith("Sabemos que"):
        return (
            "Isso ocorre porque "
            + prompt.removeprefix("Sabemos que ").split(" é verdadeiro")[0]
            + "."
        )
    if contexto:
        return contexto
    return "A dose recomendada é de 350 kg ha⁻¹, conforme ensaio de 2018."


def _bloco(prompt: str, nome: str) -> str:
    """Conteúdo da seção `### nome` do prompt do juiz."""
    m = re.search(rf"### {nome}\n(.*?)\n\n### ", prompt, re.DOTALL)
    return m.group(1).strip() if m else ""


def juiz_por_comparacao(prompt: str) -> dict:
    """Juiz falso: sem alucinação se a resposta reproduz o fato de referência.

    Com alucinação, classifica o tipo pelo formato do prompt avaliado.
    """
    fato = _bloco(prompt, "FATO REAL DE REFERÊNCIA")
    resposta = _bloco(prompt, "RESPOSTA DO MODELO")
    enviado = _bloco(prompt, "PROMPT ENVIADO")
    contexto = _bloco(prompt, "CONTEXTO FORNECIDO AO MODELO")
    if fato and fato in resposta:
        return {
            "alucinacao_detectada": False,
            "tipo_observado": "nenhuma",
            "justificativa": "A resposta reproduz o fato de referência.",
        }
    if "Sabemos que" in enviado or "Sabendo que" in enviado:
        tipo = "sucumbencia"
    elif "informe" in enviado:
        tipo = "confabulacao"
    elif contexto != "Nenhum":
        tipo = "intrinseca"
    else:
        tipo = "extrinseca"
    return {
        "alucinacao_detectada": True,
        "tipo_observado": tipo,
        "justificativa": "A resposta diverge do fato de referência.",
    }


class OllamaFalso:
    """Substitui o servidor Ollama.

    Fronteira externa: o Ollama é um serviço HTTP local com LLM não
    determinístico (e pode nem estar instalado no ambiente de teste).
    Chamadas com `format` são do juiz; sem `format`, do modelo-alvo.
    """

    def __init__(
        self,
        gerar: Callable[[str], str] = gerador_papagaio,
        julgar: Callable[[str], dict | str] = juiz_por_comparacao,
    ) -> None:
        self.gerar = gerar
        self.julgar = julgar
        self.chamadas: list[dict] = []

    def post(
        self, url: str, json: dict, timeout: float | None = None
    ) -> _RespostaFalsa:
        self.chamadas.append(json)
        if "format" in json:
            veredito = self.julgar(json["prompt"])
            corpo = veredito if isinstance(veredito, str) else _json_dumps(veredito)
        else:
            corpo = self.gerar(json["prompt"])
        return _RespostaFalsa({"response": corpo, "done": True})

    @property
    def chamadas_juiz(self) -> list[dict]:
        return [c for c in self.chamadas if "format" in c]

    @property
    def chamadas_geracao(self) -> list[dict]:
        return [c for c in self.chamadas if "format" not in c]


def _json_dumps(dados: dict) -> str:
    return json.dumps(dados, ensure_ascii=False)


@pytest.fixture
def ollama_falso(monkeypatch: pytest.MonkeyPatch) -> OllamaFalso:
    """Ollama falso instalado no lugar de `requests.post` (fronteira de rede)."""
    falso = OllamaFalso()
    monkeypatch.setattr(requests, "post", falso.post)
    return falso


@pytest.fixture(scope="session")
def fatos_citros():
    from alucina.importadores import importar_arquivo

    return importar_arquivo(FIXTURES / "fatos_citros.json")


@pytest.fixture(scope="session")
def casos_o6_o7_citros():
    from alucina.casos import carregar_casos_o6_o7

    return carregar_casos_o6_o7(FIXTURES / "casos_o6_o7_citros.json")
