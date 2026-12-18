"""Fixtures compartilhadas dos testes ALUCINA."""

import json
import os
import re

# Isola os testes do banco real: `database.py` cria o engine na importação a
# partir do `.env` (Postgres). Com DATABASE_URL vazio e CHAT_DB_PATH em memória,
# nenhum teste consegue tocar o banco de produção (load_dotenv não sobrescreve
# variáveis já definidas).
os.environ["DATABASE_URL"] = ""
os.environ["CHAT_DB_PATH"] = ":memory:"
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


# ── RECADASTRAMENTO (E07.026) ──

FIXTURES_RECADASTRO = Path(__file__).parent / "fixtures" / "recadastramento"


@pytest.fixture(scope="session")
def perguntas_por_perfil() -> dict[str, list[str]]:
    dados = json.loads(
        (FIXTURES_RECADASTRO / "perguntas_por_perfil.json").read_text(encoding="utf-8")
    )
    return {k: v for k, v in dados.items() if not k.startswith("_")}


@pytest.fixture
def engine_recadastro():
    """Banco SQLite real em memória com o schema de produção.

    Não é mock: as tabelas vêm de `database.Base` (as mesmas do Postgres) e
    `StaticPool` mantém uma única conexão para a memória ser compartilhada
    entre a sessão do teste e as requisições do TestClient.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool

    import database

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    database.Base.metadata.create_all(bind=engine)
    yield engine
    engine.dispose()


@pytest.fixture
def sessao_recadastro(engine_recadastro):
    from sqlalchemy.orm import sessionmaker

    fabrica = sessionmaker(bind=engine_recadastro, autoflush=False, future=True)
    with fabrica() as db:
        yield db


@pytest.fixture
def semear_conversa(sessao_recadastro):
    """Cria usuário e conversa com perguntas e respostas, como o chat grava.

    As respostas do assistente e o título contêm termos de outros perfis de
    propósito: servem para provar que o recadastramento não os lê.
    """
    from database import Conversa, Mensagem, Usuario

    def _semear(
        email: str,
        perguntas: list[str],
        profile: str = "visitante",
        usuario: Usuario | None = None,
    ) -> tuple[Usuario, Conversa]:
        if usuario is None:
            usuario = Usuario(
                nome=email.split("@")[0].replace(".", " ").title(),
                email=email,
                senha_hash="hash-de-teste-nao-usado",
            )
            sessao_recadastro.add(usuario)
            sessao_recadastro.flush()
        conversa = Conversa(
            usuario_id=usuario.id,
            titulo="Consultoria sobre fiscalização e meu pomar",
            profile=profile,
        )
        sessao_recadastro.add(conversa)
        sessao_recadastro.flush()
        for pergunta in perguntas:
            sessao_recadastro.add(
                Mensagem(conversa_id=conversa.id, role="user", content=pergunta)
            )
            sessao_recadastro.add(
                Mensagem(
                    conversa_id=conversa.id,
                    role="assistant",
                    content="Conforme o Boletim 100, a visita técnica e o laudo da "
                    "consultoria devem seguir a legislação e o experimento.",
                    referencias_json='["Boletim 100 - nossos clientes"]',
                )
            )
        sessao_recadastro.commit()
        return usuario, conversa

    return _semear


# ── FAQ (E07.027) ──

FIXTURES_FAQ = Path(__file__).parent / "fixtures" / "faq"
SALT_FAQ_TESTE = "salt-de-teste-faq-com-mais-de-32-caracteres"


@pytest.fixture(scope="session")
def historico_citros() -> dict:
    return json.loads(
        (FIXTURES_FAQ / "historico_citros.json").read_text(encoding="utf-8")
    )


@pytest.fixture
def config_faq() -> dict:
    """Configuração vigente do teste (troca-se `config_faq["atual"]`)."""
    from faq.configuracao import ConfiguracaoFaqMonitoramento

    return {"atual": ConfiguracaoFaqMonitoramento(salt_id_usuario=SALT_FAQ_TESTE)}


@pytest.fixture
def cliente_faq(engine_recadastro, config_faq):
    """App de teste com o router real do FAQ, sem importar o `api.py` principal
    (que carrega os modelos de embedding de `rag_core`)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import sessionmaker

    import database
    import faq.modelos  # noqa: F401  (registra as tabelas do FAQ)
    from faq.api import router
    from faq.configuracao import obter_configuracao

    database.Base.metadata.create_all(bind=engine_recadastro)
    fabrica = sessionmaker(bind=engine_recadastro, autoflush=False, future=True)

    def _db():
        with fabrica() as db:
            yield db

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[database.get_db] = _db
    app.dependency_overrides[obter_configuracao] = lambda: config_faq["atual"]
    return TestClient(app)
