"""Catálogo de eventos do monitoramento do FAQ (registro único, critério 1).

Todo evento aceito pela coleta está aqui, com origem, gatilho, campos, tipos
e obrigatoriedade. A documentação (FAQ_MONITORAMENTO.md) descreve o mesmo
catálogo e um teste confere que os dois não divergem.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ── VERSÃO E ORIGEM ──

VERSAO_SCHEMA_ATUAL = 1
VERSOES_SCHEMA_ACEITAS: tuple[int, ...] = (1,)

ORIGEM_FRONT = "front"
ORIGEM_BACK = "back"

ESCOPO_USUARIO = "usuario"
ESCOPO_GLOBAL = "global"
ESCOPOS: tuple[str, ...] = (ESCOPO_USUARIO, ESCOPO_GLOBAL)

TipoCampo = str  # "uuid" | "evento" | "inteiro" | "booleano" | "enum" | "hash" | "data" | "texto"


@dataclass(frozen=True)
class CampoEvento:
    tipo: TipoCampo
    obrigatorio: bool = True
    valores: tuple[str, ...] = ()
    minimo: int | None = None
    maximo: int | None = None
    descricao: str = ""


@dataclass(frozen=True)
class EspecificacaoEvento:
    origem: str
    gatilho: str
    campos: dict[str, CampoEvento] = field(default_factory=dict)


# ── CAMPOS ──

CAMPOS_COMUNS: dict[str, CampoEvento] = {
    "evento_id": CampoEvento("uuid", descricao="id único do evento (idempotência)"),
    "evento": CampoEvento("evento", descricao="nome do evento no catálogo"),
    "versao_schema": CampoEvento("inteiro", minimo=1, descricao="versão do schema"),
    "escopo": CampoEvento("enum", valores=ESCOPOS, descricao="origem do FAQ"),
    "sessao_faq_id": CampoEvento("uuid", descricao="uma abertura do modal"),
    "ocorrido_em": CampoEvento("data", descricao="instante ISO-8601 com fuso"),
}

_QUANTIDADE = CampoEvento("inteiro", minimo=0, maximo=100, descricao="itens exibidos")
_LISTA_VAZIA = CampoEvento("booleano", descricao="lista sem perguntas")

CODIGOS_ERRO_FRONT: tuple[str, ...] = (
    "rede",
    "http_4xx",
    "http_5xx",
    "resposta_invalida",
    "timeout",
)
CODIGOS_ERRO_BACK: tuple[str, ...] = ("erro_banco", "erro_interno")

MAX_DURACAO_MS = 3_600_000
MAX_TEXTO_PERGUNTA = 2000

# ── EVENTOS ──

EVENTOS: dict[str, EspecificacaoEvento] = {
    "faq_aberto": EspecificacaoEvento(
        ORIGEM_FRONT, "clique no botão Perguntas Frequentes (modal aberto)"
    ),
    "faq_lista_servida": EspecificacaoEvento(
        ORIGEM_BACK,
        "GET /faq/perguntas respondeu 200",
        {"quantidade_itens": _QUANTIDADE, "lista_vazia": _LISTA_VAZIA},
    ),
    "faq_lista_falhou_servidor": EspecificacaoEvento(
        ORIGEM_BACK,
        "erro ao montar a lista em GET /faq/perguntas",
        {"codigo_erro": CampoEvento("enum", valores=CODIGOS_ERRO_BACK)},
    ),
    "faq_lista_carregada": EspecificacaoEvento(
        ORIGEM_FRONT,
        "lista recebida e exibida no modal",
        {"quantidade_itens": _QUANTIDADE, "lista_vazia": _LISTA_VAZIA},
    ),
    "faq_lista_falhou": EspecificacaoEvento(
        ORIGEM_FRONT,
        "erro de rede, HTTP ou formato ao carregar a lista",
        {"codigo_erro": CampoEvento("enum", valores=CODIGOS_ERRO_FRONT)},
    ),
    "faq_pergunta_selecionada": EspecificacaoEvento(
        ORIGEM_FRONT,
        "clique numa pergunta do modal (ela é enviada ao chat)",
        {
            "pergunta_id": CampoEvento("hash", descricao="HMAC do texto normalizado"),
            "posicao": CampoEvento("inteiro", obrigatorio=False, minimo=1, maximo=100),
            "texto_pergunta": CampoEvento(
                "texto",
                obrigatorio=False,
                maximo=MAX_TEXTO_PERGUNTA,
                descricao="só gravado com FAQ_MONITORAMENTO_GUARDAR_TEXTO_PERGUNTA",
            ),
        },
    ),
    "faq_fechado": EspecificacaoEvento(
        ORIGEM_FRONT,
        "modal fechado (Esc, X, clique fora ou seleção de pergunta)",
        {
            "duracao_ms": CampoEvento(
                "inteiro", obrigatorio=False, minimo=0, maximo=MAX_DURACAO_MS
            ),
            "motivo": CampoEvento(
                "enum", obrigatorio=False, valores=("fechar", "selecao")
            ),
        },
    ),
}

EVENTOS_FRONT: tuple[str, ...] = tuple(
    nome for nome, esp in EVENTOS.items() if esp.origem == ORIGEM_FRONT
)


def campos_do_catalogo() -> frozenset[str]:
    """Todos os campos que algum evento do catálogo aceita."""
    especificos = {c for esp in EVENTOS.values() for c in esp.campos}
    return frozenset(CAMPOS_COMUNS) | frozenset(especificos)


def campos_obrigatorios() -> frozenset[str]:
    """Campos sem os quais nenhum evento é aceito (não podem sair da allowlist)."""
    obrigatorios = {
        nome
        for esp in EVENTOS.values()
        for nome, campo in esp.campos.items()
        if campo.obrigatorio
    }
    return frozenset(CAMPOS_COMUNS) | frozenset(obrigatorios)
