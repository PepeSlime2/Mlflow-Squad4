"""Regras aprovadas do recadastramento de perfil (registro único).

Tudo o que decide se um perfil pode ser sugerido vive aqui: perfis de
destino, transições permitidas, limiares configuráveis e a regra ativa.
Decisões técnicas em `RECADASTRAMENTO.md`.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from recadastramento.palavras_chave import PALAVRAS_CHAVE, VERSAO_REGRAS

# ── PERFIS E CAMPOS ──

PERFIL_VISITANTE = "visitante"
PERFIS_DESTINO: tuple[str, ...] = tuple(PALAVRAS_CHAVE)
PERFIS_VALIDOS: tuple[str, ...] = (*PERFIS_DESTINO, PERFIL_VISITANTE)

CAMPOS_ATUALIZAVEIS: tuple[str, ...] = ("perfil",)
CAMPOS_INCLUIVEIS: tuple[str, ...] = ()

REGRA_ATIVA = "predominancia_palavras_chave"

# ── STATUS ──

STATUS_SUGERIDO = "SUGERIDO"
STATUS_SEM_ALTERACAO = "SEM_ALTERACAO"
STATUS_DADOS_INSUFICIENTES = "DADOS_INSUFICIENTES"
STATUS_INDEFINIDO = "INDEFINIDO"
STATUS_EM_CARENCIA = "EM_CARENCIA"
STATUS_AVALIACAO: tuple[str, ...] = (
    STATUS_SUGERIDO,
    STATUS_SEM_ALTERACAO,
    STATUS_DADOS_INSUFICIENTES,
    STATUS_INDEFINIDO,
    STATUS_EM_CARENCIA,
)

# ── CONFIGURAÇÃO ──

VARIAVEIS_DE_AMBIENTE: dict[str, str] = {
    "RECADASTRO_MIN_PERGUNTAS": "min_perguntas",
    "RECADASTRO_MIN_OCORRENCIAS": "min_ocorrencias",
    "RECADASTRO_PROPORCAO_MINIMA": "proporcao_minima",
    "RECADASTRO_MAX_PERGUNTAS": "max_perguntas",
    "RECADASTRO_CARENCIA_PERGUNTAS": "carencia_perguntas",
    "RECADASTRO_REVISAO_GESTOR": "revisao_gestor",
}


@dataclass(frozen=True)
class ConfiguracaoRecadastro:
    """Limiares da regra ativa. Os padrões estão em `RECADASTRAMENTO.md`."""

    min_perguntas: int = 3
    min_ocorrencias: int = 2
    proporcao_minima: float = 0.6
    max_perguntas: int = 20
    carencia_perguntas: int = 10
    revisao_gestor: bool = False

    @classmethod
    def do_ambiente(cls) -> ConfiguracaoRecadastro:
        """Lê as variáveis `RECADASTRO_*`; ausentes ficam com o padrão."""
        valores: dict[str, object] = {}
        for variavel, campo in VARIAVEIS_DE_AMBIENTE.items():
            bruto = (os.getenv(variavel) or "").strip()
            if not bruto:
                continue
            padrao = getattr(cls, campo)
            if isinstance(padrao, bool):
                valores[campo] = bruto.lower() in ("1", "true", "sim", "yes")
            elif isinstance(padrao, int):
                valores[campo] = int(bruto)
            else:
                valores[campo] = float(bruto)
        return cls(**valores)


# ── TRANSIÇÕES ──

TRANSICOES_PERMITIDAS: dict[str, frozenset[str]] = {
    origem: frozenset(destino for destino in PERFIS_DESTINO if destino != origem)
    for origem in PERFIS_VALIDOS
}


def transicao_permitida(origem: str, destino: str) -> bool:
    """`visitante` vai para qualquer perfil; nenhum perfil volta para `visitante`."""
    return destino in TRANSICOES_PERMITIDAS.get(origem, frozenset())


# ── PALAVRAS-CHAVE ──


def _normalizar(texto: str) -> str:
    """Minúsculas, sem acentos e com espaços simples."""
    sem_acento = "".join(
        c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c)
    )
    return " ".join(sem_acento.lower().split())


def _compilar_termo(termo: str) -> re.Pattern[str]:
    """Termo com fronteira de palavra, plural simples e espaços flexíveis."""
    partes = [re.escape(p) for p in _normalizar(termo).split()]
    return re.compile(r"\b" + r"\s+".join(partes) + r"(?:s|es)?\b")


_TERMOS_COMPILADOS: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    perfil: tuple((termo, _compilar_termo(termo)) for termo in termos)
    for perfil, termos in PALAVRAS_CHAVE.items()
}


def contar_termos(
    perguntas: Sequence[str],
) -> tuple[dict[str, int], dict[str, tuple[str, ...]], int]:
    """Conta, por perfil, quantas perguntas distintas têm algum termo dele.

    Retorna (pontuação, termos encontrados por perfil, nº de perguntas com
    algum termo). Perfis sem ocorrência ficam fora dos dicionários. O texto
    das perguntas não sai desta função.
    """
    pontuacao: dict[str, int] = {}
    termos: dict[str, list[str]] = {}
    com_termo = 0
    for pergunta in perguntas:
        normalizada = _normalizar(pergunta)
        achou_algum = False
        for perfil, compilados in _TERMOS_COMPILADOS.items():
            encontrados = [t for t, padrao in compilados if padrao.search(normalizada)]
            if not encontrados:
                continue
            achou_algum = True
            pontuacao[perfil] = pontuacao.get(perfil, 0) + 1
            lista = termos.setdefault(perfil, [])
            lista.extend(t for t in encontrados if t not in lista)
        com_termo += achou_algum
    return pontuacao, {p: tuple(t) for p, t in termos.items()}, com_termo


# ── CLASSIFICAÇÃO ──


@dataclass(frozen=True)
class ResultadoClassificacao:
    status: str
    perfil_atual: str
    perfil_sugerido: str | None
    pontuacao: dict[str, int]
    termos: dict[str, tuple[str, ...]]
    perguntas_analisadas: int
    regra: str = REGRA_ATIVA
    versao_regras: str = VERSAO_REGRAS

    @property
    def termos_do_sugerido(self) -> tuple[str, ...]:
        return self.termos.get(self.perfil_sugerido or "", ())


@dataclass(frozen=True)
class _Contexto:
    perfil_atual: str
    perguntas_analisadas: int
    pontuacao: dict[str, int]
    com_termo: int
    perguntas_desde_recusa: Mapping[str, int]
    config: ConfiguracaoRecadastro
    ranking: list[tuple[str, int]] = field(default_factory=list)

    @property
    def lider(self) -> str | None:
        return self.ranking[0][0] if self.ranking else None


# Cada verificação devolve um status que encerra a avaliação, ou None para
# seguir. A ordem é a da regra `predominancia_palavras_chave` (doc, C4-C6).
Verificacao = Callable[[_Contexto], str | None]


def _poucas_perguntas(ctx: _Contexto) -> str | None:
    faltam = ctx.perguntas_analisadas < ctx.config.min_perguntas
    return STATUS_DADOS_INSUFICIENTES if faltam else None


def _poucas_ocorrencias(ctx: _Contexto) -> str | None:
    suficiente = ctx.ranking and ctx.ranking[0][1] >= ctx.config.min_ocorrencias
    return None if suficiente else STATUS_DADOS_INSUFICIENTES


def _sem_predominancia(ctx: _Contexto) -> str | None:
    pontos_lider = ctx.ranking[0][1]
    empate = len(ctx.ranking) > 1 and ctx.ranking[1][1] == pontos_lider
    abaixo = pontos_lider / ctx.com_termo < ctx.config.proporcao_minima
    return STATUS_INDEFINIDO if empate or abaixo else None


def _igual_ao_atual(ctx: _Contexto) -> str | None:
    return STATUS_SEM_ALTERACAO if ctx.lider == ctx.perfil_atual else None


def _transicao_proibida(ctx: _Contexto) -> str | None:
    permitida = transicao_permitida(ctx.perfil_atual, ctx.lider or "")
    return None if permitida else STATUS_SEM_ALTERACAO


def _em_carencia(ctx: _Contexto) -> str | None:
    desde = ctx.perguntas_desde_recusa.get(ctx.lider or "")
    em_carencia = desde is not None and desde < ctx.config.carencia_perguntas
    return STATUS_EM_CARENCIA if em_carencia else None


REGRAS: dict[str, tuple[Verificacao, ...]] = {
    REGRA_ATIVA: (
        _poucas_perguntas,
        _poucas_ocorrencias,
        _sem_predominancia,
        _igual_ao_atual,
        _transicao_proibida,
        _em_carencia,
    ),
}


def classificar(
    perguntas: Sequence[str],
    perfil_atual: str,
    *,
    perguntas_desde_recusa: Mapping[str, int] | None = None,
    config: ConfiguracaoRecadastro | None = None,
) -> ResultadoClassificacao:
    """Aplica a regra ativa às últimas perguntas e decide se há sugestão.

    `perguntas_desde_recusa` mapeia perfil recusado -> perguntas feitas
    desde a recusa (carência, C6).
    """
    if perfil_atual not in PERFIS_VALIDOS:
        raise ValueError("Perfil atual desconhecido.")
    config = config or ConfiguracaoRecadastro()
    janela = list(perguntas)[-config.max_perguntas :]
    pontuacao, termos, com_termo = contar_termos(janela)
    ctx = _Contexto(
        perfil_atual=perfil_atual,
        perguntas_analisadas=len(janela),
        pontuacao=pontuacao,
        com_termo=com_termo,
        perguntas_desde_recusa=perguntas_desde_recusa or {},
        config=config,
        ranking=sorted(pontuacao.items(), key=lambda item: item[1], reverse=True),
    )
    status = next(
        (s for s in (v(ctx) for v in REGRAS[REGRA_ATIVA]) if s is not None),
        STATUS_SUGERIDO,
    )
    return ResultadoClassificacao(
        status=status,
        perfil_atual=perfil_atual,
        perfil_sugerido=ctx.lider if status == STATUS_SUGERIDO else None,
        pontuacao=pontuacao,
        termos=termos,
        perguntas_analisadas=len(janela),
    )
