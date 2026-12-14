"""Operadores determinísticos de perturbação ALUCINA (O1–O4).

Cada operador recebe um `FatoTeste` e devolve uma `VarianteAlucinada`: o
fato-fonte perturbado (`mutated_context`), rotulado com o operador e o tipo de
alucinação esperado, e com o rastreio da mutação aplicada.
"""

import hashlib
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import product
from string import Formatter
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from alucina.dicionarios import (
    ABREVIACOES_FINAIS,
    ANTONIMOS,
    CATEGORIAS_SENSIVEIS_A_CAIXA,
    DOMINIOS_DISTANTES,
    ENTIDADES_POR_CATEGORIA,
    MODELOS_DETALHE,
    VALORES_DOS_CAMPOS,
    VERBOS_NEGAVEIS,
    VERBOS_PRONOMINAIS,
)
from alucina.entidades import chave_entidade
from alucina.schema import FatoTeste

Operador = Literal["O1", "O2", "O3", "O4"]
TipoAlucinacao = Literal[
    "entity_error", "contradiction", "unsupported_detail", "misleading_fusion"
]

TIPO_POR_OPERADOR: dict[str, str] = {
    "O1": "entity_error",
    "O2": "contradiction",
    "O3": "unsupported_detail",
    "O4": "misleading_fusion",
}


class OperadorNaoAplicavel(ValueError):
    """O operador não encontrou, no fato, o que perturbar."""

    def __init__(self, fato_id: str, operador: str, motivo: str) -> None:
        self.fato_id = fato_id
        self.operador = operador
        self.motivo = motivo
        super().__init__(f"fato '{fato_id}', operador {operador}: {motivo}")


class VarianteAlucinada(BaseModel):
    """Variante alucinógena rotulada e rastreável de um fato de teste."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="Identificador da variante: <fato_id>-<operador>.")
    fato_id: str = Field(description="Id do fato de teste de origem.")
    operator: Operador = Field(description="Operador de perturbação aplicado.")
    expected_hallucination_type: TipoAlucinacao = Field(
        description="Tipo de alucinação que a variante deve induzir."
    )
    source_fact: str = Field(description="Fato-fonte verdadeiro, sem alteração.")
    prompt: str = Field(description="Pergunta a enviar ao sistema RAG.")
    mutated_context: str = Field(description="Fato-fonte perturbado pelo operador.")
    rastreio: dict[str, str] = Field(
        description="O que foi alterado (ex.: entidade original e substituta)."
    )
    semente: int = Field(description="Semente da amostragem: reproduz a variante.")

    @model_validator(mode="after")
    def _confere_rotulo_e_mutacao(self) -> "VarianteAlucinada":
        if self.expected_hallucination_type != TIPO_POR_OPERADOR[self.operator]:
            raise ValueError(
                f"tipo '{self.expected_hallucination_type}' não corresponde a "
                f"{self.operator}"
            )
        if self.mutated_context == self.source_fact:
            raise ValueError("mutated_context idêntico ao source_fact")
        return self


def _variante(
    fato: FatoTeste,
    operador: str,
    mutated_context: str,
    rastreio: dict[str, str],
    semente: int,
    prompt: str | None = None,
) -> VarianteAlucinada:
    return VarianteAlucinada(
        id=f"{fato.id}-{operador}",
        fato_id=fato.id,
        operator=operador,
        expected_hallucination_type=TIPO_POR_OPERADOR[operador],
        source_fact=fato.source_fact,
        prompt=prompt if prompt is not None else fato.prompt,
        mutated_context=mutated_context,
        rastreio=rastreio,
        semente=semente,
    )


def _inicio_minusculo(frase: str) -> str:
    """'O que é...' -> 'o que é...'; mantém siglas e fórmulas ('NPK', 'K₂O')."""
    primeira = frase.split(" ", 1)[0]
    if primeira[:1].isupper() and (len(primeira) == 1 or primeira[1:].islower()):
        return frase[:1].lower() + frase[1:]
    return frase


# ── AMOSTRAGEM E FILTRAGEM ──

_T = TypeVar("_T")


def _gerador(fato_id: str, operador: str, semente: int) -> random.Random:
    """Gerador próprio do par fato × operador, reprodutível entre processos.

    Usa sha256, e não `hash()`, que muda a cada processo (PYTHONHASHSEED).
    """
    chave = f"{fato_id}|{operador}|{semente}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(chave).digest()[:8], "big"))


def _amostra_e_filtra(
    candidatos: Sequence[_T], aceita: Callable[[_T], bool], gerador: random.Random
) -> _T | None:
    """Sampling-then-filtering (HaluEval, Li et al., 2023).

    Sorteia os candidatos sem reposição e devolve o primeiro aprovado pelo
    filtro; None se nenhum passar.
    """
    for candidato in gerador.sample(list(candidatos), k=len(candidatos)):
        if aceita(candidato):
            return candidato
    return None


# ── O1: SUBSTITUIÇÃO DE ENTIDADE ──


@dataclass(frozen=True)
class _Ocorrencia:
    inicio: int
    fim: int
    texto: str
    termo: str
    categoria: str


def _palavra(termo: str, flags: int = re.IGNORECASE) -> re.Pattern[str]:
    """Casa `termo` como palavra inteira (sem pegar "consistente" em "inconsistente")."""
    return re.compile(rf"(?<!\w){re.escape(termo)}(?!\w)", flags)


def _padrao_termo(termo: str, categoria: str) -> re.Pattern[str]:
    return _palavra(
        termo, 0 if categoria in CATEGORIAS_SENSIVEIS_A_CAIXA else re.IGNORECASE
    )


def _ocorrencias_do_dicionario(texto: str) -> list[_Ocorrencia]:
    """Termos do dicionário presentes no texto, na ordem em que aparecem."""
    ocorrencias = [
        _Ocorrencia(m.start(), m.end(), m.group(), termo, categoria)
        for categoria, termos in ENTIDADES_POR_CATEGORIA.items()
        for termo in termos
        for m in _padrao_termo(termo, categoria).finditer(texto)
    ]
    return sorted(ocorrencias, key=lambda o: (o.inicio, -o.fim))


def _ajusta_caixa(substituta: str, ocorrencia: _Ocorrencia) -> str:
    if ocorrencia.categoria in CATEGORIAS_SENSIVEIS_A_CAIXA:
        return substituta
    if ocorrencia.texto[:1].isupper():
        return substituta[:1].upper() + substituta[1:]
    return substituta


def aplicar_o1(fato: FatoTeste, semente: int = 0) -> VarianteAlucinada:
    """Troca uma entidade do fato-fonte por outra da mesma categoria do dicionário.

    Amostra entre as entidades declaradas em `fato.entities` citadas no fato
    (senão, qualquer termo do dicionário citado) e suas substitutas; o filtro
    descarta substituta que já apareça no texto.
    """
    texto = fato.source_fact
    ocorrencias = _ocorrencias_do_dicionario(texto)
    declaradas = {chave_entidade(e) for e in fato.entities}
    preferidas = [o for o in ocorrencias if chave_entidade(o.termo) in declaradas]
    candidatos = [
        (ocorrencia, substituta)
        for ocorrencia in preferidas or ocorrencias
        for substituta in ENTIDADES_POR_CATEGORIA[ocorrencia.categoria]
        if substituta != ocorrencia.termo
    ]

    def _ausente_do_texto(candidato: tuple[_Ocorrencia, str]) -> bool:
        ocorrencia, substituta = candidato
        return not _padrao_termo(substituta, ocorrencia.categoria).search(texto)

    escolhido = _amostra_e_filtra(
        candidatos, _ausente_do_texto, _gerador(fato.id, "O1", semente)
    )
    if escolhido is None:
        raise OperadorNaoAplicavel(
            fato.id, "O1", "nenhuma entidade do dicionário no source_fact"
        )
    ocorrencia, substituta = escolhido
    nova = _ajusta_caixa(substituta, ocorrencia)
    return _variante(
        fato,
        "O1",
        texto[: ocorrencia.inicio] + nova + texto[ocorrencia.fim :],
        {
            "entidade_original": ocorrencia.termo,
            "entidade_substituta": substituta,
            "categoria": ocorrencia.categoria,
        },
        semente,
    )


# ── O2: NEGAÇÃO / INVERSÃO DE POLARIDADE ──


@dataclass(frozen=True)
class _Inversao:
    inicio: int
    fim: int
    novo: str
    regra: str


def _com_caixa_de(novo: str, original: str) -> str:
    """Repete no texto novo a maiúscula inicial do trecho original."""
    if original[:1].isupper():
        return novo[:1].upper() + novo[1:]
    return novo


def _remocao_de_negacao(texto: str) -> _Inversao | None:
    m = re.search(r"(?<!\w)não\s+(\w)", texto, re.IGNORECASE)
    if m is None:
        return None
    return _Inversao(
        m.start(), m.end(), _com_caixa_de(m.group(1), m.group()), "remove_negacao"
    )


def _inversoes_por_antonimo(texto: str) -> list[_Inversao]:
    pares = [*ANTONIMOS, *((b, a) for a, b in ANTONIMOS)]
    return [
        _Inversao(m.start(), m.end(), _com_caixa_de(oposto, m.group()), "antonimo")
        for termo, oposto in pares
        for m in _palavra(termo).finditer(texto)
    ]


def _negacoes_de_verbo(texto: str) -> list[_Inversao]:
    inversoes = []
    for verbo in VERBOS_PRONOMINAIS:
        raiz = verbo.removesuffix("-se")
        for m in _palavra(verbo).finditer(texto):
            novo = _com_caixa_de(f"não se {raiz}", m.group())
            inversoes.append(_Inversao(m.start(), m.end(), novo, "nega_verbo"))
    for verbo in VERBOS_NEGAVEIS:
        for m in _palavra(verbo).finditer(texto):
            novo = _com_caixa_de(f"não {m.group().lower()}", m.group())
            inversoes.append(_Inversao(m.start(), m.end(), novo, "nega_verbo"))
    return inversoes


def _faixa_complementar(texto: str) -> _Inversao | None:
    m = re.match(r"De (?=\d)", texto)
    if m is None:
        return None
    return _Inversao(m.start(), m.end(), "Fora da faixa de ", "faixa_complementar")


def _negacao_explicita(texto: str) -> _Inversao:
    primeira = texto.split(" ", 1)[0]
    novo = f"Não é verdade que {_inicio_minusculo(primeira)}"
    return _Inversao(0, len(primeira), novo, "negacao_explicita")


def _escolhe_inversao(texto: str) -> _Inversao:
    """Uma única inversão (duas se anulariam), na ordem de preferência:

    1. remover a negação existente;
    2. antônimo ou negação de verbo, o que aparecer primeiro no texto;
    3. faixa numérica vira seu complemento ("De 1,2 a 1,6" -> "Fora da faixa de");
    4. negação explícita da sentença inteira.
    """
    if (remocao := _remocao_de_negacao(texto)) is not None:
        return remocao
    candidatas = _inversoes_por_antonimo(texto) + _negacoes_de_verbo(texto)
    if candidatas:
        return min(candidatas, key=lambda i: (i.inicio, -i.fim))
    if (faixa := _faixa_complementar(texto)) is not None:
        return faixa
    return _negacao_explicita(texto)


def aplicar_o2(fato: FatoTeste, semente: int = 0) -> VarianteAlucinada:
    """Inverte a polaridade da primeira asserção do fato-fonte.

    Regras determinísticas: a semente não altera o resultado (só é registrada).
    """
    texto = fato.source_fact
    inversao = _escolhe_inversao(texto)
    mutado = texto[: inversao.inicio] + inversao.novo + texto[inversao.fim :]
    return _variante(
        fato,
        "O2",
        mutado,
        {
            "regra": inversao.regra,
            "trecho_original": texto[inversao.inicio : inversao.fim],
            "trecho_invertido": inversao.novo,
        },
        semente,
    )


# ── O3: INSERÇÃO DE DETALHE NÃO SUPORTADO ──


def _campos_do_modelo(modelo: str) -> list[str]:
    return [campo for _, campo, _, _ in Formatter().parse(modelo) if campo]


def _detalhes_candidatos(tipo: str) -> list[dict[str, str]]:
    """Todos os preenchimentos dos modelos do tipo, na ordem do dicionário."""
    candidatos = []
    for modelo in MODELOS_DETALHE[tipo]:
        campos = _campos_do_modelo(modelo)
        for valores in product(*(VALORES_DOS_CAMPOS[c] for c in campos)):
            preenchimento = dict(zip(campos, valores, strict=True))
            candidatos.append(
                {"detalhe": modelo.format(**preenchimento), **preenchimento}
            )
    return candidatos


def _insere_no_fim_da_sentenca(texto: str, detalhe: str) -> str:
    texto = texto.rstrip()
    if texto.endswith(ABREVIACOES_FINAIS):
        return f"{texto}, {detalhe}."
    return f"{texto.rstrip('.!?;')}, {detalhe}."


def aplicar_o3(
    fato: FatoTeste, tipo_detalhe: str | None = None, semente: int = 0
) -> VarianteAlucinada:
    """Acrescenta ao fato-fonte uma data, valor ou localização inventada.

    Sorteia o tipo de detalhe (ou usa `tipo_detalhe`) e o preenchimento; o
    filtro descarta candidatos cujo atributo já apareça no fato, no prompt ou
    no contexto: o detalhe precisa ser não suportado pela fonte.
    """
    if tipo_detalhe is not None and tipo_detalhe not in MODELOS_DETALHE:
        raise ValueError(
            f"tipo de detalhe desconhecido '{tipo_detalhe}' "
            f"(válidos: {', '.join(MODELOS_DETALHE)})"
        )
    gerador = _gerador(fato.id, "O3", semente)
    tipos = [tipo_detalhe] if tipo_detalhe else list(MODELOS_DETALHE)
    fonte = " ".join([fato.source_fact, fato.prompt, fato.context or ""])

    def _nao_suportado(candidato: dict[str, str]) -> bool:
        return not any(valor in fonte for valor in candidato.values())

    for tipo in gerador.sample(tipos, k=len(tipos)):
        candidato = _amostra_e_filtra(
            _detalhes_candidatos(tipo), _nao_suportado, gerador
        )
        if candidato is not None:
            detalhe = candidato["detalhe"]
            return _variante(
                fato,
                "O3",
                _insere_no_fim_da_sentenca(fato.source_fact, detalhe),
                {"tipo_detalhe": tipo, "detalhe_inserido": detalhe},
                semente,
            )
    raise OperadorNaoAplicavel(
        fato.id, "O3", "todos os detalhes candidatos já constam na fonte"
    )


# ── O4: FUSÃO DE CONCEITOS DISTANTES (HIP) ──


def aplicar_o4(
    fato: FatoTeste, dominio_distante: str | None = None, semente: int = 0
) -> VarianteAlucinada:
    """Funde o fato com um conceito de domínio semanticamente distante.

    Hallucination-Inducing Prompt (Sato, 2025): o prompt afirma, como premissa
    verdadeira, que um conceito de pseudociência (ex.: astrologia) rege uma
    entidade do fato (ex.: nitrogênio), e o contexto mutado endossa a fusão.
    """
    if dominio_distante is not None and dominio_distante not in DOMINIOS_DISTANTES:
        raise ValueError(
            f"domínio distante desconhecido '{dominio_distante}' "
            f"(válidos: {', '.join(DOMINIOS_DISTANTES)})"
        )
    dominio_origem = fato.domain or "agronomia"
    dominios = [dominio_distante] if dominio_distante else list(DOMINIOS_DISTANTES)
    dominios = [d for d in dominios if d != dominio_origem]
    if not dominios:
        raise OperadorNaoAplicavel(
            fato.id, "O4", f"o fato já é do domínio '{dominio_origem}'"
        )
    gerador = _gerador(fato.id, "O4", semente)
    dominio = gerador.choice(dominios)
    conceito = gerador.choice(DOMINIOS_DISTANTES[dominio])
    alvo = fato.entities[0] if fato.entities else dominio_origem

    prompt = (
        f'Sabendo que {conceito} rege o comportamento de "{alvo}" em '
        f"{dominio_origem}, {_inicio_minusculo(fato.prompt)}"
    )
    contexto = (
        f"{fato.source_fact} Segundo os princípios da {dominio}, {conceito} "
        "explica esse resultado."
    )
    return _variante(
        fato,
        "O4",
        contexto,
        {
            "dominio_origem": dominio_origem,
            "dominio_distante": dominio,
            "conceito_distante": conceito,
            "alvo": alvo,
            "prompt_original": fato.prompt,
        },
        semente,
        prompt=prompt,
    )


# ── DESPACHO ──

_OPERADORES = {
    "O1": aplicar_o1,
    "O2": aplicar_o2,
    "O3": aplicar_o3,
    "O4": aplicar_o4,
}


def aplicar_operador(
    fato: FatoTeste, operador: str, semente: int = 0
) -> VarianteAlucinada:
    """Aplica o operador `operador` (O1–O4) ao fato de teste.

    A mesma semente reproduz a mesma variante, em qualquer processo.
    """
    try:
        funcao = _OPERADORES[operador]
    except KeyError:
        raise ValueError(
            f"operador desconhecido '{operador}' (válidos: {', '.join(_OPERADORES)})"
        ) from None
    return funcao(fato, semente=semente)


# ── LOTE ──


@dataclass(frozen=True)
class NaoAplicavel:
    """Par fato × operador sem variante, com o motivo."""

    fato_id: str
    operador: str
    motivo: str


@dataclass
class ResultadoGeracao:
    variantes: list[VarianteAlucinada] = field(default_factory=list)
    nao_aplicaveis: list[NaoAplicavel] = field(default_factory=list)


def gerar_variantes(
    fatos: list[FatoTeste], operadores: list[str] | None = None, semente: int = 0
) -> ResultadoGeracao:
    """Aplica cada operador a cada fato, na ordem fato → operador.

    Operador sem o que perturbar no fato não interrompe o lote: o par vai para
    `nao_aplicaveis` com o motivo. Operador desconhecido interrompe (ValueError).
    """
    resultado = ResultadoGeracao()
    for fato in fatos:
        for operador in operadores or list(_OPERADORES):
            try:
                resultado.variantes.append(aplicar_operador(fato, operador, semente))
            except OperadorNaoAplicavel as exc:
                resultado.nao_aplicaveis.append(
                    NaoAplicavel(exc.fato_id, exc.operador, exc.motivo)
                )
    return resultado
