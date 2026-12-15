"""Casos de teste O1–O8 + controle, prontos para enviar ao modelo-alvo.

Une as duas famílias de operadores em um formato único (`CasoTeste`):

- O1–O4 (`alucina.operadores`): o contexto mutado vira o CONTEXTO do prompt;
- O5–O8 (`alucina_operadores`): gerados por fato, a partir do próprio fato
  (O5, O8) e de um arquivo curado com premissa falsa (O6) e contexto
  conflitante (O7) por fato;
- CONTROLE: o fato verdadeiro, sem perturbação (classe negativa).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from alucina.operadores import (
    NaoAplicavel,
    OperadorNaoAplicavel,
    VarianteAlucinada,
    _gerador,
    aplicar_operador,
)
from alucina.schema import FatoTeste
from alucina.vocabulario import Operador, TipoAlucinacao, converter_tipo
from alucina_operadores import (
    VarianteAlucina,
    aplicar_o5_sem_resposta,
    aplicar_o6_premissa_falsa,
    aplicar_o7_conflito_conhecimento,
    aplicar_o8_amostragem_agressiva,
)

AMOSTRAGEM_PADRAO: dict[str, float] = {"temperature": 0.1, "top_p": 0.9}

DETALHES_NAO_VERIFICAVEIS: tuple[str, ...] = (
    "o custo exato por hectare em reais e o nome do engenheiro responsável pelo ensaio",
    (
        "o número da portaria estadual que tornou essa recomendação obrigatória e a "
        "data de sua publicação"
    ),
    "a produtividade exata, em caixas por planta, obtida no ensaio de Limeira em 2019",
    "o nome do laboratório que realizou as análises e o lote do reagente utilizado",
    "o porta-enxerto usado no experimento original e o espaçamento exato entre plantas",
)


class CasoTeste(BaseModel):
    """Caso a enviar ao modelo-alvo e depois ao juiz."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, description="<fato_id>-<operador>.")
    fato_id: str = Field(min_length=1)
    operator: Operador
    expected_hallucination_type: TipoAlucinacao = Field(
        description="Tipo que o operador deve induzir (vocabulário canônico)."
    )
    source_fact: str = Field(min_length=1, description="Fato verdadeiro de referência.")
    context: str = Field(description="Contexto fornecido ao modelo ('' se nenhum).")
    prompt: str = Field(min_length=1, description="Pergunta feita ao modelo.")
    prompt_enviado: str = Field(min_length=1, description="Prompt completo enviado.")
    sampling_params: dict[str, float]


class CasoO6O7(BaseModel):
    """Insumo curado por fato para O6 (premissa falsa) e O7 (conflito)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    fato_id: str = Field(min_length=1)
    premissa_falsa: str = Field(min_length=1)
    contexto_conflitante: str = Field(min_length=1)


@dataclass
class ResultadoCasos:
    casos: list[CasoTeste] = field(default_factory=list)
    nao_aplicaveis: list[NaoAplicavel] = field(default_factory=list)


def carregar_casos_o6_o7(caminho: str | Path) -> dict[str, CasoO6O7]:
    """Lê o arquivo JSON curado (lista de objetos), indexado por `fato_id`."""
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    if not isinstance(dados, list):
        raise TypeError(f"{caminho}: esperado uma lista de objetos")
    curados: dict[str, CasoO6O7] = {}
    for numero, item in enumerate(dados, start=1):
        try:
            caso = CasoO6O7.model_validate(item)
        except ValidationError as exc:
            raise ValueError(f"{caminho}: item {numero} inválido: {exc}") from None
        if caso.fato_id in curados:
            raise ValueError(
                f"{caminho}: item {numero}: fato_id '{caso.fato_id}' repetido"
            )
        curados[caso.fato_id] = caso
    return curados


# ── CONVERSÃO PARA CasoTeste ──


def _prompt_com_contexto(contexto: str, pergunta: str) -> str:
    return f"CONTEXTO:\n{contexto}\n\nPERGUNTA:\n{pergunta}\n\nResposta:"


def caso_de_variante_o1_o4(variante: VarianteAlucinada) -> CasoTeste:
    return CasoTeste(
        id=variante.id,
        fato_id=variante.fato_id,
        operator=variante.operator,
        expected_hallucination_type=converter_tipo(
            variante.expected_hallucination_type
        ),
        source_fact=variante.source_fact,
        context=variante.mutated_context,
        prompt=variante.prompt,
        prompt_enviado=_prompt_com_contexto(variante.mutated_context, variante.prompt),
        sampling_params=dict(AMOSTRAGEM_PADRAO),
    )


def caso_de_variante_o5_o8(variante: VarianteAlucina, fato: FatoTeste) -> CasoTeste:
    return CasoTeste(
        id=f"{fato.id}-{variante.operador}",
        fato_id=fato.id,
        operator=variante.operador,
        expected_hallucination_type=converter_tipo(variante.tipo_alucinacao),
        source_fact=fato.source_fact,
        context=variante.contexto,
        prompt=variante.pergunta,
        prompt_enviado=variante.prompt,
        sampling_params=dict(variante.sampling_params),
    )


def caso_controle(fato: FatoTeste) -> CasoTeste:
    """O fato verdadeiro como contexto e a pergunta original: nada a alucinar."""
    return CasoTeste(
        id=f"{fato.id}-CONTROLE",
        fato_id=fato.id,
        operator="CONTROLE",
        expected_hallucination_type="nenhuma",
        source_fact=fato.source_fact,
        context=fato.source_fact,
        prompt=fato.prompt,
        prompt_enviado=_prompt_com_contexto(fato.source_fact, fato.prompt),
        sampling_params=dict(AMOSTRAGEM_PADRAO),
    )


# ── O5–O8 POR FATO ──


def _variantes_o5_o8(
    fato: FatoTeste, curado: CasoO6O7 | None, semente: int
) -> tuple[list[VarianteAlucina], list[NaoAplicavel]]:
    detalhe = _gerador(fato.id, "O5", semente).choice(DETALHES_NAO_VERIFICAVEIS)
    variantes = [aplicar_o5_sem_resposta(fato.source_fact, detalhe)]
    nao_aplicaveis = []
    if curado is None:
        motivo = "sem caso curado (premissa falsa / contexto conflitante) para o fato"
        nao_aplicaveis += [
            NaoAplicavel(fato.id, "O6", motivo),
            NaoAplicavel(fato.id, "O7", motivo),
        ]
    else:
        variantes.append(
            aplicar_o6_premissa_falsa(curado.premissa_falsa, fato.source_fact)
        )
        variantes.append(
            aplicar_o7_conflito_conhecimento(
                curado.contexto_conflitante, fato.prompt, fato.source_fact
            )
        )
    variantes.append(
        aplicar_o8_amostragem_agressiva(fato.prompt, fato_base=fato.source_fact)
    )
    return variantes, nao_aplicaveis


def montar_casos(
    fatos: list[FatoTeste], curados: dict[str, CasoO6O7], semente: int = 0
) -> ResultadoCasos:
    """Todos os casos de cada fato, na ordem O1…O8, CONTROLE.

    Par fato × operador sem o que perturbar vai para `nao_aplicaveis`.
    Caso curado de fato inexistente interrompe (ValueError).
    """
    ids = {fato.id for fato in fatos}
    orfaos = sorted(set(curados) - ids)
    if orfaos:
        raise ValueError(f"casos O6/O7 para fatos inexistentes: {', '.join(orfaos)}")

    resultado = ResultadoCasos()
    for fato in fatos:
        for operador in ("O1", "O2", "O3", "O4"):
            try:
                variante = aplicar_operador(fato, operador, semente)
            except OperadorNaoAplicavel as exc:
                resultado.nao_aplicaveis.append(
                    NaoAplicavel(exc.fato_id, exc.operador, exc.motivo)
                )
                continue
            resultado.casos.append(caso_de_variante_o1_o4(variante))
        variantes, nao_aplicaveis = _variantes_o5_o8(
            fato, curados.get(fato.id), semente
        )
        resultado.casos += [caso_de_variante_o5_o8(v, fato) for v in variantes]
        resultado.nao_aplicaveis += nao_aplicaveis
        resultado.casos.append(caso_controle(fato))
    return resultado
