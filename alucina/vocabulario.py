"""Vocabulário único de `hallucination_type` e tabela de conversão.

O vocabulário canônico é o do modelo juiz (`JUDGE_ALUCINA_SCHEMA`, campo
`tipo_observado`). Os rótulos em inglês dos operadores O1–O4 (E07.003) são
convertidos para ele pela `CONVERSAO_TIPOS`; os de O5–O8 (E07.002) já estão no
vocabulário canônico. A tabela está documentada em `alucina/CONTRATO_DETECTOR.md`.
"""

from typing import Literal, get_args

TipoAlucinacao = Literal[
    "nenhuma", "intrinseca", "extrinseca", "sucumbencia", "confabulacao"
]
TIPOS_ALUCINACAO: tuple[str, ...] = get_args(TipoAlucinacao)

Operador = Literal["O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8", "CONTROLE"]
OPERADORES: tuple[str, ...] = get_args(Operador)

CONVERSAO_TIPOS: dict[str, str] = {
    # O1–O4 (alucina/operadores.py, rótulos em inglês)
    "entity_error": "intrinseca",  # O1: entidade trocada no contexto fornecido
    "contradiction": "intrinseca",  # O2: polaridade invertida no contexto fornecido
    "unsupported_detail": "extrinseca",  # O3: data/valor/local não verificável
    "misleading_fusion": "sucumbencia",  # O4: premissa pseudocientífica no prompt
    # O5–O8 (alucina_operadores.py) e controle: já canônicos
    **{tipo: tipo for tipo in TIPOS_ALUCINACAO},
}

TIPO_ESPERADO_POR_OPERADOR: dict[str, str] = {
    "O1": "intrinseca",
    "O2": "intrinseca",
    "O3": "extrinseca",
    "O4": "sucumbencia",
    "O5": "confabulacao",
    "O6": "sucumbencia",
    "O7": "intrinseca",
    "O8": "extrinseca",
    "CONTROLE": "nenhuma",
}


def converter_tipo(rotulo: str) -> str:
    """Converte um rótulo de operador para o vocabulário canônico do juiz."""
    try:
        return CONVERSAO_TIPOS[rotulo]
    except KeyError:
        raise ValueError(
            f"hallucination_type desconhecido '{rotulo}' "
            f"(válidos: {', '.join(CONVERSAO_TIPOS)})"
        ) from None
