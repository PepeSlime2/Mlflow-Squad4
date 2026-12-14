"""Schema canônico de um fato de teste ALUCINA.

O contrato publicado é `alucina/fato_teste.schema.json`, gerado a partir de
`FatoTeste`. Para regenerar após alterar o modelo:

    .venv/Scripts/python -m alucina.schema
"""

import json
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from alucina.entidades import normalizar_entidades

ARQUIVO_JSON_SCHEMA = Path(__file__).with_name("fato_teste.schema.json")


class FatoTeste(BaseModel):
    """Fato de teste canônico consumido por todo o pipeline ALUCINA."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1, description="Identificador único no arquivo.")
    source_fact: str = Field(
        min_length=1, description="Fato verdadeiro de referência (ground truth)."
    )
    prompt: str = Field(min_length=1, description="Pergunta enviada ao sistema RAG.")
    context: str | None = Field(
        default=None, description="Trecho de contexto de apoio ao fato."
    )
    entities: list[Annotated[str, StringConstraints(min_length=1)]] = Field(
        default_factory=list,
        description="Entidades do fato, normalizadas e sem grafias duplicadas.",
    )
    domain: str | None = Field(
        default=None, description="Domínio do fato (ex.: citros)."
    )

    @field_validator("entities")
    @classmethod
    def _normaliza_entidades(cls, entidades: list[str]) -> list[str]:
        return normalizar_entidades(entidades)


CAMPOS: tuple[str, ...] = tuple(FatoTeste.model_fields)
CAMPOS_OBRIGATORIOS: tuple[str, ...] = tuple(
    nome for nome, info in FatoTeste.model_fields.items() if info.is_required()
)


def gerar_json_schema() -> dict:
    """JSON Schema (draft 2020-12) de um fato de teste, derivado de `FatoTeste`."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **FatoTeste.model_json_schema(),
    }


if __name__ == "__main__":
    ARQUIVO_JSON_SCHEMA.write_text(
        json.dumps(gerar_json_schema(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[ALUCINA] JSON Schema gravado em {ARQUIVO_JSON_SCHEMA.name}", flush=True)
