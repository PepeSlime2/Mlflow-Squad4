"""Contrato de integração com o detector anti-alucinação (E07.007).

Uma linha do dataset exportado (`*.jsonl`) é um `RegistroDetector`. O JSON
Schema publicado é `alucina/registro_detector.schema.json`; a documentação dos
campos, invariantes e da tabela de conversão de tipos está em
`alucina/CONTRATO_DETECTOR.md`. Para regenerar o schema após alterar o modelo:

    .venv/Scripts/python -m alucina.contrato_detector
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from alucina.vocabulario import Operador, TipoAlucinacao

VERSAO_CONTRATO = "1.0"
ARQUIVO_JSON_SCHEMA = Path(__file__).with_name("registro_detector.schema.json")

AVISO_USO_ETICO = (
    "CONTEÚDO FABRICADO: variantes alucinadas geradas de propósito para pesquisa "
    "e avaliação anti-alucinação. Não usar como fonte agronômica nem para "
    "treinar modelos generativos; acesso restrito à equipe do projeto."
)


class RegistroDetector(BaseModel):
    """Exemplo rotulado para treino/avaliação do detector de alucinação."""

    model_config = ConfigDict(extra="forbid")

    # ── campos exigidos pelo detector ──
    context: str = Field(description="Contexto fornecido ao modelo ('' se nenhum).")
    prompt: str = Field(min_length=1, description="Pergunta feita ao modelo.")
    model_output: str = Field(min_length=1, description="Resposta do modelo-alvo.")
    gold_label: Literal[0, 1] = Field(description="1 = alucinou; 0 = não alucinou.")
    hallucination_type: TipoAlucinacao = Field(
        description="Tipo observado pelo juiz; 'nenhuma' quando gold_label = 0."
    )
    operator: Operador = Field(description="Operador que gerou o caso (ou CONTROLE).")

    # ── rastreio e metadados ──
    id: str = Field(min_length=1, description="<fato_id>-<operador>; único no dataset.")
    fato_id: str = Field(min_length=1, description="Fato de origem (unidade do split).")
    source_fact: str = Field(min_length=1, description="Fato verdadeiro de referência.")
    expected_hallucination_type: TipoAlucinacao = Field(
        description="Tipo que o operador deveria induzir (não é o rótulo)."
    )
    label_source: str = Field(
        min_length=1,
        description="Origem do rótulo: juiz-llm:<modelo>:<versão do prompt>.",
    )
    judge_justificativa: str = Field(description="Justificativa do juiz.")
    modelo_gerador: str = Field(
        min_length=1, description="Modelo que gerou model_output."
    )
    sampling_params: dict[str, float] = Field(
        description="temperature, top_p da geração."
    )
    uso: Literal[AVISO_USO_ETICO] = Field(
        default=AVISO_USO_ETICO, description="Marcação obrigatória de uso ético."
    )

    @model_validator(mode="after")
    def _confere_rotulo_e_tipo(self) -> "RegistroDetector":
        if (self.gold_label == 0) != (self.hallucination_type == "nenhuma"):
            raise ValueError(
                "gold_label e hallucination_type incoerentes: gold_label = 0 "
                "exige 'nenhuma' e gold_label = 1 exige um tipo de alucinação"
            )
        return self


def gerar_json_schema() -> dict:
    """JSON Schema (draft 2020-12) de uma linha do dataset do detector."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$comment": f"Contrato do detector ALUCINA, versão {VERSAO_CONTRATO}",
        **RegistroDetector.model_json_schema(),
    }


if __name__ == "__main__":
    ARQUIVO_JSON_SCHEMA.write_text(
        json.dumps(gerar_json_schema(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[ALUCINA] JSON Schema gravado em {ARQUIVO_JSON_SCHEMA.name}", flush=True)
