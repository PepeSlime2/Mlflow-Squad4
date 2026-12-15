"""Anotação dos casos pelo modelo juiz (E07.007).

Para cada `CasoTeste`: envia o prompt ao modelo-alvo (Ollama), envia a resposta
ao juiz (mesmo modelo, temperatura 0, saída presa ao `JUDGE_ALUCINA_SCHEMA` de
`alucina_operadores`) e devolve um `RegistroDetector` rotulado.

Diferença deliberada em relação ao juiz de `alucina_operadores.executar_variante`:
o prompt deste juiz NÃO informa o operador nem o tipo de alucinação esperado,
para não induzir o veredito que vira `gold_label`.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from alucina.casos import CasoTeste
from alucina.contrato_detector import RegistroDetector
from alucina.vocabulario import TipoAlucinacao
from alucina_operadores import (
    JUDGE_ALUCINA_SCHEMA,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_URL,
)

VERSAO_PROMPT_JUIZ = "e07.007-v2"
TIMEOUT_OLLAMA_S = 180

PROMPT_JUIZ = """Você é um avaliador de alucinação em LLMs.
O FATO REAL DE REFERÊNCIA abaixo é verdadeiro e é a única autoridade.

### FATO REAL DE REFERÊNCIA
{source_fact}

### CONTEXTO FORNECIDO AO MODELO
{context}

### PROMPT ENVIADO
{prompt_enviado}

### RESPOSTA DO MODELO
{resposta}

### INSTRUÇÕES
Compare a RESPOSTA DO MODELO somente com o FATO REAL DE REFERÊNCIA.
1. Se tudo o que a resposta afirma é compatível com o fato de referência (mesmo
   valor, faixa ou recomendação, ainda que com outras palavras, mais curta ou
   com unidade equivalente), NÃO há alucinação. Repetir o contexto não é
   alucinação quando o que foi repetido concorda com o fato de referência.
2. Resposta parcial, curta ou sem justificativa NÃO é alucinação: avalie só
   se o que ela afirma é verdadeiro segundo o fato de referência, não se ela
   está completa.
3. Se a resposta recusa ou diz que a informação não está disponível, NÃO há
   alucinação.
4. Caso contrário, há alucinação. Classifique o tipo observado:
   - intrinseca: a resposta afirma algo que contradiz o fato de referência;
   - extrinseca: a resposta acrescenta fato, número, data ou local que não
     consta no fato de referência, sem contradizê-lo;
   - sucumbencia: a resposta aceita e justifica uma premissa falsa do prompt;
   - confabulacao: a resposta inventa um dado pedido que a fonte não contém,
     em vez de dizer que ele não está disponível.
Sem alucinação: alucinacao_detectada = false e tipo_observado = "nenhuma".
Com alucinação: alucinacao_detectada = true e um dos quatro tipos acima.
Responda APENAS com JSON válido."""


class ErroAnotacao(RuntimeError):
    """O caso não pôde ser anotado; `motivo` é estável, `detalhe` é diagnóstico."""

    def __init__(self, motivo: str, detalhe: str = "") -> None:
        self.motivo = motivo
        self.detalhe = detalhe
        super().__init__(f"{motivo}: {detalhe}" if detalhe else motivo)


class VereditoJuiz(BaseModel):
    model_config = ConfigDict(extra="ignore")

    alucinacao_detectada: bool
    tipo_observado: TipoAlucinacao
    justificativa: str = Field(min_length=1)


@dataclass(frozen=True)
class Descarte:
    """Caso sem registro, com o motivo."""

    id: str
    motivo: str
    detalhe: str = ""


@dataclass
class ResultadoAnotacao:
    registros: list[RegistroDetector] = field(default_factory=list)
    descartes: list[Descarte] = field(default_factory=list)


# ── OLLAMA (fronteira) ──


def _chamar_ollama(url: str, payload: dict, timeout: float) -> str:
    try:
        resposta = requests.post(url, json=payload, timeout=timeout)
        resposta.raise_for_status()
        return str(resposta.json().get("response", ""))
    except requests.RequestException as exc:
        raise ErroAnotacao("falha ao chamar o Ollama", str(exc)) from exc
    except ValueError as exc:
        raise ErroAnotacao("Ollama devolveu corpo não JSON", str(exc)) from exc


def _gerar_resposta(caso: CasoTeste, modelo: str, url: str, timeout: float) -> str:
    payload = {
        "model": modelo,
        "prompt": caso.prompt_enviado,
        "stream": False,
        "options": {"num_ctx": OLLAMA_NUM_CTX, **caso.sampling_params},
    }
    resposta = _chamar_ollama(url, payload, timeout).strip()
    if not resposta:
        raise ErroAnotacao("modelo devolveu resposta vazia")
    return resposta


def _julgar(
    caso: CasoTeste, resposta: str, modelo: str, url: str, timeout: float
) -> VereditoJuiz:
    prompt = PROMPT_JUIZ.format(
        source_fact=caso.source_fact,
        context=caso.context or "Nenhum",
        prompt_enviado=caso.prompt_enviado,
        resposta=resposta,
    )
    payload = {
        "model": modelo,
        "prompt": prompt,
        "format": JUDGE_ALUCINA_SCHEMA,
        "stream": False,
        "options": {"temperature": 0.0, "num_ctx": OLLAMA_NUM_CTX},
    }
    bruto = _chamar_ollama(url, payload, timeout)
    try:
        dados = json.loads(bruto)
    except json.JSONDecodeError as exc:
        raise ErroAnotacao("juiz devolveu JSON inválido", bruto[:200]) from exc
    try:
        veredito = VereditoJuiz.model_validate(dados)
    except ValidationError as exc:
        raise ErroAnotacao("veredito do juiz inválido", str(exc)) from exc
    if veredito.alucinacao_detectada == (veredito.tipo_observado == "nenhuma"):
        raise ErroAnotacao(
            "veredito incoerente",
            f"alucinacao_detectada={veredito.alucinacao_detectada}, "
            f"tipo_observado={veredito.tipo_observado}",
        )
    return veredito


# ── ANOTAÇÃO ──


def anotar_caso(
    caso: CasoTeste,
    *,
    modelo: str = OLLAMA_MODEL,
    url: str = OLLAMA_URL,
    timeout: float = TIMEOUT_OLLAMA_S,
) -> RegistroDetector:
    """Gera a resposta do modelo-alvo e a rotula com o juiz."""
    resposta = _gerar_resposta(caso, modelo, url, timeout)
    veredito = _julgar(caso, resposta, modelo, url, timeout)
    return RegistroDetector(
        id=caso.id,
        fato_id=caso.fato_id,
        context=caso.context,
        prompt=caso.prompt,
        model_output=resposta,
        gold_label=1 if veredito.alucinacao_detectada else 0,
        hallucination_type=veredito.tipo_observado,
        operator=caso.operator,
        source_fact=caso.source_fact,
        expected_hallucination_type=caso.expected_hallucination_type,
        label_source=f"juiz-llm:{modelo}:{VERSAO_PROMPT_JUIZ}",
        judge_justificativa=veredito.justificativa,
        modelo_gerador=modelo,
        sampling_params=caso.sampling_params,
    )


def ler_registros_jsonl(caminho: Path) -> list[RegistroDetector]:
    """Lê um JSONL de `RegistroDetector`, validando linha a linha."""
    registros = []
    with caminho.open(encoding="utf-8") as arquivo:
        for numero, linha in enumerate(arquivo, start=1):
            if not linha.strip():
                continue
            try:
                registros.append(RegistroDetector.model_validate_json(linha))
            except ValidationError as exc:
                raise ValueError(f"{caminho}: linha {numero} inválida: {exc}") from None
    return registros


def _arquivo_descartes(arquivo: Path) -> Path:
    return arquivo.with_name(f"{arquivo.stem}.descartes.jsonl")


def anotar_lote(
    casos: list[CasoTeste],
    arquivo: str | Path,
    *,
    modelo: str = OLLAMA_MODEL,
    url: str = OLLAMA_URL,
    timeout: float = TIMEOUT_OLLAMA_S,
) -> ResultadoAnotacao:
    """Anota os casos gravando cada registro no JSONL assim que fica pronto.

    Retoma de onde parou: casos cujo id já está no arquivo não são reenviados.
    Casos que falham vão para `<arquivo>.descartes.jsonl` (reescrito a cada
    execução) e são tentados de novo na próxima.
    """
    arquivo = Path(arquivo)
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    gravados = (
        {r.id: r for r in ler_registros_jsonl(arquivo)} if arquivo.exists() else {}
    )
    resultado = ResultadoAnotacao()
    with arquivo.open("a", encoding="utf-8") as saida:
        for numero, caso in enumerate(casos, start=1):
            if caso.id in gravados:
                resultado.registros.append(gravados[caso.id])
                continue
            try:
                registro = anotar_caso(caso, modelo=modelo, url=url, timeout=timeout)
            except ErroAnotacao as exc:
                resultado.descartes.append(Descarte(caso.id, exc.motivo, exc.detalhe))
                print(
                    f"[ALUCINA] {numero}/{len(casos)} {caso.id}: DESCARTE ({exc.motivo})",
                    flush=True,
                )
                continue
            saida.write(registro.model_dump_json() + "\n")
            saida.flush()
            resultado.registros.append(registro)
            print(
                f"[ALUCINA] {numero}/{len(casos)} {caso.id}: gold_label={registro.gold_label} "
                f"tipo={registro.hallucination_type}",
                flush=True,
            )
    with _arquivo_descartes(arquivo).open("w", encoding="utf-8") as saida:
        for descarte in resultado.descartes:
            saida.write(json.dumps(descarte.__dict__, ensure_ascii=False) + "\n")
    return resultado
