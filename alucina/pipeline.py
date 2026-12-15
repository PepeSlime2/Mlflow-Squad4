"""Orquestração do pipeline ALUCINA como job reproduzível (E07.010).

Etapas, cada uma com sua saída no diretório do job (`<saida>/<job_id>/`):

1. ingestao       -> fatos.jsonl
2. perturbacao    -> casos.jsonl, nao_aplicaveis.jsonl
3. geracao        -> anotado.jsonl, anotado.descartes.jsonl (modelo-alvo + juiz)
4. armazenamento  -> dataset/{train,val,test}.jsonl, dataset/manifest.json

O job é configurado por arquivo JSON (ver `alucina/configs/job_citros.json`) e
tem o estado salvo em `estado.json`:

    .venv/Scripts/python -X utf8 -m alucina.pipeline run --config alucina/configs/job_citros.json --aceito-uso-etico
    .venv/Scripts/python -X utf8 -m alucina.pipeline status --job data/alucina/jobs/citros-v1
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from alucina.anotacao import TIMEOUT_OLLAMA_S, ErroAnotacao, anotar_caso
from alucina.casos import CasoTeste, carregar_casos_o6_o7, montar_casos
from alucina.contrato_detector import AVISO_USO_ETICO, RegistroDetector
from alucina.exportacao import DIRETORIO_PADRAO, exportar_dataset, verificar_destino
from alucina.importadores import importar_arquivo
from alucina.schema import FatoTeste
from alucina.vocabulario import OPERADORES, Operador
from alucina_operadores import OLLAMA_MODEL, OLLAMA_URL

ETAPAS: tuple[str, ...] = ("ingestao", "perturbacao", "geracao", "armazenamento")
ARQUIVO_CONFIG = "config.json"
ARQUIVO_ESTADO = "estado.json"

StatusEtapa = Literal["pendente", "em_andamento", "interrompida", "concluida"]


class ErroPipeline(RuntimeError):
    """Configuração, estado ou arquivo intermediário impede a execução do job."""


# ── CONFIGURAÇÃO ──


class Amostragem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    semente: int = 0


class Retry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_tentativas: int = Field(default=3, ge=1, le=10)
    espera_s: float = Field(default=2.0, ge=0.0, le=300.0)


class ConfigPipeline(BaseModel):
    """Configuração de um job. Caminhos relativos partem do arquivo de config."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", max_length=80)
    fatos: Path
    casos_o6_o7: Path | None = None
    saida: Path = DIRETORIO_PADRAO / "jobs"
    operadores_ativos: list[Operador] = Field(
        default_factory=lambda: list(OPERADORES), min_length=1
    )
    amostragem: Amostragem = Field(default_factory=Amostragem)
    tamanho_lote: int = Field(default=10, ge=1, le=10_000)
    retry: Retry = Field(default_factory=Retry)
    modelo: str = Field(default=OLLAMA_MODEL, min_length=1)
    url_ollama: str = Field(default=OLLAMA_URL, min_length=1)
    timeout_s: float = Field(default=TIMEOUT_OLLAMA_S, gt=0)

    @field_validator("operadores_ativos")
    @classmethod
    def _sem_repeticao(cls, operadores: list[str]) -> list[str]:
        repetidos = sorted({o for o in operadores if operadores.count(o) > 1})
        if repetidos:
            raise ValueError(f"operadores repetidos: {', '.join(repetidos)}")
        return operadores

    def hash(self) -> str:
        """sha256 da config canônica (identifica o lote que o job produz)."""
        canonica = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonica.encode("utf-8")).hexdigest()


def _absoluto(caminho: Path, base: Path) -> Path:
    return caminho if caminho.is_absolute() else (base / caminho).resolve()


def carregar_config(caminho: str | Path) -> ConfigPipeline:
    """Lê e valida o arquivo de config; resolve caminhos relativos a ele."""
    caminho = Path(caminho)
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ErroPipeline(f"config '{caminho}' não encontrada") from None
    except json.JSONDecodeError as exc:
        raise ErroPipeline(f"config '{caminho}' não é JSON válido: {exc}") from None
    try:
        config = ConfigPipeline.model_validate(dados)
    except ValidationError as exc:
        raise ErroPipeline(f"config '{caminho}' inválida:\n{exc}") from None
    base = caminho.resolve().parent
    config.fatos = _absoluto(config.fatos, base)
    config.saida = _absoluto(config.saida, base)
    if config.casos_o6_o7 is not None:
        config.casos_o6_o7 = _absoluto(config.casos_o6_o7, base)
    for arquivo in (config.fatos, config.casos_o6_o7):
        if arquivo is not None and not arquivo.is_file():
            raise ErroPipeline(f"config '{caminho}': arquivo '{arquivo}' não existe")
    return config


# ── ESTADO DO JOB ──


class EstadoEtapa(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: StatusEtapa = "pendente"
    iniciada_em: str | None = None
    concluida_em: str | None = None
    contagens: dict[str, int] = Field(default_factory=dict)
    erro: str | None = None


class EstadoJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    config_sha256: str
    criado_em: str
    atualizado_em: str
    etapas: dict[str, EstadoEtapa] = Field(
        default_factory=lambda: {nome: EstadoEtapa() for nome in ETAPAS}
    )


def _agora() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _grava_atomico(caminho: Path, texto: str) -> None:
    """Grava num temporário e troca: um processo morto não deixa arquivo pela metade."""
    temporario = caminho.with_name(caminho.name + ".tmp")
    with temporario.open("w", encoding="utf-8", newline="\n") as saida:
        saida.write(texto)
        saida.flush()
        os.fsync(saida.fileno())
    os.replace(temporario, caminho)


def salvar_estado(dir_job: Path, estado: EstadoJob) -> None:
    estado.atualizado_em = _agora()
    _grava_atomico(dir_job / ARQUIVO_ESTADO, estado.model_dump_json(indent=2) + "\n")


def carregar_estado(dir_job: Path) -> EstadoJob:
    caminho = dir_job / ARQUIVO_ESTADO
    if not caminho.is_file():
        raise ErroPipeline(f"'{dir_job}' não é um job: falta {ARQUIVO_ESTADO}")
    try:
        return EstadoJob.model_validate_json(caminho.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ErroPipeline(f"{caminho} corrompido: {exc}") from None


# ── ARQUIVOS INTERMEDIÁRIOS (JSONL) ──


def _grava_jsonl(caminho: Path, itens: list[BaseModel] | list[dict]) -> None:
    linhas = [
        item.model_dump_json() if isinstance(item, BaseModel) else
        json.dumps(item, ensure_ascii=False)
        for item in itens
    ]  # fmt: skip
    _grava_atomico(caminho, "".join(linha + "\n" for linha in linhas))


TModelo = TypeVar("TModelo", bound=BaseModel)


def _le_jsonl(caminho: Path, modelo: type[TModelo]) -> list[TModelo]:
    itens = []
    with caminho.open(encoding="utf-8") as arquivo:
        for numero, linha in enumerate(arquivo, start=1):
            if not linha.strip():
                continue
            try:
                itens.append(modelo.model_validate_json(linha))
            except ValidationError as exc:
                raise ErroPipeline(
                    f"{caminho}: linha {numero} inválida: {exc}"
                ) from None
    return itens


# ── ETAPAS ──


Checkpoint = Callable[[dict[str, int]], None]


def _etapa_ingestao(
    config: ConfigPipeline, dir_job: Path, checkpoint: Checkpoint
) -> dict[str, int]:
    fatos = importar_arquivo(config.fatos)
    _grava_jsonl(dir_job / "fatos.jsonl", fatos)
    return {"fatos": len(fatos)}


def _aplica_amostragem(caso: CasoTeste, amostragem: Amostragem) -> CasoTeste:
    """Amostragem da config em todo caso, menos O8 (que é definido por ela)."""
    if caso.operator == "O8":
        return caso
    parametros = {"temperature": amostragem.temperature, "top_p": amostragem.top_p}
    return caso.model_copy(update={"sampling_params": parametros})


def _etapa_perturbacao(
    config: ConfigPipeline, dir_job: Path, checkpoint: Checkpoint
) -> dict[str, int]:
    fatos = _le_jsonl(dir_job / "fatos.jsonl", FatoTeste)
    curados = carregar_casos_o6_o7(config.casos_o6_o7) if config.casos_o6_o7 else {}
    resultado = montar_casos(fatos, curados, config.amostragem.semente)
    ativos = set(config.operadores_ativos)
    casos = [
        _aplica_amostragem(c, config.amostragem)
        for c in resultado.casos
        if c.operator in ativos
    ]
    nao_aplicaveis = [
        n.__dict__ for n in resultado.nao_aplicaveis if n.operador in ativos
    ]
    _grava_jsonl(dir_job / "casos.jsonl", casos)
    _grava_jsonl(dir_job / "nao_aplicaveis.jsonl", nao_aplicaveis)
    return {"casos": len(casos), "nao_aplicaveis": len(nao_aplicaveis)}


def _recupera_anotados(arquivo: Path) -> dict[str, RegistroDetector]:
    """Registros já gravados, por id. Descarta a última linha se ficou cortada.

    Uma linha sem quebra de linha no fim só pode ser um `write` interrompido
    (cada registro é gravado já terminado e com `flush`); uma linha completa
    e inválida é corrupção e interrompe com erro.
    """
    if not arquivo.exists():
        return {}
    bruto = arquivo.read_bytes()
    if bruto and not bruto.endswith(b"\n"):
        corte = bruto.rfind(b"\n") + 1
        with arquivo.open("r+b") as saida:
            saida.truncate(corte)
        print(
            f"[ALUCINA] {arquivo.name}: linha incompleta no fim descartada "
            f"({len(bruto) - corte} bytes)",
            flush=True,
        )
    return {r.id: r for r in _le_jsonl(arquivo, RegistroDetector)}


def _anota_com_retry(caso: CasoTeste, config: ConfigPipeline) -> RegistroDetector:
    """`anotar_caso` com até `retry.max_tentativas`; espera cresce a cada falha."""
    for tentativa in range(1, config.retry.max_tentativas + 1):
        try:
            return anotar_caso(
                caso, modelo=config.modelo, url=config.url_ollama,
                timeout=config.timeout_s,
            )  # fmt: skip
        except ErroAnotacao as exc:
            print(
                f"[ALUCINA] {caso.id}: tentativa {tentativa}/"
                f"{config.retry.max_tentativas} falhou ({exc.motivo})",
                flush=True,
            )
            if tentativa == config.retry.max_tentativas:
                raise
            time.sleep(config.retry.espera_s * tentativa)
    raise AssertionError("inalcançável: max_tentativas >= 1")


def _etapa_geracao(
    config: ConfigPipeline, dir_job: Path, checkpoint: Checkpoint
) -> dict[str, int]:
    """Gera e anota os casos ainda sem registro; retoma de onde parou.

    O estado é salvo a cada `tamanho_lote` casos processados. Casos
    descartados numa execução interrompida são tentados de novo na retomada.
    """
    casos = _le_jsonl(dir_job / "casos.jsonl", CasoTeste)
    arquivo = dir_job / "anotado.jsonl"
    feitos = _recupera_anotados(arquivo)
    descartes: list[dict] = []

    def contagens() -> dict[str, int]:
        return {
            "total": len(casos),
            "anotados": len(feitos),
            "descartes": len(descartes),
            "pendentes": len(casos) - len(feitos) - len(descartes),
        }

    pendentes = [caso for caso in casos if caso.id not in feitos]
    checkpoint(contagens())
    with (
        arquivo.open("a", encoding="utf-8", newline="\n") as saida,
        (dir_job / "anotado.descartes.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as saida_descartes,
    ):
        for numero, caso in enumerate(pendentes, start=1):
            try:
                registro = _anota_com_retry(caso, config)
            except ErroAnotacao as exc:
                descarte = {
                    "id": caso.id,
                    "motivo": exc.motivo,
                    "detalhe": exc.detalhe,
                    "tentativas": config.retry.max_tentativas,
                }
                descartes.append(descarte)
                saida_descartes.write(json.dumps(descarte, ensure_ascii=False) + "\n")
                saida_descartes.flush()
            else:
                saida.write(registro.model_dump_json() + "\n")
                saida.flush()
                feitos[caso.id] = registro
            if numero % config.tamanho_lote == 0:
                checkpoint(contagens())
                print(f"[ALUCINA] geracao: {contagens()}", flush=True)
    if casos and not feitos:
        checkpoint(contagens())
        raise ErroPipeline(
            f"nenhum caso anotado ({len(descartes)} descartes; ver "
            "anotado.descartes.jsonl). Verifique o Ollama e use 'resume'."
        )
    return contagens()


def _etapa_armazenamento(
    config: ConfigPipeline, dir_job: Path, checkpoint: Checkpoint
) -> dict[str, int]:
    registros = _le_jsonl(dir_job / "anotado.jsonl", RegistroDetector)
    if not registros:
        raise ErroPipeline("nenhum registro anotado: nada a armazenar")
    destino = dir_job / "dataset"
    manifesto = exportar_dataset(
        registros, destino, aceite_uso_etico=True, semente=config.amostragem.semente
    )
    manifesto["job"] = {"job_id": config.job_id, "config_sha256": config.hash()}
    _grava_atomico(
        destino / "manifest.json",
        json.dumps(manifesto, indent=2, ensure_ascii=False) + "\n",
    )
    from alucina.relatorio import gerar_relatorio_registros

    gerar_relatorio_registros(
        registros,
        dir_job / "relatorio",
        fatos=importar_arquivo(config.fatos),
        titulo=f"Relatório ALUCINA - {config.job_id}",
    )
    return {nome: c["total"] for nome, c in manifesto["contagens"].items()}


_EXECUTORES: dict[str, Callable[[ConfigPipeline, Path, Checkpoint], dict[str, int]]] = {
    "ingestao": _etapa_ingestao,
    "perturbacao": _etapa_perturbacao,
    "geracao": _etapa_geracao,
    "armazenamento": _etapa_armazenamento,
}


# ── ORQUESTRADOR ──


def criar_job(config: ConfigPipeline) -> Path:
    """Cria o diretório do job com a config congelada e o estado inicial."""
    verificar_destino(config.saida)
    dir_job = config.saida / config.job_id
    if (dir_job / ARQUIVO_ESTADO).exists():
        raise ErroPipeline(
            f"job '{config.job_id}' já existe em {dir_job}; "
            f"use 'resume --job {dir_job}' para continuar"
        )
    dir_job.mkdir(parents=True, exist_ok=True)
    _grava_atomico(dir_job / ARQUIVO_CONFIG, config.model_dump_json(indent=2) + "\n")
    agora = _agora()
    salvar_estado(
        dir_job,
        EstadoJob(
            job_id=config.job_id,
            config_sha256=config.hash(),
            criado_em=agora,
            atualizado_em=agora,
        ),
    )
    return dir_job


def _carrega_config_do_job(dir_job: Path, estado: EstadoJob) -> ConfigPipeline:
    caminho = dir_job / ARQUIVO_CONFIG
    try:
        config = ConfigPipeline.model_validate_json(caminho.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValidationError) as exc:
        raise ErroPipeline(f"{caminho} ausente ou inválida: {exc}") from None
    if config.hash() != estado.config_sha256:
        raise ErroPipeline(
            f"a config do job foi alterada depois da criação ({caminho}); "
            "retomar misturaria lotes diferentes. Crie um novo job com 'run'."
        )
    return config


def executar_job(dir_job: Path) -> EstadoJob:
    """Executa, em ordem, as etapas do job que ainda não foram concluídas.

    Idempotente: etapa concluída não roda de novo; a geração pula os casos já
    gravados. Qualquer interrupção marca a etapa como `interrompida` e propaga.
    """
    estado = carregar_estado(dir_job)
    config = _carrega_config_do_job(dir_job, estado)
    for nome in ETAPAS:
        etapa = estado.etapas[nome]
        if etapa.status == "concluida":
            continue
        etapa.status, etapa.iniciada_em, etapa.erro = "em_andamento", _agora(), None
        salvar_estado(dir_job, estado)
        print(f"[ALUCINA] {config.job_id}: etapa {nome}...", flush=True)

        def checkpoint(contagens: dict[str, int], etapa: EstadoEtapa = etapa) -> None:
            etapa.contagens = contagens
            salvar_estado(dir_job, estado)

        try:
            etapa.contagens = _EXECUTORES[nome](config, dir_job, checkpoint)
        except BaseException as exc:
            etapa.status, etapa.erro = "interrompida", f"{type(exc).__name__}: {exc}"
            salvar_estado(dir_job, estado)
            raise
        etapa.status, etapa.concluida_em = "concluida", _agora()
        salvar_estado(dir_job, estado)
        print(
            f"[ALUCINA] {config.job_id}: {nome} concluida {etapa.contagens}", flush=True
        )
    return estado


# ── PROVENIÊNCIA ──


def _por_id(caminho: Path, modelo: type[TModelo]) -> dict[str, TModelo]:
    return (
        {item.id: item for item in _le_jsonl(caminho, modelo)}
        if caminho.exists()
        else {}
    )


def rastrear_amostra(dir_job: str | Path, amostra_id: str) -> dict:
    """Cadeia completa de uma amostra: job -> fato-fonte -> caso -> saída -> split.

    Liga os arquivos do job pelo `id` do caso (`<fato_id>-<operador>`) e pelo
    `fato_id`; não depende de campos extras no contrato do detector.
    """
    dir_job = Path(dir_job)
    estado = carregar_estado(dir_job)
    caso = _por_id(dir_job / "casos.jsonl", CasoTeste).get(amostra_id)
    if caso is None:
        raise ErroPipeline(
            f"amostra '{amostra_id}' não encontrada no job {estado.job_id}"
        )
    fato = _por_id(dir_job / "fatos.jsonl", FatoTeste)[caso.fato_id]
    registro = _por_id(dir_job / "anotado.jsonl", RegistroDetector).get(amostra_id)
    split = next(
        (
            nome
            for nome in ("train", "val", "test")
            if amostra_id
            in _por_id(dir_job / "dataset" / f"{nome}.jsonl", RegistroDetector)
        ),
        None,
    )
    saida = None
    if registro is not None:
        saida = registro.model_dump(
            mode="json",
            include={
                "model_output", "gold_label", "hallucination_type", "label_source",
                "judge_justificativa", "modelo_gerador", "sampling_params",
            },
        )  # fmt: skip
    return {
        "job": {"job_id": estado.job_id, "config_sha256": estado.config_sha256},
        "fato": fato.model_dump(mode="json"),
        "caso": caso.model_dump(mode="json"),
        "saida": saida,
        "split": split,
    }


# ── STATUS ──


def _linhas_completas(caminho: Path) -> int:
    """Linhas terminadas em quebra de linha (somente leitura; ignora linha cortada)."""
    return caminho.read_bytes().count(b"\n") if caminho.exists() else 0


def relatorio_status(dir_job: str | Path) -> str:
    """Texto do `status`: etapas, contagens e progresso real da geração.

    Somente leitura: não trunca nem regrava nenhum arquivo do job.
    """
    dir_job = Path(dir_job)
    estado = carregar_estado(dir_job)
    cabecalho = (
        f"[ALUCINA] job {estado.job_id} (config sha256 {estado.config_sha256[:12]}, "
        f"criado {estado.criado_em}, atualizado {estado.atualizado_em})"
    )
    linhas = [cabecalho]
    for nome in ETAPAS:
        etapa = estado.etapas[nome]
        contagens = " ".join(f"{k}={v}" for k, v in etapa.contagens.items())
        linha = f"  {nome:<14}{etapa.status:<14}{contagens}".rstrip()
        if etapa.erro:
            linha += f"  erro: {etapa.erro}"
        linhas.append(linha)
    casos = dir_job / "casos.jsonl"
    if casos.exists():
        linhas.append(
            f"[ALUCINA] progresso da geracao: "
            f"{_linhas_completas(dir_job / 'anotado.jsonl')}/{_linhas_completas(casos)}"
            " casos anotados no disco"
        )
    if any(estado.etapas[nome].status != "concluida" for nome in ETAPAS):
        linhas.append(
            "[ALUCINA] para continuar: python -m alucina.pipeline "
            f"resume --job {dir_job} --aceito-uso-etico"
        )
    return "\n".join(linhas)


# ── CLI ──


def _argumentos(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m alucina.pipeline")
    sub = parser.add_subparsers(dest="comando", required=True)
    run = sub.add_parser("run", help="cria e executa um job a partir da config")
    run.add_argument("--config", type=Path, required=True)
    resume = sub.add_parser("resume", help="continua um job interrompido")
    status = sub.add_parser("status", help="mostra etapas e progresso de um job")
    for comando in (resume, status):
        comando.add_argument("--job", type=Path, required=True, help="diretório do job")
    for comando in (run, resume):
        comando.add_argument(
            "--aceito-uso-etico",
            action="store_true",
            help="confirma o uso ético do dataset (conteúdo fabricado)",
        )
    return parser.parse_args(argv)


def _exige_aceite(args: argparse.Namespace) -> bool:
    if args.aceito_uso_etico:
        return True
    print(
        "[ALUCINA] ERRO: o job exporta conteúdo fabricado e exige --aceito-uso-etico.\n"
        f"[ALUCINA] {AVISO_USO_ETICO}",
        flush=True,
    )
    return False


def main(argv: list[str] | None = None) -> int:
    """CLI: `run --config`, `resume --job`, `status --job`. Erro de uso -> 2."""
    args = _argumentos(sys.argv[1:] if argv is None else argv)
    try:
        if args.comando == "status":
            print(relatorio_status(args.job), flush=True)
            return 0
        if not _exige_aceite(args):
            return 2
        if args.comando == "run":
            dir_job = criar_job(carregar_config(args.config))
        else:
            dir_job = args.job
        try:
            executar_job(dir_job)
        except KeyboardInterrupt:
            print("[ALUCINA] interrompido pelo usuario; estado salvo.", flush=True)
            print(relatorio_status(dir_job), flush=True)
            return 130
    except (ErroPipeline, PermissionError) as exc:
        print(f"[ALUCINA] ERRO: {exc}", flush=True)
        return 2
    print(relatorio_status(dir_job), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
