"""Relatório de qualidade do dataset ALUCINA (E07.006).

Este módulo é isolado do pipeline RAG: lê registros já anotados e gera
agregações, Markdown, HTML e JSON sem importar rag_core.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable, Sequence

from alucina.contrato_detector import VERSAO_CONTRATO
from alucina.importadores import importar_arquivo
from alucina.schema import FatoTeste
from alucina.vocabulario import OPERADORES, TIPOS_ALUCINACAO

RAIZ_REPOSITORIO = Path(__file__).resolve().parent.parent
DIRETORIO_PADRAO = RAIZ_REPOSITORIO / "data" / "alucina" / "relatorios"


class ErroRelatorio(RuntimeError):
    """Entrada inválida ou impossível de agregar."""


def _normaliza_legado(item: dict) -> dict:
    judge = item.get("judge") or {}
    operador = str(item.get("operador") or "DESCONHECIDO")
    esperado = str(item.get("tipo_alucinacao") or "nenhuma")
    observado = str(judge.get("tipo_observado") or "nenhuma")
    detectada = bool(judge.get("alucinacao_detectada"))
    if not detectada:
        observado = "nenhuma"
    return {
        "id": f"legado-{operador}",
        "fato_id": f"legado-{operador}",
        "operator": operador,
        "expected_hallucination_type": esperado,
        "gold_label": 1 if detectada else 0,
        "hallucination_type": observado,
        "source_fact": str(item.get("fato_base") or ""),
    }


def _normaliza_registro(item: dict) -> dict:
    """Aceita RegistroDetector e o formato legado da evidência O5–O8."""
    if "tipo_alucinacao" in item or "judge" in item:
        return _normaliza_legado(item)
    try:
        gold_label = int(item["gold_label"])
        observado = str(item["hallucination_type"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ErroRelatorio(f"registro inválido: {exc}") from None
    return {
        "id": str(item.get("id") or ""),
        "fato_id": str(item.get("fato_id") or ""),
        "operator": str(item.get("operator") or ""),
        "expected_hallucination_type": str(item.get("expected_hallucination_type") or "nenhuma"),
        "gold_label": gold_label,
        "hallucination_type": observado,
        "source_fact": str(item.get("source_fact") or ""),
    }


def ler_registros(entradas: Iterable[str | Path]) -> list[dict]:
    """Lê JSONL, JSON ou diretórios; remove duplicatas pelo id."""
    registros: list[dict] = []
    vistos: set[str] = set()

    arquivos: list[Path] = []
    for entrada in entradas:
        caminho = Path(entrada)
        if caminho.is_dir():
            arquivos.extend(sorted(p for p in caminho.rglob("*") if p.suffix.lower() in {".json", ".jsonl"}))
        elif caminho.is_file():
            arquivos.append(caminho)
        else:
            raise ErroRelatorio(f"entrada não encontrada: {caminho}")

    for caminho in arquivos:
        if caminho.name in {"manifest.json", "config.json", "estado.json"}:
            continue
        try:
            texto = caminho.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ErroRelatorio(f"arquivo não está em UTF-8: {caminho}") from None

        itens: list[dict]
        if caminho.suffix.lower() == ".jsonl":
            itens = []
            for numero, linha in enumerate(texto.splitlines(), start=1):
                if not linha.strip():
                    continue
                try:
                    item = json.loads(linha)
                except json.JSONDecodeError as exc:
                    raise ErroRelatorio(f"{caminho}:{numero}: JSON inválido: {exc.msg}") from None
                if not isinstance(item, dict):
                    raise ErroRelatorio(f"{caminho}:{numero}: item deve ser um objeto")
                itens.append(item)
        else:
            try:
                dados = json.loads(texto)
            except json.JSONDecodeError as exc:
                raise ErroRelatorio(f"{caminho}: JSON inválido: {exc.msg}") from None
            itens = dados if isinstance(dados, list) else [dados]
            if not all(isinstance(item, dict) for item in itens):
                raise ErroRelatorio(f"{caminho}: a raiz JSON deve conter objetos")

        for item in itens:
            normalizado = _normaliza_registro(item)
            identificador = normalizado["id"] or (
                f"{normalizado['fato_id']}-{normalizado['operator']}"
            )
            normalizado["id"] = identificador
            if identificador not in vistos:
                vistos.add(identificador)
                registros.append(normalizado)

    if not registros:
        raise ErroRelatorio("nenhum registro encontrado nas entradas")
    return registros


def _taxa(numerador: int, denominador: int) -> float:
    return round(numerador / denominador, 6) if denominador else 0.0


def _percentual(numerador: int, denominador: int) -> str:
    if not denominador:
        return "0.0%"
    return f"{100 * numerador / denominador:.1f}%"


def agregar(
    registros: Sequence[dict],
    fatos: Sequence[FatoTeste] | None = None,
) -> dict:
    """Agrega contagens, taxas, matrizes e diversidade."""
    total = len(registros)
    operadores = list(OPERADORES)
    tipos = list(TIPOS_ALUCINACAO)

    por_operador: dict[str, dict] = {}
    operador_observado: Counter = Counter()
    matriz: dict[str, dict[str, int]] = {}
    matriz_esperado: dict[str, dict[str, int]] = {}

    for operador in operadores:
        amostras = [r for r in registros if r["operator"] == operador]
        detectadas = sum(r["gold_label"] == 1 for r in amostras)
        observados = Counter(r["hallucination_type"] for r in amostras)
        por_operador[operador] = {
            "amostras": len(amostras),
            "alucinacoes_detectadas": detectadas,
            "taxa_alucinacao": _taxa(detectadas, len(amostras)),
            "por_tipo_observado": {
                tipo: observados[tipo] for tipo in tipos
            },
        }
        matriz[operador] = {tipo: observados[tipo] for tipo in tipos}
        operador_observado.update(observados)

    por_tipo_esperado = Counter(r["expected_hallucination_type"] for r in registros)
    por_tipo_observado = Counter(r["hallucination_type"] for r in registros)
    por_tipo: dict[str, dict] = {}
    for tipo in tipos:
        amostras_tipo = sum(r["hallucination_type"] == tipo for r in registros)
        por_tipo[tipo] = {
            "contagem_observada": amostras_tipo,
            "taxa_sobre_total": _taxa(amostras_tipo, total),
            "contagem_esperada": por_tipo_esperado[tipo],
        }

    pares_esperado_observado = Counter(
        (r["expected_hallucination_type"], r["hallucination_type"])
        for r in registros
    )
    for esperado in tipos:
        matriz_esperado[esperado] = {
            observado: pares_esperado_observado[(esperado, observado)]
            for observado in tipos
        }

    fatos = list(fatos or [])
    entidades = sorted({
        entidade.lower()
        for fato in fatos
        for entidade in fato.entities
    })
    dominios = sorted({fato.domain for fato in fatos if fato.domain})
    fato_ids = {r["fato_id"] for r in registros if r["fato_id"]}

    return {
        "gerado_em": datetime.now(UTC).isoformat(timespec="seconds"),
        "versao_contrato": VERSAO_CONTRATO,
        "resumo": {
            "amostras": total,
            "amostras_unicas": len({r["id"] for r in registros}),
            "alucinacoes": sum(r["gold_label"] == 1 for r in registros),
            "taxa_alucinacao": _taxa(
                sum(r["gold_label"] == 1 for r in registros),
                total,
            ),
            "fatos": len(fato_ids),
            "entidades_unicas": len(entidades),
            "dominios": len(dominios),
        },
        "por_operador": por_operador,
        "por_tipo": por_tipo,
        "por_tipo_observado": dict(sorted(por_tipo_observado.items())),
        "matriz_operador_tipo": matriz,
        "matriz_tipo_esperado_observado": matriz_esperado,
        "diversidade": {
            "amostras_unicas": len({r["id"] for r in registros}),
            "entidades_unicas": entidades,
            "dominios": dominios,
            "fatos_unicos": len(fato_ids),
        },
        "contrato": {
            "versao": VERSAO_CONTRATO,
            "schema": "alucina/registro_detector.schema.json",
            "vinculo": "US-02 / FatoTeste",
        },
    }


def _tabela(headers: Sequence[str], linhas: Sequence[Sequence[str]]) -> str:
    cabecalho = "| " + " | ".join(headers) + " |\n"
    separador = "| " + " | ".join("---" for _ in headers) + " |\n"
    corpo = "".join("| " + " | ".join(str(c) for c in linha) + " |\n" for linha in linhas)
    return cabecalho + separador + corpo


def gerar_markdown(relatorio: dict) -> str:
    resumo = relatorio["resumo"]
    linhas = [
        "# Relatório de qualidade do dataset ALUCINA",
        "",
        f"- Gerado em: {relatorio['gerado_em']}",
        f"- Versão do contrato: {relatorio['versao_contrato']}",
        "",
        "## Resumo",
        "",
        f"- Amostras únicas: **{resumo['amostras_unicas']}**",
        f"- Alucinações detectadas: **{resumo['alucinacoes']}**",
        f"- Taxa geral: **{_percentual(resumo['alucinacoes'], resumo['amostras'])}**",
        f"- Fatos únicos: **{resumo['fatos']}**",
        f"- Entidades únicas: **{resumo['entidades_unicas']}**",
        f"- Domínios: **{resumo['dominios']}**",
        "",
        "## Cobertura por operador",
        "",
    ]
    operadores = [
        [
            operador,
            dados["amostras"],
            dados["alucinacoes_detectadas"],
            _percentual(dados["alucinacoes_detectadas"], dados["amostras"]),
        ]
        for operador, dados in relatorio["por_operador"].items()
    ]
    linhas.append(_tabela(["Operador", "Amostras", "Alucinações", "Taxa"], operadores))
    linhas += ["", "## Taxa por tipo observado", ""]
    tipos = [
        [
            tipo,
            dados["contagem_observada"],
            dados["contagem_esperada"],
            _percentual(dados["contagem_observada"], resumo["amostras"]),
        ]
        for tipo, dados in relatorio["por_tipo"].items()
    ]
    linhas.append(_tabela(["Tipo", "Observado", "Esperado", "Taxa sobre total"], tipos))
    linhas += ["", "## Matriz operador × tipo observado", ""]

    tipos = list(TIPOS_ALUCINACAO)
    matriz_linhas = [
        [operador]
        + [relatorio["matriz_operador_tipo"][operador][tipo] for tipo in tipos]
        for operador in OPERADORES
    ]
    linhas.append(_tabela(["Operador", *tipos], matriz_linhas))
    linhas += ["", "## Matrizes tipo esperado × observado", ""]
    matriz_esperada = [
        [esperado]
        + [relatorio["matriz_tipo_esperado_observado"][esperado][observado] for observado in tipos]
        for esperado in tipos
    ]
    linhas.append(_tabela(["Esperado \\ Observado", *tipos], matriz_esperada))
    linhas += [
        "",
        "## Vínculo com o contrato",
        "",
        f"- Versão: `{relatorio['contrato']['versao']}`",
        f"- Schema: `{relatorio['contrato']['schema']}`",
        f"- Origem: `{relatorio['contrato']['vinculo']}`",
        "",
    ]
    return "\n".join(linhas)


def gerar_html(relatorio: dict) -> str:
    markdown = gerar_markdown(relatorio)
    def linhas_para_html(texto: str) -> str:
        saida = []
        in_table = False
        for linha in texto.splitlines():
            if linha.startswith("|"):
                celulas = [c.strip() for c in linha.strip("|").split("|")]
                if all(set(c) <= {"-", " "} for c in celulas):
                    continue
                if not in_table:
                    saida.append("<table><thead><tr>")
                    saida.extend(f"<th>{html.escape(c)}</th>" for c in celulas)
                    saida.append("</tr></thead><tbody>")
                    in_table = True
                else:
                    saida.append("<tr>")
                    saida.extend(f"<td>{html.escape(c)}</td>" for c in celulas)
                    saida.append("</tr>")
            else:
                if in_table:
                    saida.append("</tbody></table>")
                    in_table = False
                if not linha:
                    saida.append("<br>")
                elif linha.startswith("# "):
                    saida.append(f"<h1>{html.escape(linha[2:])}</h1>")
                elif linha.startswith("## "):
                    saida.append(f"<h2>{html.escape(linha[3:])}</h2>")
                elif linha.startswith("- "):
                    saida.append(f"<li>{html.escape(linha[2:].replace('**', ''))}</li>")
                else:
                    saida.append(html.escape(linha))
        if in_table:
            saida.append("</tbody></table>")
        return "\n".join(saida)

    corpo = linhas_para_html(markdown)
    return (
        "<!doctype html><html lang=\"pt-BR\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>Relatório ALUCINA</title>"
        "<style>body{font-family:Arial,sans-serif;max-width:1100px;margin:auto;padding:24px}"
        "table{border-collapse:collapse;width:100%;margin:12px 0}"
        "th,td{border:1px solid #bbb;padding:8px;text-align:left}"
        "th{background:#f2f2f2}li{margin:4px 0}</style></head><body>"
        f"{corpo}</body></html>\n"
    )


def gerar_relatorio(
    entradas: Iterable[str | Path],
    saida: str | Path = DIRETORIO_PADRAO,
    *,
    fatos: Iterable[FatoTeste] | Iterable[str | Path] | None = None,
    titulo: str = "Relatório de qualidade ALUCINA",
) -> dict:
    """Gera JSON, Markdown e HTML em uma pasta."""
    registros = ler_registros(entradas)

    fatos_objetos: list[FatoTeste] = []
    if fatos:
        for fato in fatos:
            if isinstance(fato, FatoTeste):
                fatos_objetos.append(fato)
            else:
                fatos_objetos.extend(importar_arquivo(fato))

    relatorio = agregar(registros, fatos_objetos)
    relatorio["titulo"] = titulo
    destino = Path(saida)
    destino.mkdir(parents=True, exist_ok=True)
    (destino / "relatorio.json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (destino / "relatorio.md").write_text(
        gerar_markdown(relatorio),
        encoding="utf-8",
    )
    (destino / "relatorio.html").write_text(
        gerar_html(relatorio),
        encoding="utf-8",
    )
    return relatorio


def gerar_relatorio_registros(
    registros: Sequence[dict],
    saida: str | Path,
    *,
    fatos: Sequence[FatoTeste] | None = None,
    titulo: str = "Relatório de qualidade ALUCINA",
) -> dict:
    """API direta para integração do pipeline, sem leitura de arquivos."""
    relatorio = agregar(
        [_normaliza_registro(r.model_dump() if hasattr(r, "model_dump") else r) for r in registros],
        fatos,
    )
    relatorio["titulo"] = titulo
    destino = Path(saida)
    destino.mkdir(parents=True, exist_ok=True)
    (destino / "relatorio.json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (destino / "relatorio.md").write_text(
        gerar_markdown(relatorio),
        encoding="utf-8",
    )
    (destino / "relatorio.html").write_text(
        gerar_html(relatorio),
        encoding="utf-8",
    )
    return relatorio


def _argumentos(argv: Sequence[str]) -> argparse.Namespace:
    raiz = RAIZ_REPOSITORIO
    parser = argparse.ArgumentParser(
        prog="python -m alucina.relatorio",
        description="Gera relatório de qualidade do dataset ALUCINA.",
    )
    parser.add_argument(
        "--entrada",
        nargs="+",
        type=Path,
        default=[raiz / "evidencia_E07_002_alucina.json"],
        help="Arquivos JSON/JSONL ou diretórios com registros.",
    )
    parser.add_argument(
        "--fatos",
        nargs="+",
        type=Path,
        default=[raiz / "tests" / "fixtures" / "alucina" / "fatos_citros.json"],
        help="Arquivos de fatos usados para entidades e domínios.",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=DIRETORIO_PADRAO,
        help="Diretório de saída dos relatórios.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _argumentos(sys.argv[1:] if argv is None else argv)
    try:
        relatorio = gerar_relatorio(args.entrada, args.saida, fatos=args.fatos)
    except ErroRelatorio as exc:
        print(f"[ALUCINA] ERRO: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[ALUCINA] ERRO: {exc}", file=sys.stderr)
        return 1
    resumo = relatorio["resumo"]
    print(
        f"[ALUCINA] relatório gerado em {args.saida}: "
        f"{resumo['amostras_unicas']} amostras, "
        f"{resumo['alucinacoes']} alucinações",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
