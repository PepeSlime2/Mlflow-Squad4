"""Pipeline E07.007: fatos → casos O1–O8 + controle → anotação pelo juiz → splits.

    .venv/Scripts/python -X utf8 -m alucina.gerar_dataset --aceito-uso-etico

Exige o Ollama com o modelo juiz/gerador (`OLLAMA_MODEL`, padrão llama3.1:8b).
A anotação é gravada caso a caso em `<saida>/anotado.jsonl` e retoma de onde
parou se interrompida.
"""

import argparse
import sys
from pathlib import Path

from alucina.anotacao import anotar_lote
from alucina.casos import carregar_casos_o6_o7, montar_casos
from alucina.contrato_detector import AVISO_USO_ETICO
from alucina.exportacao import DIRETORIO_PADRAO, exportar_dataset, verificar_destino
from alucina.importadores import importar_arquivo
from alucina_operadores import OLLAMA_MODEL, OLLAMA_URL

_FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "alucina"


def _argumentos(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m alucina.gerar_dataset")
    parser.add_argument("--fatos", type=Path, default=_FIXTURES / "fatos_citros.json")
    parser.add_argument(
        "--casos-o6-o7", type=Path, default=_FIXTURES / "casos_o6_o7_citros.json"
    )
    parser.add_argument("--saida", type=Path, default=DIRETORIO_PADRAO)
    parser.add_argument("--semente", type=int, default=0)
    parser.add_argument("--modelo", default=OLLAMA_MODEL)
    parser.add_argument("--url", default=OLLAMA_URL)
    parser.add_argument(
        "--aceito-uso-etico",
        action="store_true",
        help="confirma o uso ético do dataset (conteúdo fabricado)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _argumentos(sys.argv[1:] if argv is None else argv)
    if not args.aceito_uso_etico:
        print(
            "[ALUCINA] ERRO: exportação exige --aceito-uso-etico.\n"
            f"[ALUCINA] {AVISO_USO_ETICO}",
            flush=True,
        )
        return 2
    verificar_destino(args.saida)

    fatos = importar_arquivo(args.fatos)
    resultado_casos = montar_casos(
        fatos, carregar_casos_o6_o7(args.casos_o6_o7), args.semente
    )
    print(
        f"[ALUCINA] {len(fatos)} fatos -> {len(resultado_casos.casos)} casos "
        f"({len(resultado_casos.nao_aplicaveis)} pares nao aplicaveis)",
        flush=True,
    )

    anotacao = anotar_lote(
        resultado_casos.casos,
        args.saida / "anotado.jsonl",
        modelo=args.modelo,
        url=args.url,
    )
    print(
        f"[ALUCINA] anotados={len(anotacao.registros)} descartes={len(anotacao.descartes)}",
        flush=True,
    )
    if not anotacao.registros:
        print("[ALUCINA] ERRO: nenhum registro anotado; nada a exportar.", flush=True)
        return 1

    manifesto = exportar_dataset(
        anotacao.registros, args.saida, aceite_uso_etico=True, semente=args.semente
    )
    for nome, contagem in manifesto["contagens"].items():
        print(
            f"[ALUCINA] {nome}: {contagem['total']} registros, {contagem['fatos']} fatos, "
            f"tipos={contagem['por_tipo']}",
            flush=True,
        )
    print(f"[ALUCINA] dataset exportado em {args.saida}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
