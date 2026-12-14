"""Importadores de fatos de teste (JSON, CSV, TXT) para o schema canônico.

Formatos aceitos (UTF-8, com ou sem BOM):

- JSON: lista de objetos com os campos do schema (`entities` é lista de textos).
- CSV: cabeçalho com os nomes dos campos; `entities` separadas por ";".
- TXT: um registro por bloco, blocos separados por linha em branco; cada linha
  no formato `campo: valor`; `entities` separadas por ";"; linhas iniciadas por
  "#" são comentários.

Toda importação é tudo-ou-nada: no primeiro erro levanta `ErroValidacao` com
arquivo, linha e campo, e nenhum registro é devolvido.
"""

import csv
import io
import json
from collections.abc import Callable
from pathlib import Path

from alucina.schema import CAMPOS, CAMPOS_OBRIGATORIOS, FatoTeste
from alucina.validacao import ErroValidacao, RegistroBruto, validar_registros

SEPARADOR_ENTIDADES = ";"


# ── UTILITÁRIOS ──


def _linha_do_indice(texto: str, indice: int) -> int:
    return texto.count("\n", 0, indice) + 1


def _divide_entidades(valor: str) -> list[str]:
    return [e.strip() for e in valor.split(SEPARADOR_ENTIDADES) if e.strip()]


def _pula_espacos(texto: str, indice: int) -> int:
    while indice < len(texto) and texto[indice] in " \t\r\n":
        indice += 1
    return indice


# ── JSON ──


def _registra_linhas_dos_itens(
    texto: str,
    inicio: int,
    chave: str,
    registro: RegistroBruto,
    decoder: json.JSONDecoder,
) -> None:
    """Guarda a linha de cada item de uma lista JSON como "<chave>.<índice>"."""
    indice = _pula_espacos(texto, inicio + 1)
    posicao = 0
    while texto[indice] != "]":
        registro.linhas_campos[f"{chave}.{posicao}"] = _linha_do_indice(texto, indice)
        _, fim = decoder.raw_decode(texto, indice)
        indice = _pula_espacos(texto, fim)
        if texto[indice] == ",":
            indice = _pula_espacos(texto, indice + 1)
        posicao += 1


def _le_objeto_json(
    texto: str, inicio: int, decoder: json.JSONDecoder
) -> RegistroBruto:
    """Lê um objeto JSON (sintaxe já validada) guardando a linha de cada chave."""
    registro = RegistroBruto(dados={}, linha=_linha_do_indice(texto, inicio))
    indice = _pula_espacos(texto, inicio + 1)
    while texto[indice] != "}":
        chave, fim = decoder.raw_decode(texto, indice)
        registro.linhas_campos[chave] = _linha_do_indice(texto, indice)
        indice = _pula_espacos(texto, _pula_espacos(texto, fim) + 1)  # pula ":"
        registro.dados[chave], fim = decoder.raw_decode(texto, indice)
        if texto[indice] == "[":
            _registra_linhas_dos_itens(texto, indice, chave, registro, decoder)
        indice = _pula_espacos(texto, fim)
        if texto[indice] == ",":
            indice = _pula_espacos(texto, indice + 1)
    return registro


def ler_json(texto: str) -> list[RegistroBruto]:
    try:
        json.loads(texto)
    except json.JSONDecodeError as exc:
        raise ErroValidacao(f"JSON inválido: {exc.msg}", exc.lineno) from None

    decoder = json.JSONDecoder()
    indice = _pula_espacos(texto, 0)
    if texto[indice] != "[":
        raise ErroValidacao(
            "a raiz do JSON deve ser uma lista de fatos",
            _linha_do_indice(texto, indice),
        )

    registros = []
    indice = _pula_espacos(texto, indice + 1)
    while texto[indice] != "]":
        if texto[indice] != "{":
            raise ErroValidacao(
                "cada fato deve ser um objeto JSON", _linha_do_indice(texto, indice)
            )
        registros.append(_le_objeto_json(texto, indice, decoder))
        _, fim = decoder.raw_decode(texto, indice)
        indice = _pula_espacos(texto, fim)
        if texto[indice] == ",":
            indice = _pula_espacos(texto, indice + 1)
    return registros


# ── CSV ──


def _valida_cabecalho(cabecalho: list[str]) -> list[str]:
    colunas = [c.strip() for c in cabecalho]
    vistas: set[str] = set()
    for coluna in colunas:
        if coluna not in CAMPOS:
            raise ErroValidacao(
                f"coluna desconhecida (permitidas: {', '.join(CAMPOS)})", 1, coluna
            )
        if coluna in vistas:
            raise ErroValidacao("coluna duplicada no cabeçalho", 1, coluna)
        vistas.add(coluna)
    for obrigatoria in CAMPOS_OBRIGATORIOS:
        if obrigatoria not in vistas:
            raise ErroValidacao(
                "coluna obrigatória ausente no cabeçalho", 1, obrigatoria
            )
    return colunas


def ler_csv(texto: str) -> list[RegistroBruto]:
    leitor = csv.reader(io.StringIO(texto, newline=""))
    try:
        cabecalho = next(leitor, None)
        if not cabecalho:
            raise ErroValidacao("CSV sem cabeçalho", 1)
        colunas = _valida_cabecalho(cabecalho)

        registros = []
        fim_anterior = leitor.line_num
        for celulas in leitor:
            inicio, fim_anterior = fim_anterior + 1, leitor.line_num
            if not any(c.strip() for c in celulas):
                continue
            if len(celulas) > len(colunas):
                raise ErroValidacao(
                    f"linha tem {len(celulas)} colunas; o cabeçalho tem {len(colunas)}",
                    inicio,
                )
            dados: dict = {}
            for coluna, valor in zip(colunas, celulas):
                if coluna == "entities":
                    dados[coluna] = _divide_entidades(valor)
                elif valor.strip() or coluna in CAMPOS_OBRIGATORIOS:
                    dados[coluna] = valor
            registros.append(RegistroBruto(dados, inicio, {c: inicio for c in dados}))
    except csv.Error as exc:
        raise ErroValidacao(f"CSV inválido: {exc}", leitor.line_num) from None
    return registros


# ── TXT ──


def ler_txt(texto: str) -> list[RegistroBruto]:
    registros: list[RegistroBruto] = []
    atual: RegistroBruto | None = None
    for numero, linha in enumerate(texto.splitlines(), start=1):
        conteudo = linha.strip()
        if not conteudo:
            atual = None
            continue
        if conteudo.startswith("#"):
            continue
        campo, separador, valor = conteudo.partition(":")
        campo, valor = campo.strip(), valor.strip()
        if not separador or not campo:
            raise ErroValidacao("linha fora do formato 'campo: valor'", numero)
        if atual is None:
            atual = RegistroBruto(dados={}, linha=numero)
            registros.append(atual)
        if campo in atual.dados:
            raise ErroValidacao("campo repetido no mesmo registro", numero, campo)
        atual.dados[campo] = _divide_entidades(valor) if campo == "entities" else valor
        atual.linhas_campos[campo] = numero
    return registros


# ── API PÚBLICA ──


LEITORES: dict[str, Callable[[str], list[RegistroBruto]]] = {
    ".json": ler_json,
    ".csv": ler_csv,
    ".txt": ler_txt,
}


def _decodifica(conteudo: bytes) -> str:
    try:
        return conteudo.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        linha = conteudo.count(b"\n", 0, exc.start) + 1
        raise ErroValidacao("arquivo não está em UTF-8", linha) from None


def importar_texto(texto: str, formato: str) -> list[FatoTeste]:
    """Importa fatos de um texto no formato dado ("json", "csv" ou "txt")."""
    leitor = LEITORES.get(f".{formato.lower().lstrip('.')}")
    if leitor is None:
        raise ErroValidacao(
            f"formato '{formato}' não suportado (use: {', '.join(LEITORES)})"
        )
    return validar_registros(leitor(texto))


def importar_arquivo(caminho: str | Path) -> list[FatoTeste]:
    """Importa um arquivo .json, .csv ou .txt para registros canônicos."""
    caminho = Path(caminho)
    try:
        if caminho.suffix.lower() not in LEITORES:
            raise ErroValidacao(
                f"extensão '{caminho.suffix}' não suportada (use: {', '.join(LEITORES)})"
            )
        return importar_texto(_decodifica(caminho.read_bytes()), caminho.suffix)
    except ErroValidacao as exc:
        raise exc.com_arquivo(caminho.name) from None
