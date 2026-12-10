# -*- coding: utf-8 -*-
"""Duas mudanças para testar no RAG do Agente SB100 em produção (E07.012).

1. expandir_tabelas(): depois da busca, para cada trecho de TEXTO que cita
   "Tabela N", junta os trechos de TABELA da mesma página do mesmo documento,
   logo depois dele. Não precisa revetorizar: é um scroll no Qdrant pelo
   número da página. Motivo: na P43 a tabela certa estava na coleção, mas só
   aparecia na posição 47 da busca; o texto que cita a tabela vinha em 2º e 3º.

2. INSTRUCAO_TABELA: texto para acrescentar ao fim do prompt de resposta. Faz o
   modelo dizer tabela, classe e coluna antes de ler o valor. Motivo: com a
   tabela certa no contexto, o qwen3:8b lia sempre a primeira sub-coluna
   (0 de 3 certas); com a instrução, 3 de 3.

Uso (formato da API REST do Qdrant, /points/query):

    pontos = resposta_do_qdrant["result"]["points"]          # [{"id","score","payload"}]
    pontos = expandir_tabelas(pontos, QDRANT_URL, QDRANT_API_KEY, COLECAO)
    prompt = prompt_de_resposta + INSTRUCAO_TABELA

Com qdrant-client, converta antes:
    pontos = [{"id": p.id, "score": p.score, "payload": p.payload} for p in res.points]

Campos de payload usados (os da coleção sb100_1024_struct_*): content, tipo,
pagina_pdf (ou paginas), pdf_id, titulo, file. Ajuste CAMPOS se forem outros.
"""
from __future__ import annotations

import re

import requests

CAMPOS = {"texto": "content", "tipo": "tipo", "pagina": ("pagina_pdf", "paginas"),
          "documento": ("pdf_id", "titulo", "file")}
CITA_TABELA = re.compile(r"\bTabela\s+\d+", re.I)

INSTRUCAO_TABELA = """

Se a resposta vier de uma tabela, antes de dar os valores:
1. diga qual tabela usa (título) e por que ela é a certa para o caso da pergunta \
(cultura, destino da produção, fase);
2. para cada valor pedido, escreva a classe que a pergunta indica e o cabeçalho exato \
da coluna correspondente;
3. diga a linha e só então leia o valor no cruzamento da linha com essa coluna."""


def _paginas(payload: dict) -> list:
    for campo in CAMPOS["pagina"]:
        v = payload.get(campo)
        if v not in (None, "", []):
            return [x for x in (v if isinstance(v, (list, tuple)) else [v]) if x not in (None, "")]
    return []


def _mesmo_documento(a: dict, b: dict) -> bool:
    for campo in CAMPOS["documento"]:
        if a.get(campo) and b.get(campo):
            return a[campo] == b[campo]
    return False


def tabelas_da_pagina(url: str, api_key: str, colecao: str, ponto: dict, *,
                      sessao: requests.Session | None = None, timeout: int = 30) -> list[dict]:
    """Trechos de tabela das páginas do ponto, no mesmo documento."""
    s = sessao or requests
    paginas = _paginas(ponto.get("payload") or {})
    if not paginas:
        return []
    fim = f"{url.rstrip('/')}/collections/{colecao}/points/scroll"
    achados = {}
    for campo in CAMPOS["pagina"]:
        # o número da página pode estar gravado como inteiro ou como texto
        for valores in ([int(p) for p in paginas if str(p).isdigit()], [str(p) for p in paginas]):
            if not valores:
                continue
            corpo = {"filter": {"must": [{"key": campo, "match": {"any": valores}}]},
                     "limit": 256, "with_payload": True, "with_vector": False}
            try:
                r = s.post(fim, json=corpo, headers={"api-key": api_key}, timeout=timeout)
                r.raise_for_status()
            except requests.RequestException:
                continue  # campo inexistente ou de outro tipo: tenta o próximo
            for p in r.json()["result"]["points"]:
                pl = p.get("payload") or {}
                if pl.get(CAMPOS["tipo"]) == "tabela" and _mesmo_documento(pl, ponto["payload"]):
                    achados[str(p["id"])] = {"id": p["id"], "score": 0.0, "payload": pl}
            if achados:
                break
        if achados:
            break
    return list(achados.values())


def expandir_tabelas(pontos: list[dict], url: str, api_key: str, colecao: str, *,
                     sessao: requests.Session | None = None, max_extras: int = 4) -> list[dict]:
    """Os mesmos pontos, na mesma ordem, com as tabelas citadas logo depois de cada
    trecho de texto que as cita. No máximo `max_extras` tabelas novas no total."""
    saida, vistos, extras = [], {str(p["id"]) for p in pontos}, 0
    for p in pontos:
        saida.append(p)
        pl = p.get("payload") or {}
        if extras >= max_extras or pl.get(CAMPOS["tipo"]) == "tabela":
            continue
        if not CITA_TABELA.search(pl.get(CAMPOS["texto"]) or ""):
            continue
        for t in tabelas_da_pagina(url, api_key, colecao, p, sessao=sessao):
            if str(t["id"]) not in vistos and extras < max_extras:
                vistos.add(str(t["id"]))
                saida.append(t)
                extras += 1
    return saida


# ── conferência rápida com a P43 ──
P43 = ("Qual a recomendação de N, P2O5 e K2O para laranja in natura com produtividade de 41 a 50 t/ha, "
       "N foliar menor que 25 g/kg, P maior que 40 mg/dm³ e K entre 1,6 e 3,0 mmolc/dm³?")
P43_ESPERADO = {"N": 180, "P2O5": 50, "K2O": 180}  # Boletim 100 (2022), Tabela 5, p. 195


def doses_na_resposta(resposta: str) -> dict:
    """Última dose citada para cada nutriente (a conclusão costuma vir no fim)."""
    import unicodedata
    t = unicodedata.normalize("NFKC", resposta)  # P₂O₅ -> P2O5
    padroes = {"P2O5": r"P\s*2\s*O\s*5(?!\d)[^\d\n]{0,30}?(\d{2,3})(?![\d,.]\d)",
               "K2O": r"K\s*2\s*O(?!\d)[^\d\n]{0,30}?(\d{2,3})(?![\d,.]\d)",
               "N": r"(?<![A-Za-z])N(?![A-Za-z])(?!\s*foliar)(?!\s*,)[^\d\n]{0,30}?(\d{2,3})(?![\d,.]\d)"}
    out = {}
    for nut, pad in padroes.items():
        achados = re.findall(pad, t)
        out[nut] = int(achados[-1]) if achados else None
    return out


def conferir_p43(resposta: str) -> dict:
    doses = doses_na_resposta(resposta)
    return {"doses": doses, "esperado": P43_ESPERADO, "certo": doses == P43_ESPERADO}
