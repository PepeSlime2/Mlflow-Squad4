"""Testes do documento de definições do recadastramento de perfil (E07.026)."""

import re
from pathlib import Path

from recadastramento.palavras_chave import PALAVRAS_CHAVE, VERSAO_REGRAS
from recadastramento.regras import (
    PERFIL_VISITANTE,
    REGRA_ATIVA,
    STATUS_AVALIACAO,
    VARIAVEIS_DE_AMBIENTE,
)

DOCUMENTO = Path(__file__).parent.parent / "RECADASTRAMENTO.md"


# ── CRITÉRIO 1: significado e escopo documentados ──


def test_documento_descreve_escopo_perfis_e_regras_do_codigo() -> None:
    texto = DOCUMENTO.read_text(encoding="utf-8")

    for secao in (
        "## C1. Significado e escopo",
        "### Fora do escopo",
        "## C2. Fontes de dados",
        "## C3. Campos",
        "## C4. Regras",
        "## C5. Dados insuficientes",
        "## C6. Conflitos",
        "## C7. Rastreabilidade",
        "## C8. Permissões",
        "## C9. Finalidade",
        "## C10. Revisão",
    ):
        assert secao in texto, f"seção ausente: {secao}"

    # O documento acompanha o registro de regras do código: todo perfil,
    # termo, status e variável de configuração precisa estar descrito.
    for perfil, termos in PALAVRAS_CHAVE.items():
        assert f"`{perfil}`" in texto
        for termo in termos:
            assert f"`{termo}`" in texto, f"termo não documentado: {termo}"
    for status in STATUS_AVALIACAO:
        assert f"`{status}`" in texto
    for variavel in VARIAVEIS_DE_AMBIENTE:
        assert f"`{variavel}`" in texto
    assert f"`{PERFIL_VISITANTE}`" in texto
    assert f"`{REGRA_ATIVA}`" in texto
    assert f"`{VERSAO_REGRAS}`" in texto
    assert "## Decisões técnicas" in texto
    assert re.search(r"\bPO\b", texto) is None, "o documento não deve citar o PO"
