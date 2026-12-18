"""Testes da camada de fontes do recadastramento de perfil (E07.026)."""

import pytest
from sqlalchemy import event

from recadastramento.fontes import (
    ConversaNaoEncontrada,
    perfil_atual_do_usuario,
    perguntas_do_usuario,
    total_perguntas_do_usuario,
)

# ── CRITÉRIO 2: fontes de dados identificadas ──


def test_le_somente_perguntas_do_proprio_usuario(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    produtor, _ = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["produtor_rural"]
    )
    semear_conversa("carlos.lima@exemplo.com", perguntas_por_perfil["tecnico"])

    perguntas = perguntas_do_usuario(sessao_recadastro, produtor.id, limite=20)

    assert perguntas == perguntas_por_perfil["produtor_rural"]
    assert not set(perguntas) & set(perguntas_por_perfil["tecnico"])


def test_janela_traz_as_ultimas_perguntas_em_ordem_cronologica(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    neutras = perguntas_por_perfil["neutras"]
    usuario, _ = semear_conversa("ana.souza@exemplo.com", neutras)

    perguntas = perguntas_do_usuario(sessao_recadastro, usuario.id, limite=2)

    assert perguntas == neutras[-2:]
    assert total_perguntas_do_usuario(sessao_recadastro, usuario.id) == len(neutras)


def test_perfil_atual_vem_de_conversas_profile(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    usuario, antiga = semear_conversa(
        "ana.souza@exemplo.com",
        perguntas_por_perfil["neutras"][:1],
        profile="visitante",
    )
    _, recente = semear_conversa(
        "ana.souza@exemplo.com",
        perguntas_por_perfil["neutras"][1:2],
        profile="produtor_rural",
        usuario=usuario,
    )
    recente.atualizada_em = antiga.atualizada_em.replace(
        year=antiga.atualizada_em.year + 1
    )
    sessao_recadastro.commit()

    mais_recente = perfil_atual_do_usuario(sessao_recadastro, usuario.id)
    da_conversa = perfil_atual_do_usuario(sessao_recadastro, usuario.id, antiga.id)

    assert (mais_recente.conversa_id, mais_recente.perfil) == (
        recente.id,
        "produtor_rural",
    )
    assert (da_conversa.conversa_id, da_conversa.perfil) == (antiga.id, "visitante")


def test_conversa_de_outro_usuario_nao_e_fonte(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    ana, _ = semear_conversa("ana.souza@exemplo.com", perguntas_por_perfil["neutras"])
    _, conversa_do_carlos = semear_conversa(
        "carlos.lima@exemplo.com", perguntas_por_perfil["tecnico"], profile="tecnico"
    )

    with pytest.raises(ConversaNaoEncontrada):
        perfil_atual_do_usuario(sessao_recadastro, ana.id, conversa_do_carlos.id)


def test_usuario_sem_conversas_nao_tem_perfil_atual(
    sessao_recadastro, semear_conversa
) -> None:
    usuario, conversa = semear_conversa("ana.souza@exemplo.com", [])
    sessao_recadastro.delete(conversa)
    sessao_recadastro.commit()

    assert perfil_atual_do_usuario(sessao_recadastro, usuario.id) is None
    assert perguntas_do_usuario(sessao_recadastro, usuario.id, limite=20) == []


# ── CRITÉRIO 9: dados de consultas só para a finalidade aprovada ──


def test_nao_le_respostas_referencias_nem_titulos(
    engine_recadastro, sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["produtor_rural"]
    )
    # Ids lidos antes da captura: acessar atributos expirados recarregaria as
    # entidades do próprio teste e poluiria o SQL observado.
    usuario_id, conversa_id = usuario.id, conversa.id
    sql_emitido: list[str] = []

    def _capturar(_conn, _cursor, statement, *_args) -> None:
        sql_emitido.append(statement.lower())

    event.listen(engine_recadastro, "before_cursor_execute", _capturar)
    try:
        perguntas = perguntas_do_usuario(sessao_recadastro, usuario_id, limite=20)
        perfil_atual_do_usuario(sessao_recadastro, usuario_id, conversa_id)
        total_perguntas_do_usuario(sessao_recadastro, usuario_id)
    finally:
        event.remove(engine_recadastro, "before_cursor_execute", _capturar)

    sql = "\n".join(sql_emitido)
    assert sql, "nenhuma consulta capturada"
    for coluna_proibida in (
        "titulo",
        "referencias_json",
        "latencias_json",
        "confidence_score",
        "hallucination_flag",
        "senha_hash",
        "email",
    ):
        assert coluna_proibida not in sql, (
            f"coluna fora da finalidade lida: {coluna_proibida}"
        )
    assert all("mensagens.role" in s for s in sql_emitido if "from mensagens" in s)
    assert not any("visita técnica" in p for p in perguntas)  # respostas do assistente
