"""Testes da API de recadastramento de perfil (E07.026).

O app de teste monta o router real de `recadastramento.api` sem importar o
`api.py` principal, que carrega os modelos de embedding (`rag_core`).
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from auth import create_access_token
from database import Usuario, get_db
from recadastramento.api import obter_configuracao, router
from recadastramento.palavras_chave import PALAVRAS_CHAVE
from recadastramento.permissoes import (
    PERMISSAO_CONSULTAR,
    PERMISSAO_REVISAR,
    PermissaoInvalida,
    UsuarioInexistente,
    conceder,
    permissoes_do_usuario,
    revogar,
)
from recadastramento.regras import ConfiguracaoRecadastro


@pytest.fixture
def config_api() -> dict:
    return {"atual": ConfiguracaoRecadastro()}


@pytest.fixture
def cliente(engine_recadastro, config_api) -> TestClient:
    fabrica = sessionmaker(bind=engine_recadastro, autoflush=False, future=True)

    def _db():
        with fabrica() as db:
            yield db

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[obter_configuracao] = lambda: config_api["atual"]
    return TestClient(app)


def _bearer(usuario: Usuario) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(usuario)}"}


def _gestor(db, *permissoes: str) -> Usuario:
    gestor = Usuario(
        nome="Beatriz Gestora", email="beatriz.gestora@exemplo.com", senha_hash="x"
    )
    db.add(gestor)
    db.commit()
    for permissao in permissoes:
        conceder(db, gestor.email, permissao)
    return gestor


# ── CRITÉRIO 4: só regras aprovadas (o cliente não escolhe o perfil) ──


def test_decisao_nao_aceita_perfil_enviado_pelo_cliente(
    cliente, perguntas_por_perfil
) -> None:
    avaliacao = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={
            "perfil_atual": "visitante",
            "perguntas": perguntas_por_perfil["tecnico"],
        },
    ).json()
    sugestao_id = avaliacao["sugestao"]["id"]

    forjada = cliente.post(
        f"/recadastramento/perfil/sugestoes/{sugestao_id}/decisao",
        json={"decisao": "ACEITAR", "perfil_sugerido": "empresa"},
    )
    valida = cliente.post(
        f"/recadastramento/perfil/sugestoes/{sugestao_id}/decisao",
        json={"decisao": "ACEITAR"},
    )

    assert forjada.status_code == 422
    assert valida.status_code == 200
    assert valida.json()["perfil_vigente"] == "tecnico"


def test_cliente_nao_pode_injetar_resultado_na_avaliacao(
    cliente, perguntas_por_perfil
) -> None:
    resposta = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={
            "perfil_atual": "visitante",
            "perguntas": perguntas_por_perfil["neutras"],
            "perfil_sugerido": "empresa",
        },
    )

    assert resposta.status_code == 422


# ── CRITÉRIO 8: permissões e dados restritos ──


def test_fluxo_logado_pela_api(cliente, semear_conversa, perguntas_por_perfil) -> None:
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["produtor_rural"]
    )

    avaliacao = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={"conversa_id": conversa.id},
        headers=_bearer(usuario),
    )
    sugestao = avaliacao.json()["sugestao"]
    decisao = cliente.post(
        f"/recadastramento/perfil/sugestoes/{sugestao['id']}/decisao",
        json={"decisao": "ACEITAR"},
        headers=_bearer(usuario),
    )

    assert avaliacao.status_code == 200
    assert avaliacao.json()["status"] == "SUGERIDO"
    assert (sugestao["perfil_atual"], sugestao["perfil_sugerido"]) == (
        "visitante",
        "produtor_rural",
    )
    assert "meu pomar" in sugestao["termos_identificados"]
    assert sugestao["perguntas_analisadas"] == 4
    assert decisao.status_code == 200
    assert decisao.json() == {
        "id": sugestao["id"],
        "status": "ACEITA",
        "perfil_vigente": "produtor_rural",
    }


def test_logado_nao_envia_perguntas_proprias(
    cliente, semear_conversa, perguntas_por_perfil
) -> None:
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["neutras"]
    )

    resposta = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={"conversa_id": conversa.id, "perguntas": perguntas_por_perfil["tecnico"]},
        headers=_bearer(usuario),
    )

    assert resposta.status_code == 422


def test_dados_insuficientes_pela_api(cliente, perguntas_por_perfil) -> None:
    resposta = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={
            "perfil_atual": "visitante",
            "perguntas": perguntas_por_perfil["tecnico"][:2],
        },
    )

    assert resposta.json() == {"status": "DADOS_INSUFICIENTES", "sugestao": None}


def test_sem_permissao_consultar_trilha_retorna_403(
    cliente, sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["produtor_rural"]
    )
    sugestao_id = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={"conversa_id": conversa.id},
        headers=_bearer(usuario),
    ).json()["sugestao"]["id"]
    gestor = _gestor(sessao_recadastro, PERMISSAO_CONSULTAR)

    sem_token = cliente.get("/recadastramento/perfil/sugestoes")
    token_invalido = cliente.get(
        "/recadastramento/perfil/sugestoes", headers={"Authorization": "Bearer abc"}
    )
    dono_sem_permissao = cliente.get(
        f"/recadastramento/perfil/sugestoes/{sugestao_id}", headers=_bearer(usuario)
    )
    lista_gestor = cliente.get(
        "/recadastramento/perfil/sugestoes", headers=_bearer(gestor)
    )
    detalhe_gestor = cliente.get(
        f"/recadastramento/perfil/sugestoes/{sugestao_id}", headers=_bearer(gestor)
    )

    assert (sem_token.status_code, token_invalido.status_code) == (401, 401)
    assert dono_sem_permissao.status_code == 403
    assert dono_sem_permissao.json() == {
        "detail": "Você não tem permissão para esta ação."
    }
    assert lista_gestor.status_code == 200
    assert lista_gestor.json()["total"] == 1
    registro = detalhe_gestor.json()
    assert (registro["usuario_id"], registro["status"], registro["pontuacao"]) == (
        usuario.id,
        "PENDENTE",
        {"produtor_rural": 4},
    )


def test_revisao_exige_permissao_revisar(
    cliente, config_api, sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    config_api["atual"] = ConfiguracaoRecadastro(revisao_gestor=True)
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["tecnico"]
    )
    sugestao_id = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={"conversa_id": conversa.id},
        headers=_bearer(usuario),
    ).json()["sugestao"]["id"]
    aceite = cliente.post(
        f"/recadastramento/perfil/sugestoes/{sugestao_id}/decisao",
        json={"decisao": "ACEITAR"},
        headers=_bearer(usuario),
    )
    so_consulta = _gestor(sessao_recadastro, PERMISSAO_CONSULTAR)
    url = f"/recadastramento/perfil/sugestoes/{sugestao_id}/revisao"

    proprio_usuario = cliente.post(
        url, json={"decisao": "APROVAR"}, headers=_bearer(usuario)
    )
    sem_revisar = cliente.post(
        url, json={"decisao": "APROVAR"}, headers=_bearer(so_consulta)
    )
    conceder(sessao_recadastro, so_consulta.email, PERMISSAO_REVISAR)
    revisor = cliente.post(
        url,
        json={"decisao": "APROVAR", "justificativa": "Perguntas de visita técnica."},
        headers=_bearer(so_consulta),
    )
    repetida = cliente.post(
        url, json={"decisao": "REJEITAR"}, headers=_bearer(so_consulta)
    )

    assert aceite.json()["status"] == "AGUARDANDO_REVISAO"
    assert aceite.json()["perfil_vigente"] == "visitante"
    assert (proprio_usuario.status_code, sem_revisar.status_code) == (403, 403)
    assert revisor.status_code == 200
    assert revisor.json() == {
        "id": sugestao_id,
        "status": "APROVADA",
        "perfil_vigente": "tecnico",
    }
    assert repetida.status_code == 409


def test_nao_decide_sugestao_de_outro_usuario_404(
    cliente, semear_conversa, perguntas_por_perfil
) -> None:
    ana, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["tecnico"]
    )
    carlos, _ = semear_conversa(
        "carlos.lima@exemplo.com", perguntas_por_perfil["neutras"]
    )
    da_ana = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={"conversa_id": conversa.id},
        headers=_bearer(ana),
    ).json()["sugestao"]["id"]
    anonima = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={
            "perfil_atual": "visitante",
            "perguntas": perguntas_por_perfil["tecnico"],
        },
    ).json()["sugestao"]["id"]
    aceitar = {"decisao": "ACEITAR"}

    por_carlos = cliente.post(
        f"/recadastramento/perfil/sugestoes/{da_ana}/decisao",
        json=aceitar,
        headers=_bearer(carlos),
    )
    por_anonimo = cliente.post(
        f"/recadastramento/perfil/sugestoes/{da_ana}/decisao", json=aceitar
    )
    anonima_por_logado = cliente.post(
        f"/recadastramento/perfil/sugestoes/{anonima}/decisao",
        json=aceitar,
        headers=_bearer(ana),
    )
    conversa_alheia = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={"conversa_id": conversa.id},
        headers=_bearer(carlos),
    )

    assert [r.status_code for r in (por_carlos, por_anonimo, anonima_por_logado)] == [
        404
    ] * 3
    assert por_carlos.json() == {"detail": "Sugestão de perfil não encontrada."}
    assert conversa_alheia.status_code == 404


def test_logs_e_erros_nao_contem_perguntas(
    cliente, capsys, perguntas_por_perfil
) -> None:
    perguntas = perguntas_por_perfil["tecnico"]

    aceita = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={"perfil_atual": "visitante", "perguntas": perguntas},
    )
    longa_demais = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={"perfil_atual": "visitante", "perguntas": [perguntas[0] * 30]},
    )
    perfil_invalido = cliente.post(
        "/recadastramento/perfil/sugestao",
        json={"perfil_atual": perguntas[1], "perguntas": perguntas},
    )
    saida = capsys.readouterr().out

    assert aceita.status_code == 200
    assert (longa_demais.status_code, perfil_invalido.status_code) == (422, 422)
    assert longa_demais.json() == {
        "detail": "Dados inválidos para o recadastramento de perfil."
    }
    for resposta in (longa_demais, perfil_invalido):
        for pergunta in perguntas:
            assert pergunta[:30] not in resposta.text
    assert "[RECADASTRO]" in saida
    for pergunta in perguntas:
        assert pergunta[:30] not in saida
    for perfil, termos in PALAVRAS_CHAVE.items():
        assert perfil not in saida
        assert not any(termo in saida for termo in termos)


def test_permissoes_sao_concedidas_e_revogadas_pelo_script(sessao_recadastro) -> None:
    gestor = _gestor(sessao_recadastro)

    conceder(sessao_recadastro, "BEATRIZ.GESTORA@exemplo.com ", PERMISSAO_CONSULTAR)
    conceder(sessao_recadastro, gestor.email, PERMISSAO_CONSULTAR)  # idempotente
    concedidas = permissoes_do_usuario(sessao_recadastro, gestor.id)
    revogar(sessao_recadastro, gestor.email, PERMISSAO_CONSULTAR)

    assert concedidas == frozenset({PERMISSAO_CONSULTAR})
    assert permissoes_do_usuario(sessao_recadastro, gestor.id) == frozenset()
    with pytest.raises(UsuarioInexistente):
        conceder(sessao_recadastro, "ninguem@exemplo.com", PERMISSAO_CONSULTAR)
    with pytest.raises(PermissaoInvalida):
        conceder(sessao_recadastro, gestor.email, "recadastro:tudo")


def test_script_de_permissao_pela_linha_de_comando(capsys) -> None:
    # Usa o banco configurado pelo `database.py` (SQLite em memória nos
    # testes, ver conftest), exatamente como o script faz em produção.
    from database import SessionLocal, init_db
    from recadastramento.conceder_permissao import main

    init_db()
    with SessionLocal() as db:
        gestor = Usuario(
            nome="Davi Gestor", email="davi.gestor@exemplo.com", senha_hash="x"
        )
        db.add(gestor)
        db.commit()
        gestor_id = gestor.id

    codigo_ok = main(["davi.gestor@exemplo.com", PERMISSAO_REVISAR])
    codigo_inexistente = main(["ninguem@exemplo.com", PERMISSAO_REVISAR])
    with SessionLocal() as db:
        concedidas = permissoes_do_usuario(db, gestor_id)
    codigo_revogar = main(["davi.gestor@exemplo.com", PERMISSAO_REVISAR, "--revogar"])
    with SessionLocal() as db:
        apos_revogar = permissoes_do_usuario(db, gestor_id)
    saida = capsys.readouterr().out

    assert (codigo_ok, codigo_inexistente, codigo_revogar) == (0, 1, 0)
    assert concedidas == frozenset({PERMISSAO_REVISAR})
    assert apos_revogar == frozenset()
    assert "Usuario nao encontrado" in saida
