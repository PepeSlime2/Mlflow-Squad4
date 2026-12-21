"""Consulta do monitoramento do FAQ (E07.027, critérios 4, 5, 6, 7 e 8)."""

import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text

from auth import create_access_token
from faq.catalogo import VERSAO_SCHEMA_ATUAL
from faq.coleta import registrar_eventos
from faq.configuracao import MODO_ID_INTERNO, MODO_PSEUDONIMIZADO
from faq.identidade import id_pergunta, referencia_usuario
from faq.permissoes import conceder_permissao_faq
from faq.saude import registrar_heartbeat

PERGUNTA_CALAGEM = (
    "Qual a meta de saturação por bases recomendada na calagem para citros?"
)
PERGUNTA_FOSFORO = "Qual é a faixa adequada de fósforo foliar em citros?"


def _bearer(usuario) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(usuario)}"}


def _evento(nome: str, sessao: str, quando: datetime, **campos) -> dict:
    return {
        "evento_id": str(uuid.uuid4()),
        "evento": nome,
        "versao_schema": VERSAO_SCHEMA_ATUAL,
        "escopo": "usuario",
        "sessao_faq_id": sessao,
        "ocorrido_em": quando.isoformat(),
        **campos,
    }


def _sessao_de_uso(config, quando: datetime, pergunta: str | None) -> list[dict]:
    """Uma abertura do modal, como o front envia."""
    sessao = str(uuid.uuid4())
    eventos = [
        _evento("faq_aberto", sessao, quando),
        _evento(
            "faq_lista_carregada", sessao, quando, quantidade_itens=3, lista_vazia=False
        ),
    ]
    if pergunta:
        eventos.append(
            _evento(
                "faq_pergunta_selecionada",
                sessao,
                quando,
                pergunta_id=id_pergunta(pergunta, config),
                posicao=1,
            )
        )
    eventos.append(
        _evento("faq_fechado", sessao, quando, duracao_ms=6000, motivo="fechar")
    )
    return eventos


@pytest.fixture
def cenario(sessao_recadastro, semear_conversa, config_faq):
    """Dois produtores usando o FAQ e uma gestora com a permissão."""
    config = config_faq["atual"]
    joao, _ = semear_conversa("joao.produtor@exemplo.com", [PERGUNTA_CALAGEM])
    maria, _ = semear_conversa("maria.tecnica@exemplo.com", [PERGUNTA_FOSFORO])
    gestora, _ = semear_conversa("beatriz.gestora@exemplo.com", [])
    conceder_permissao_faq(sessao_recadastro, gestora.email, "faq:monitorar")
    agora = datetime.now(UTC)
    for usuario, pergunta in (
        (joao, PERGUNTA_CALAGEM),
        (joao, PERGUNTA_CALAGEM),
        (maria, PERGUNTA_FOSFORO),
    ):
        registrar_eventos(
            sessao_recadastro,
            usuario.id,
            _sessao_de_uso(config, agora, pergunta),
            config,
            agora,
        )
    registrar_eventos(
        sessao_recadastro, maria.id, _sessao_de_uso(config, agora, None), config, agora
    )
    return {"joao": joao, "maria": maria, "gestora": gestora, "agora": agora}


# ── CRITÉRIO 4: consulta por filtros e dimensões ──


def test_indicadores_resumem_aberturas_usuarios_e_perguntas_mais_consultadas(
    cliente_faq, cenario, config_faq
) -> None:
    resposta = cliente_faq.get(
        "/faq/monitoramento/indicadores", headers=_bearer(cenario["gestora"])
    )

    assert resposta.status_code == 200
    corpo = resposta.json()
    assert corpo["total_aberturas"] == 4
    assert corpo["sessoes"] == 4
    assert corpo["usuarios_ativos"] == 2
    assert corpo["perguntas_mais_consultadas"] == [
        {"pergunta_id": id_pergunta(PERGUNTA_CALAGEM, config_faq["atual"]), "total": 2},
        {"pergunta_id": id_pergunta(PERGUNTA_FOSFORO, config_faq["atual"]), "total": 1},
    ]
    assert corpo["duracao_media_ms"] == 6000
    assert corpo["listas_vazias"] == 0
    assert corpo["falhas_carregamento"] == 0


def test_eventos_filtrados_por_usuario_tipo_e_pergunta_com_paginacao(
    cliente_faq, cenario, config_faq
) -> None:
    config = config_faq["atual"]
    ref_joao = referencia_usuario(cenario["joao"].id, config)[0]
    gestora = _bearer(cenario["gestora"])

    do_joao = cliente_faq.get(
        f"/faq/monitoramento/eventos?usuario_ref={ref_joao}&evento=faq_aberto",
        headers=gestora,
    ).json()
    da_pergunta = cliente_faq.get(
        "/faq/monitoramento/eventos?pergunta_id="
        + id_pergunta(PERGUNTA_FOSFORO, config),
        headers=gestora,
    ).json()
    pagina = cliente_faq.get(
        "/faq/monitoramento/eventos?limite=5&deslocamento=10", headers=gestora
    ).json()

    assert do_joao["total"] == 2
    assert {e["evento"] for e in do_joao["eventos"]} == {"faq_aberto"}
    assert {e["usuario_ref"] for e in do_joao["eventos"]} == {ref_joao}
    assert da_pergunta["total"] == 1
    assert da_pergunta["eventos"][0]["posicao"] == 1
    assert pagina["total"] == 15
    assert len(pagina["eventos"]) == 5
    evento = pagina["eventos"][0]
    assert "id" not in evento and "texto_pergunta" not in evento
    assert {
        "evento_id",
        "evento",
        "escopo",
        "origem",
        "ocorrido_em",
        "recebido_em",
    } <= set(evento)


def test_filtro_por_periodo_e_escopo(cliente_faq, cenario) -> None:
    gestora = _bearer(cenario["gestora"])
    ontem = (cenario["agora"] - timedelta(days=1)).isoformat()
    antes_de_ontem = (cenario["agora"] - timedelta(days=2)).isoformat()

    no_periodo = cliente_faq.get(
        "/faq/monitoramento/indicadores", params={"inicio": ontem}, headers=gestora
    ).json()
    fora = cliente_faq.get(
        "/faq/monitoramento/indicadores",
        params={"inicio": antes_de_ontem, "fim": ontem},
        headers=gestora,
    ).json()
    global_ = cliente_faq.get(
        "/faq/monitoramento/indicadores", params={"escopo": "global"}, headers=gestora
    ).json()

    assert no_periodo["total_aberturas"] == 4
    assert fora["total_aberturas"] == 0
    assert global_["total_aberturas"] == 0


def test_filtros_invalidos_respondem_422(cliente_faq, cenario) -> None:
    gestora = _bearer(cenario["gestora"])

    assert (
        cliente_faq.get(
            "/faq/monitoramento/eventos?evento=faq_curtido", headers=gestora
        ).status_code
        == 422
    )
    assert (
        cliente_faq.get(
            "/faq/monitoramento/eventos?inicio=ontem", headers=gestora
        ).status_code
        == 422
    )
    assert (
        cliente_faq.get(
            "/faq/monitoramento/eventos?limite=500", headers=gestora
        ).status_code
        == 422
    )


def test_lista_servida_sem_confirmacao_do_front_aparece_nos_indicadores(
    cliente_faq, cenario
) -> None:
    # O servidor entregou a lista, mas o front não confirmou (ad blocker, aba fechada).
    cliente_faq.get("/faq/perguntas", headers=_bearer(cenario["joao"]))

    corpo = cliente_faq.get(
        "/faq/monitoramento/indicadores", headers=_bearer(cenario["gestora"])
    ).json()

    assert corpo["listas_servidas"] == 1
    assert corpo["listas_servidas_sem_confirmacao_front"] == 1


# ── CRITÉRIO 5: período sem eventos ≠ falha de coleta ──


def test_saude_distingue_sem_eventos_coletado_falha_e_sem_sinal(
    cliente_faq, sessao_recadastro, semear_conversa, config_faq
) -> None:
    config = replace(config_faq["atual"], intervalo_heartbeat_seg=300)
    config_faq["atual"] = config
    gestora, _ = semear_conversa("beatriz.gestora@exemplo.com", [])
    conceder_permissao_faq(sessao_recadastro, gestora.email, "faq:monitorar")
    joao, _ = semear_conversa("joao.produtor@exemplo.com", [PERGUNTA_CALAGEM])
    base = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
    # 12:00 coletor no ar e ninguém usou o FAQ
    registrar_heartbeat(sessao_recadastro, base, config)
    # 12:05 coletor no ar e uma abertura do modal
    janela2 = base + timedelta(minutes=5, seconds=10)
    registrar_heartbeat(sessao_recadastro, janela2, config)
    registrar_eventos(
        sessao_recadastro,
        joao.id,
        [_evento("faq_aberto", str(uuid.uuid4()), janela2)],
        config,
        janela2 + timedelta(seconds=1),
    )
    # 12:10 coletor no ar, mas o cliente perdeu eventos e um veio inválido
    janela3 = base + timedelta(minutes=10, seconds=5)
    registrar_heartbeat(sessao_recadastro, janela3, config)
    registrar_eventos(
        sessao_recadastro,
        joao.id,
        [{"evento": "faq_curtido"}],
        config,
        janela3,
        descartados_cliente=3,
    )
    # 12:15 nenhum sinal: a API estava parada

    corpo = cliente_faq.get(
        "/faq/monitoramento/saude",
        params={
            "inicio": base.isoformat(),
            "fim": (base + timedelta(minutes=20)).isoformat(),
        },
        headers=_bearer(gestora),
    ).json()

    assert [j["status"] for j in corpo["janelas"]] == [
        "sem_eventos",
        "coletado",
        "falha_coleta",
        "sem_sinal",
    ]
    assert corpo["janelas"][2]["descartes_cliente"] == 3
    assert corpo["janelas"][2]["eventos_rejeitados"] == {"evento_desconhecido": 1}
    assert corpo["intervalo_heartbeat_seg"] == 300
    assert corpo["resumo"] == {
        "sem_eventos": 1,
        "coletado": 1,
        "falha_coleta": 1,
        "sem_sinal": 1,
        "desabilitado": 0,
    }


def test_saude_com_monitoramento_desligado_informa_desabilitado(
    cliente_faq, sessao_recadastro, semear_conversa, config_faq
) -> None:
    config_faq["atual"] = replace(config_faq["atual"], habilitado=False)
    gestora, _ = semear_conversa("beatriz.gestora@exemplo.com", [])
    conceder_permissao_faq(sessao_recadastro, gestora.email, "faq:monitorar")
    agora = datetime.now(UTC)

    corpo = cliente_faq.get(
        "/faq/monitoramento/saude",
        params={
            "inicio": (agora - timedelta(minutes=10)).isoformat(),
            "fim": agora.isoformat(),
        },
        headers=_bearer(gestora),
    ).json()

    assert {j["status"] for j in corpo["janelas"]} == {"desabilitado"}


def test_saude_recusa_periodo_invertido_ou_grande_demais(
    cliente_faq, sessao_recadastro, semear_conversa
) -> None:
    gestora, _ = semear_conversa("beatriz.gestora@exemplo.com", [])
    conceder_permissao_faq(sessao_recadastro, gestora.email, "faq:monitorar")
    agora = datetime.now(UTC)

    invertido = cliente_faq.get(
        "/faq/monitoramento/saude",
        params={
            "inicio": agora.isoformat(),
            "fim": (agora - timedelta(hours=1)).isoformat(),
        },
        headers=_bearer(gestora),
    )
    um_ano = cliente_faq.get(
        "/faq/monitoramento/saude",
        params={
            "inicio": (agora - timedelta(days=365)).isoformat(),
            "fim": agora.isoformat(),
        },
        headers=_bearer(gestora),
    )

    assert invertido.status_code == 422
    assert um_ano.status_code == 422


# ── CRITÉRIO 6: falhas de registro identificáveis ──


def test_falha_de_persistencia_responde_503_e_fica_registrada_na_saude(
    cliente_faq, sessao_recadastro, semear_conversa, engine_recadastro, config_faq
) -> None:
    gestora, _ = semear_conversa("beatriz.gestora@exemplo.com", [])
    conceder_permissao_faq(sessao_recadastro, gestora.email, "faq:monitorar")
    joao, _ = semear_conversa("joao.produtor@exemplo.com", [PERGUNTA_CALAGEM])
    agora = datetime.now(UTC)
    # Falha real do banco (não é mock): a tabela de eventos deixa de existir.
    with engine_recadastro.begin() as conexao:
        conexao.execute(text("DROP TABLE faq_eventos"))

    resposta = cliente_faq.post(
        "/faq/eventos",
        json={"eventos": [_evento("faq_aberto", str(uuid.uuid4()), agora)]},
        headers=_bearer(joao),
    )
    faq = cliente_faq.get("/faq/perguntas", headers=_bearer(joao))
    saude = cliente_faq.get(
        "/faq/monitoramento/saude",
        params={
            "inicio": (agora - timedelta(minutes=5)).isoformat(),
            "fim": (agora + timedelta(minutes=5)).isoformat(),
        },
        headers=_bearer(gestora),
    ).json()

    assert resposta.status_code == 503
    assert resposta.json() == {
        "detail": "Não foi possível registrar os eventos. Tente novamente."
    }
    assert faq.status_code == 200  # a falha do monitoramento não derruba o FAQ
    falhas = sum(j["falhas_persistencia"] for j in saude["janelas"])
    assert falhas == 1 + 1  # evento do front + faq_lista_servida do servidor
    assert "falha_coleta" in {j["status"] for j in saude["janelas"]}


def test_falha_ao_montar_a_lista_e_registrada_como_evento_do_servidor(
    cliente_faq, sessao_recadastro, semear_conversa, engine_recadastro
) -> None:
    gestora, _ = semear_conversa("beatriz.gestora@exemplo.com", [])
    conceder_permissao_faq(sessao_recadastro, gestora.email, "faq:monitorar")
    joao, _ = semear_conversa("joao.produtor@exemplo.com", [PERGUNTA_CALAGEM])
    # Falha real do banco: o histórico de mensagens fica inacessível.
    with engine_recadastro.begin() as conexao:
        conexao.execute(text("ALTER TABLE mensagens RENAME TO mensagens_fora"))

    resposta = cliente_faq.get("/faq/perguntas", headers=_bearer(joao))
    eventos = cliente_faq.get(
        "/faq/monitoramento/eventos?evento=faq_lista_falhou_servidor",
        headers=_bearer(gestora),
    ).json()

    assert resposta.status_code == 500
    assert resposta.json() == {
        "detail": "Não foi possível carregar as perguntas frequentes."
    }
    assert eventos["total"] == 1
    assert eventos["eventos"][0]["codigo_erro"] == "erro_banco"


# ── CRITÉRIO 7: acesso restrito aos perfis autorizados ──


@pytest.mark.parametrize(
    "rota",
    [
        "/faq/monitoramento/eventos",
        "/faq/monitoramento/indicadores",
        "/faq/monitoramento/saude",
    ],
)
def test_consulta_exige_login_e_permissao(cliente_faq, cenario, rota) -> None:
    sem_token = cliente_faq.get(rota)
    produtor = cliente_faq.get(rota, headers=_bearer(cenario["joao"]))
    gestora = cliente_faq.get(rota, headers=_bearer(cenario["gestora"]))

    assert sem_token.status_code == 401
    assert produtor.status_code == 403
    assert produtor.json() == {"detail": "Você não tem permissão para esta ação."}
    assert gestora.status_code == 200


def test_lista_de_permissoes_autorizadas_vem_da_configuracao(
    cliente_faq, cenario, sessao_recadastro, config_faq
) -> None:
    from recadastramento.permissoes import conceder

    conceder(sessao_recadastro, cenario["maria"].email, "recadastro:consultar")
    config_faq["atual"] = replace(
        config_faq["atual"], permissoes_autorizadas=("recadastro:consultar",)
    )

    maria = cliente_faq.get(
        "/faq/monitoramento/indicadores", headers=_bearer(cenario["maria"])
    )
    gestora = cliente_faq.get(
        "/faq/monitoramento/indicadores", headers=_bearer(cenario["gestora"])
    )

    assert maria.status_code == 200
    assert gestora.status_code == 403


# ── CRITÉRIO 8: troca de modo não expõe dados já pseudonimizados ──


def test_trocar_para_id_interno_nao_revela_registros_antigos(
    cliente_faq, cenario, config_faq
) -> None:
    config_faq["atual"] = replace(config_faq["atual"], modo_id_usuario=MODO_ID_INTERNO)
    joao = cenario["joao"]
    gestora = _bearer(cenario["gestora"])

    pelo_id = cliente_faq.get(
        f"/faq/monitoramento/eventos?usuario_ref={joao.id}", headers=gestora
    ).json()
    todos = cliente_faq.get(
        "/faq/monitoramento/eventos?limite=200", headers=gestora
    ).json()

    assert pelo_id["total"] == 0
    assert {e["modo_id_usuario"] for e in todos["eventos"]} == {MODO_PSEUDONIMIZADO}
    assert joao.id not in str(todos)
    assert cenario["maria"].id not in str(todos)
