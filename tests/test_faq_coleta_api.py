"""FAQ por usuário e coleta de eventos (E07.027, critérios 2, 3, 8 e 9).

Usa o router real `faq.api` sobre SQLite em memória com o schema de produção.
"""

import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from auth import create_access_token
from faq.catalogo import VERSAO_SCHEMA_ATUAL
from faq.configuracao import MODO_ANONIMO, MODO_ID_INTERNO, MODO_PSEUDONIMIZADO
from faq.identidade import id_pergunta, referencia_usuario
from faq.modelos import FaqEvento, FaqSaudeColeta


def _bearer(usuario) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(usuario)}"}


def _agora_iso() -> str:
    return datetime.now(UTC).isoformat()


def _evento(nome: str, sessao: str, **campos) -> dict:
    return {
        "evento_id": str(uuid.uuid4()),
        "evento": nome,
        "versao_schema": VERSAO_SCHEMA_ATUAL,
        "escopo": "usuario",
        "sessao_faq_id": sessao,
        "ocorrido_em": _agora_iso(),
        **campos,
    }


def _eventos(db) -> list[FaqEvento]:
    db.expire_all()
    return list(db.execute(select(FaqEvento).order_by(FaqEvento.id)).scalars())


def _produtor(semear_conversa, historico_citros):
    usuario, _ = semear_conversa(
        "joao.produtor@exemplo.com", historico_citros["perguntas"]
    )
    return usuario


# ── FAQ POR USUÁRIO (base do que é monitorado) ──


def test_faq_lista_as_perguntas_mais_frequentes_do_proprio_historico(
    cliente_faq, semear_conversa, historico_citros, config_faq
) -> None:
    usuario = _produtor(semear_conversa, historico_citros)
    semear_conversa(
        "maria.outra@exemplo.com", ["Qual a dose anual de boro para laranjeira?"] * 5
    )

    resposta = cliente_faq.get("/faq/perguntas", headers=_bearer(usuario))

    assert resposta.status_code == 200
    corpo = resposta.json()
    assert corpo["escopo"] == "usuario"
    assert [{"texto": p["texto"], "total": p["total"]} for p in corpo["perguntas"]] == (
        historico_citros["esperado"]
    )
    primeira = corpo["perguntas"][0]
    assert primeira["id"] == id_pergunta(primeira["texto"], config_faq["atual"])
    assert corpo["monitoramento"] == {
        "habilitado": True,
        "versao_schema": 1,
        "guardar_texto": False,
    }


def test_faq_exige_login(cliente_faq) -> None:
    assert cliente_faq.get("/faq/perguntas").status_code == 401
    assert cliente_faq.post("/faq/eventos", json={"eventos": []}).status_code == 401


# ── CRITÉRIO 2: dados registrados = eventos definidos ──


def test_servidor_registra_faq_lista_servida_com_quantidade_e_sessao(
    cliente_faq, semear_conversa, historico_citros, sessao_recadastro
) -> None:
    usuario = _produtor(semear_conversa, historico_citros)
    sessao = str(uuid.uuid4())

    cliente_faq.get(f"/faq/perguntas?sessao_faq_id={sessao}", headers=_bearer(usuario))

    [servida] = _eventos(sessao_recadastro)
    assert servida.evento == "faq_lista_servida"
    assert servida.origem == "back"
    assert servida.sessao_faq_id == sessao
    assert servida.quantidade_itens == 5
    assert servida.lista_vazia is False
    assert servida.escopo == "usuario"
    assert servida.versao_schema == 1


def test_lista_vazia_tambem_e_registrada(
    cliente_faq, semear_conversa, sessao_recadastro
) -> None:
    usuario, _ = semear_conversa("ana.nova@exemplo.com", [])

    corpo = cliente_faq.get("/faq/perguntas", headers=_bearer(usuario)).json()

    assert corpo["perguntas"] == []
    [servida] = _eventos(sessao_recadastro)
    assert (servida.quantidade_itens, servida.lista_vazia) == (0, True)


def test_eventos_do_front_sao_gravados_com_os_campos_do_catalogo(
    cliente_faq, semear_conversa, historico_citros, sessao_recadastro, config_faq
) -> None:
    usuario = _produtor(semear_conversa, historico_citros)
    sessao = str(uuid.uuid4())
    pid = id_pergunta(historico_citros["esperado"][0]["texto"], config_faq["atual"])
    lote = [
        _evento("faq_aberto", sessao),
        _evento("faq_lista_carregada", sessao, quantidade_itens=5, lista_vazia=False),
        _evento("faq_pergunta_selecionada", sessao, pergunta_id=pid, posicao=1),
        _evento("faq_fechado", sessao, duracao_ms=8250, motivo="selecao"),
    ]

    resposta = cliente_faq.post(
        "/faq/eventos", json={"eventos": lote}, headers=_bearer(usuario)
    )

    assert resposta.status_code == 202
    assert resposta.json() == {
        "aceitos": 4,
        "rejeitados": 0,
        "duplicados": 0,
        "habilitado": True,
    }
    gravados = _eventos(sessao_recadastro)
    assert [e.evento for e in gravados] == [
        "faq_aberto",
        "faq_lista_carregada",
        "faq_pergunta_selecionada",
        "faq_fechado",
    ]
    assert {e.origem for e in gravados} == {"front"}
    assert {e.sessao_faq_id for e in gravados} == {sessao}
    assert [e.evento_id for e in gravados] == [e["evento_id"] for e in lote]
    selecionada, fechado = gravados[2], gravados[3]
    assert (selecionada.pergunta_id, selecionada.posicao) == (pid, 1)
    assert (fechado.duracao_ms, fechado.motivo) == (8250, "selecao")
    assert selecionada.duracao_ms is None and fechado.pergunta_id is None


def test_eventos_fora_do_catalogo_ou_invalidos_sao_rejeitados_por_motivo(
    cliente_faq, semear_conversa, historico_citros, sessao_recadastro
) -> None:
    usuario = _produtor(semear_conversa, historico_citros)
    sessao = str(uuid.uuid4())
    futuro = (datetime.now(UTC) + timedelta(hours=2)).isoformat()
    lote = [
        _evento("faq_curtido", sessao),
        _evento("faq_lista_servida", sessao, quantidade_itens=3, lista_vazia=False),
        {**_evento("faq_aberto", sessao), "versao_schema": 2},
        _evento("faq_pergunta_selecionada", sessao, posicao=1),
        _evento("faq_fechado", sessao, duracao_ms="muito"),
        {**_evento("faq_aberto", sessao), "ocorrido_em": futuro},
        "nao-e-um-evento",
        _evento("faq_aberto", sessao),
    ]

    corpo = cliente_faq.post(
        "/faq/eventos", json={"eventos": lote}, headers=_bearer(usuario)
    ).json()

    assert (corpo["aceitos"], corpo["rejeitados"]) == (1, 7)
    assert [e.evento for e in _eventos(sessao_recadastro)] == ["faq_aberto"]
    sessao_recadastro.expire_all()
    [janela] = sessao_recadastro.execute(select(FaqSaudeColeta)).scalars()
    assert janela.rejeitados == {
        "evento_desconhecido": 1,
        "origem": 1,
        "versao": 1,
        "campo_obrigatorio": 1,
        "tipo": 1,
        "data": 1,
        "formato": 1,
    }


def test_reenvio_do_mesmo_evento_nao_duplica_o_registro(
    cliente_faq, semear_conversa, historico_citros, sessao_recadastro
) -> None:
    usuario = _produtor(semear_conversa, historico_citros)
    lote = [_evento("faq_aberto", str(uuid.uuid4()))]

    cliente_faq.post("/faq/eventos", json={"eventos": lote}, headers=_bearer(usuario))
    segundo = cliente_faq.post(
        "/faq/eventos", json={"eventos": lote + lote}, headers=_bearer(usuario)
    ).json()

    assert (segundo["aceitos"], segundo["duplicados"]) == (0, 2)
    assert len(_eventos(sessao_recadastro)) == 1


def test_corpo_invalido_responde_422_sem_ecoar_a_entrada(
    cliente_faq, semear_conversa, historico_citros
) -> None:
    usuario = _produtor(semear_conversa, historico_citros)
    segredo = "Qual a meta de saturação por bases"

    vazio = cliente_faq.post(
        "/faq/eventos", json={"eventos": []}, headers=_bearer(usuario)
    )
    grande = cliente_faq.post(
        "/faq/eventos",
        json={"eventos": [_evento("faq_aberto", str(uuid.uuid4()))] * 51},
        headers=_bearer(usuario),
    )
    lixo = cliente_faq.post(
        "/faq/eventos", json={"texto": segredo}, headers=_bearer(usuario)
    )

    assert {vazio.status_code, grande.status_code, lixo.status_code} == {422}
    assert segredo not in lixo.text
    assert lixo.json() == {"detail": "Dados inválidos para o monitoramento do FAQ."}


def test_monitoramento_desligado_nao_grava_nada(
    cliente_faq, semear_conversa, historico_citros, sessao_recadastro, config_faq
) -> None:
    config_faq["atual"] = replace(config_faq["atual"], habilitado=False)
    usuario = _produtor(semear_conversa, historico_citros)

    faq = cliente_faq.get("/faq/perguntas", headers=_bearer(usuario)).json()
    ingestao = cliente_faq.post(
        "/faq/eventos",
        json={"eventos": [_evento("faq_aberto", str(uuid.uuid4()))]},
        headers=_bearer(usuario),
    )

    assert faq["monitoramento"]["habilitado"] is False
    assert len(faq["perguntas"]) == 5
    assert ingestao.status_code == 202
    assert ingestao.json()["habilitado"] is False
    assert _eventos(sessao_recadastro) == []


# ── CRITÉRIO 3: associação ao usuário conforme a política ──


def test_cada_modo_grava_a_referencia_do_usuario_definida_pela_politica(
    cliente_faq, semear_conversa, historico_citros, sessao_recadastro, config_faq
) -> None:
    usuario = _produtor(semear_conversa, historico_citros)
    base = config_faq["atual"]
    for modo in (MODO_PSEUDONIMIZADO, MODO_ID_INTERNO, MODO_ANONIMO):
        config_faq["atual"] = replace(base, modo_id_usuario=modo)
        cliente_faq.post(
            "/faq/eventos",
            json={"eventos": [_evento("faq_aberto", str(uuid.uuid4()))]},
            headers=_bearer(usuario),
        )

    pseudo, interno, anonimo = _eventos(sessao_recadastro)
    assert (pseudo.modo_id_usuario, pseudo.usuario_ref) == (
        MODO_PSEUDONIMIZADO,
        referencia_usuario(usuario.id, base)[0],
    )
    assert usuario.id != pseudo.usuario_ref
    assert (interno.modo_id_usuario, interno.usuario_ref) == (
        MODO_ID_INTERNO,
        usuario.id,
    )
    assert (anonimo.modo_id_usuario, anonimo.usuario_ref) == (MODO_ANONIMO, None)


def test_identidade_vem_do_token_e_nunca_do_payload(
    cliente_faq, semear_conversa, historico_citros, sessao_recadastro, config_faq
) -> None:
    config_faq["atual"] = replace(config_faq["atual"], modo_id_usuario=MODO_ID_INTERNO)
    usuario = _produtor(semear_conversa, historico_citros)
    forjado = {
        **_evento("faq_aberto", str(uuid.uuid4())),
        "usuario_id": "outro-usuario",
        "usuario_ref": "outro-usuario",
    }

    cliente_faq.post(
        "/faq/eventos", json={"eventos": [forjado]}, headers=_bearer(usuario)
    )

    [gravado] = _eventos(sessao_recadastro)
    assert gravado.usuario_ref == usuario.id


# ── CRITÉRIO 9: nada além do necessário e autorizado ──


def test_campos_fora_da_allowlist_e_dados_pessoais_nunca_sao_gravados(
    cliente_faq, semear_conversa, historico_citros, sessao_recadastro, config_faq
) -> None:
    usuario = _produtor(semear_conversa, historico_citros)
    config_faq["atual"] = replace(
        config_faq["atual"],
        campos_permitidos=config_faq["atual"].campos_permitidos - {"duracao_ms"},
    )
    evento = {
        **_evento("faq_fechado", str(uuid.uuid4()), duracao_ms=4000, motivo="fechar"),
        "email": "joao.produtor@exemplo.com",
        "nome": "Joao Produtor",
        "token": "eyJhbGciOi",
        "ip": "200.144.10.20",
    }

    cliente_faq.post(
        "/faq/eventos", json={"eventos": [evento]}, headers=_bearer(usuario)
    )

    [gravado] = _eventos(sessao_recadastro)
    assert gravado.duracao_ms is None
    assert gravado.motivo == "fechar"
    colunas = {c.name for c in FaqEvento.__table__.columns}
    assert not colunas & {"email", "nome", "token", "ip", "usuario_id", "user_agent"}


def test_texto_da_pergunta_so_e_gravado_quando_a_configuracao_permite(
    cliente_faq, semear_conversa, historico_citros, sessao_recadastro, config_faq
) -> None:
    usuario = _produtor(semear_conversa, historico_citros)
    texto = historico_citros["esperado"][0]["texto"]
    pid = id_pergunta(texto, config_faq["atual"])

    def _enviar(**extra) -> None:
        cliente_faq.post(
            "/faq/eventos",
            json={
                "eventos": [
                    _evento(
                        "faq_pergunta_selecionada",
                        str(uuid.uuid4()),
                        pergunta_id=pid,
                        posicao=1,
                        **extra,
                    )
                ]
            },
            headers=_bearer(usuario),
        )

    _enviar(texto_pergunta=texto)  # desligado (padrão)
    config_faq["atual"] = replace(config_faq["atual"], guardar_texto_pergunta=True)
    _enviar(texto_pergunta=texto)  # ligado e coerente com o id
    _enviar(texto_pergunta="Meu CPF é 123.456.789-00")  # ligado, mas não é a pergunta

    desligado, ligado, divergente = _eventos(sessao_recadastro)
    assert desligado.texto_pergunta is None
    assert ligado.texto_pergunta == texto
    assert divergente.texto_pergunta is None
    assert divergente.pergunta_id == pid


# ── CONTRATO FRONT <-> BACK (versao_schema 1) ──


def test_lote_do_contrato_v1_enviado_pelo_front_e_aceito_por_inteiro(
    cliente_faq, semear_conversa, historico_citros, sessao_recadastro
) -> None:
    import json
    from pathlib import Path

    contrato = json.loads(
        (Path(__file__).parent / "fixtures" / "faq" / "contrato_eventos_v1.json")
        .read_text(encoding="utf-8")
        .replace("__AGORA__", _agora_iso())
    )
    usuario = _produtor(semear_conversa, historico_citros)

    resposta = cliente_faq.post(
        "/faq/eventos", json=contrato["lote"], headers=_bearer(usuario)
    )

    assert resposta.status_code == 202
    assert resposta.json() == contrato["resposta_ingestao"]
    assert [e.evento_id for e in _eventos(sessao_recadastro)] == [
        e["evento_id"] for e in contrato["lote"]["eventos"]
    ]
