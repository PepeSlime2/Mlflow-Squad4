"""Testes do serviço de recadastramento de perfil (E07.026)."""

import pytest
from sqlalchemy import select

from database import Conversa, Mensagem, Usuario
from recadastramento.modelos import RecadastroPerfil, RegistroImutavelError
from recadastramento.palavras_chave import VERSAO_REGRAS
from recadastramento.regras import REGRA_ATIVA, ConfiguracaoRecadastro
from recadastramento.servico import (
    EstadoInvalido,
    SugestaoNaoEncontrada,
    avaliar_anonimo,
    avaliar_logado,
    decidir,
    revisar,
)

COM_REVISAO = ConfiguracaoRecadastro(revisao_gestor=True)


def _perfil_da_conversa(db, conversa_id: str) -> str:
    return db.execute(
        select(Conversa.profile).where(Conversa.id == conversa_id)
    ).scalar_one()


def _gestor(db) -> Usuario:
    gestor = Usuario(
        nome="Beatriz Gestora", email="beatriz.gestora@exemplo.com", senha_hash="x"
    )
    db.add(gestor)
    db.commit()
    return gestor


# ── CRITÉRIO 3: só o campo perfil é atualizado ──


def test_aceite_altera_somente_profile_da_conversa(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    db = sessao_recadastro
    usuario, antiga = semear_conversa(
        "ana.souza@exemplo.com",
        perguntas_por_perfil["neutras"][:1],
        profile="visitante",
    )
    _, ativa = semear_conversa(
        "ana.souza@exemplo.com",
        perguntas_por_perfil["produtor_rural"],
        profile="visitante",
        usuario=usuario,
    )
    antes = {
        "nome": usuario.nome,
        "email": usuario.email,
        "titulo": ativa.titulo,
        "atualizada_em": ativa.atualizada_em,
        "mensagens": db.execute(select(Mensagem.id, Mensagem.content)).all(),
    }

    avaliacao = avaliar_logado(db, usuario.id, ativa.id)
    decidir(db, avaliacao.sugestao.id, usuario.id, "ACEITAR")

    db.expire_all()
    assert _perfil_da_conversa(db, ativa.id) == "produtor_rural"
    assert _perfil_da_conversa(db, antiga.id) == "visitante"
    assert (usuario.nome, usuario.email) == (antes["nome"], antes["email"])
    assert ativa.titulo == antes["titulo"]
    assert ativa.atualizada_em == antes["atualizada_em"]
    assert db.execute(select(Mensagem.id, Mensagem.content)).all() == antes["mensagens"]


# ── CRITÉRIO 5: insuficientes não geram registro nem alteração ──


def test_usuario_com_poucas_perguntas_nao_gera_registro(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["produtor_rural"][:2]
    )

    avaliacao = avaliar_logado(sessao_recadastro, usuario.id, conversa.id)

    assert (avaliacao.status, avaliacao.sugestao) == ("DADOS_INSUFICIENTES", None)
    assert sessao_recadastro.query(RecadastroPerfil).count() == 0
    assert _perfil_da_conversa(sessao_recadastro, conversa.id) == "visitante"


def test_usuario_sem_conversas_e_dados_insuficientes(sessao_recadastro) -> None:
    usuario = Usuario(nome="Novo Usuario", email="novo@exemplo.com", senha_hash="x")
    sessao_recadastro.add(usuario)
    sessao_recadastro.commit()

    avaliacao = avaliar_logado(sessao_recadastro, usuario.id)

    assert (avaliacao.status, avaliacao.sugestao) == ("DADOS_INSUFICIENTES", None)


# ── CRITÉRIO 6: conflitos ──


def test_aceite_apos_mudanca_de_perfil_e_recusado_como_conflito(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    db = sessao_recadastro
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["produtor_rural"]
    )
    sugestao = avaliar_logado(db, usuario.id, conversa.id).sugestao
    conversa.profile = "tecnico"  # o usuário trocou de perfil por outro caminho
    db.commit()

    with pytest.raises(EstadoInvalido):
        decidir(db, sugestao.id, usuario.id, "ACEITAR")

    db.expire_all()
    assert _perfil_da_conversa(db, conversa.id) == "tecnico"
    assert db.get(RecadastroPerfil, sugestao.id).status == "PENDENTE"


def test_sugestao_pendente_igual_e_reaproveitada(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["produtor_rural"]
    )

    primeira = avaliar_logado(sessao_recadastro, usuario.id, conversa.id).sugestao
    segunda = avaliar_logado(sessao_recadastro, usuario.id, conversa.id).sugestao

    assert primeira.id == segunda.id
    assert sessao_recadastro.query(RecadastroPerfil).count() == 1


def test_recusa_entra_em_carencia_ate_novas_perguntas(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    db = sessao_recadastro
    produtor = perguntas_por_perfil["produtor_rural"]
    usuario, conversa = semear_conversa("ana.souza@exemplo.com", produtor)
    sugestao = avaliar_logado(db, usuario.id, conversa.id).sugestao
    decidir(db, sugestao.id, usuario.id, "RECUSAR")

    em_carencia = avaliar_logado(db, usuario.id, conversa.id)
    semear_conversa(
        "ana.souza@exemplo.com",
        (produtor * 3)[:10],
        profile="visitante",
        usuario=usuario,
    )
    apos_carencia = avaliar_logado(db, usuario.id, conversa.id)

    assert (em_carencia.status, em_carencia.sugestao) == ("EM_CARENCIA", None)
    assert apos_carencia.status == "SUGERIDO"
    assert apos_carencia.sugestao.id != sugestao.id


def test_anonimo_respeita_carencia_das_recusas_da_sessao(
    perguntas_por_perfil, sessao_recadastro
) -> None:
    produtor = perguntas_por_perfil["produtor_rural"]
    sugestao = avaliar_anonimo(sessao_recadastro, "visitante", produtor).sugestao
    decidir(sessao_recadastro, sugestao.id, None, "RECUSAR")

    avaliacao = avaliar_anonimo(
        sessao_recadastro,
        "visitante",
        produtor,
        total_perguntas=6,
        recusas=[sugestao.id],
    )

    assert (avaliacao.status, avaliacao.sugestao) == ("EM_CARENCIA", None)


# ── CRITÉRIO 7: rastreabilidade ──


def test_registra_regra_versao_pontuacao_e_decisao(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["produtor_rural"]
    )

    sugestao = avaliar_logado(sessao_recadastro, usuario.id, conversa.id).sugestao
    decidir(sessao_recadastro, sugestao.id, usuario.id, "ACEITAR")

    registro = sessao_recadastro.get(RecadastroPerfil, sugestao.id)
    assert registro.usuario_id == usuario.id
    assert registro.origem == "AUTENTICADO"
    assert registro.conversa_id == conversa.id
    assert (
        registro.perfil_atual,
        registro.perfil_sugerido,
        registro.perfil_aplicado,
    ) == (
        "visitante",
        "produtor_rural",
        "produtor_rural",
    )
    assert (registro.regra, registro.versao_regras) == (REGRA_ATIVA, VERSAO_REGRAS)
    assert registro.pontuacao == {"produtor_rural": 4}
    assert set(registro.termos["produtor_rural"]) == {
        "meu pomar",
        "minha propriedade",
        "minha lavoura",
        "meu talhão",
    }
    assert (registro.perguntas_analisadas, registro.total_perguntas) == (4, 4)
    assert registro.status == "ACEITA"
    assert registro.revisao_exigida is False
    assert registro.decidida_em >= registro.criada_em


def test_registra_sugestao_anonima_sem_identidade(
    sessao_recadastro, perguntas_por_perfil
) -> None:
    sugestao = avaliar_anonimo(
        sessao_recadastro,
        "visitante",
        perguntas_por_perfil["tecnico"],
        total_perguntas=7,
    ).sugestao
    decidir(sessao_recadastro, sugestao.id, None, "ACEITAR")

    registro = sessao_recadastro.get(RecadastroPerfil, sugestao.id)
    assert (registro.usuario_id, registro.conversa_id, registro.origem) == (
        None,
        None,
        "ANONIMO",
    )
    assert (registro.status, registro.perfil_aplicado, registro.total_perguntas) == (
        "ACEITA",
        "tecnico",
        7,
    )


def test_registro_decidido_nao_pode_ser_editado_nem_apagado(
    sessao_recadastro, perguntas_por_perfil
) -> None:
    db = sessao_recadastro
    sugestao = avaliar_anonimo(
        db, "visitante", perguntas_por_perfil["tecnico"]
    ).sugestao
    decidir(db, sugestao.id, None, "RECUSAR")

    registro = db.get(RecadastroPerfil, sugestao.id)
    registro.perfil_sugerido = "empresa"
    with pytest.raises(RegistroImutavelError):
        db.commit()
    db.rollback()

    registro = db.get(RecadastroPerfil, sugestao.id)
    registro.status = "ACEITA"
    with pytest.raises(RegistroImutavelError):
        db.commit()
    db.rollback()

    db.delete(db.get(RecadastroPerfil, sugestao.id))
    with pytest.raises(RegistroImutavelError):
        db.commit()
    db.rollback()

    assert db.get(RecadastroPerfil, sugestao.id).status == "RECUSADA"


def test_decisao_repetida_e_estado_invalido(
    sessao_recadastro, perguntas_por_perfil
) -> None:
    sugestao = avaliar_anonimo(
        sessao_recadastro, "visitante", perguntas_por_perfil["tecnico"]
    ).sugestao
    decidir(sessao_recadastro, sugestao.id, None, "RECUSAR")

    with pytest.raises(EstadoInvalido):
        decidir(sessao_recadastro, sugestao.id, None, "ACEITAR")


# ── CRITÉRIO 9: texto das perguntas nunca é gravado ──


def test_texto_das_perguntas_nao_e_gravado(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["produtor_rural"]
    )
    avaliar_logado(sessao_recadastro, usuario.id, conversa.id)
    avaliar_anonimo(sessao_recadastro, "visitante", perguntas_por_perfil["tecnico"])

    linhas = sessao_recadastro.execute(select(RecadastroPerfil.__table__)).all()
    gravado = " ".join(str(valor) for linha in linhas for valor in linha)

    assert len(linhas) == 2
    for pergunta in (
        perguntas_por_perfil["produtor_rural"] + perguntas_por_perfil["tecnico"]
    ):
        assert pergunta not in gravado
        assert pergunta[:40] not in gravado


# ── CRITÉRIO 10: revisão antes de concluir ──


def test_perfil_so_muda_depois_da_decisao_do_usuario(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    db = sessao_recadastro
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["pesquisador_universitario"]
    )

    sugestao = avaliar_logado(db, usuario.id, conversa.id).sugestao
    pendente = _perfil_da_conversa(db, conversa.id)
    decidir(db, sugestao.id, usuario.id, "RECUSAR")
    db.expire_all()

    assert sugestao.status == "RECUSADA"
    assert pendente == "visitante"
    assert _perfil_da_conversa(db, conversa.id) == "visitante"


def test_com_revisao_gestor_perfil_so_muda_apos_aprovacao(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    db = sessao_recadastro
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["tecnico"]
    )
    gestor = _gestor(db)

    sugestao = avaliar_logado(db, usuario.id, conversa.id, config=COM_REVISAO).sugestao
    aceita = decidir(db, sugestao.id, usuario.id, "ACEITAR")
    perfil_aguardando = _perfil_da_conversa(db, conversa.id)
    aprovada = revisar(
        db, sugestao.id, gestor.id, "APROVAR", "Perguntas de assistência técnica."
    )

    assert aceita.status == "APROVADA"  # mesmo objeto, já revisado
    assert perfil_aguardando == "visitante"
    assert _perfil_da_conversa(db, conversa.id) == "tecnico"
    assert (aprovada.revisada_por, aprovada.perfil_aplicado) == (gestor.id, "tecnico")
    assert aprovada.justificativa == "Perguntas de assistência técnica."
    assert aprovada.revisada_em is not None


def test_com_revisao_gestor_aceite_fica_aguardando(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["tecnico"]
    )

    sugestao = avaliar_logado(
        sessao_recadastro, usuario.id, conversa.id, config=COM_REVISAO
    ).sugestao
    decidir(sessao_recadastro, sugestao.id, usuario.id, "ACEITAR")

    assert sugestao.status == "AGUARDANDO_REVISAO"
    assert sugestao.perfil_aplicado is None
    assert _perfil_da_conversa(sessao_recadastro, conversa.id) == "visitante"


def test_revisao_rejeitada_mantem_perfil(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    db = sessao_recadastro
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["tecnico"]
    )
    gestor = _gestor(db)
    sugestao = avaliar_logado(db, usuario.id, conversa.id, config=COM_REVISAO).sugestao
    decidir(db, sugestao.id, usuario.id, "ACEITAR")

    rejeitada = revisar(db, sugestao.id, gestor.id, "REJEITAR")

    assert (rejeitada.status, rejeitada.perfil_aplicado) == ("REJEITADA", None)
    assert _perfil_da_conversa(db, conversa.id) == "visitante"


def test_revisar_sem_aceite_pendente_e_estado_invalido(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    db = sessao_recadastro
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["tecnico"]
    )
    gestor = _gestor(db)
    sugestao = avaliar_logado(db, usuario.id, conversa.id).sugestao

    with pytest.raises(EstadoInvalido):
        revisar(db, sugestao.id, gestor.id, "APROVAR")
    with pytest.raises(SugestaoNaoEncontrada):
        revisar(db, "00000000-0000-0000-0000-000000000000", gestor.id, "APROVAR")


def test_revisao_ligada_depois_da_sugestao_ainda_exige_revisao(
    sessao_recadastro, semear_conversa, perguntas_por_perfil
) -> None:
    db = sessao_recadastro
    usuario, conversa = semear_conversa(
        "ana.souza@exemplo.com", perguntas_por_perfil["tecnico"]
    )
    antiga = avaliar_logado(db, usuario.id, conversa.id).sugestao  # revisão desligada

    reavaliada = avaliar_logado(
        db, usuario.id, conversa.id, config=COM_REVISAO
    ).sugestao
    decidida = decidir(db, antiga.id, usuario.id, "ACEITAR", config=COM_REVISAO)

    assert decidida.status == "AGUARDANDO_REVISAO"
    assert _perfil_da_conversa(db, conversa.id) == "visitante"
    assert reavaliada.id != antiga.id
    assert reavaliada.revisao_exigida is True
