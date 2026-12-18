"""Ingestão de eventos do FAQ: validação, allowlist e persistência (critérios 2, 3, 6, 9).

Cada evento passa por:
1. formato e nome no catálogo (`faq/catalogo.py`) e origem esperada;
2. allowlist: só ficam os campos do evento que a configuração permite;
   o resto (inclusive e-mail, nome, token, IP) é descartado antes de validar;
3. tipos, faixas e obrigatoriedade;
4. identidade: `usuario_ref` vem do token, conforme o modo vigente.
Rejeições e falhas são contadas por janela em `faq/saude.py`. Logs só levam
contagens e códigos.
"""

from __future__ import annotations

import re
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from faq import saude
from faq.catalogo import (
    CAMPOS_COMUNS,
    EVENTOS,
    ORIGEM_BACK,
    ORIGEM_FRONT,
    VERSAO_SCHEMA_ATUAL,
    VERSOES_SCHEMA_ACEITAS,
    CampoEvento,
)
from faq.configuracao import ConfiguracaoFaqMonitoramento
from faq.identidade import id_pergunta, referencia_usuario
from faq.modelos import FaqEvento

TOLERANCIA_RELOGIO = timedelta(minutes=5)
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")

MOTIVO_FORMATO = "formato"
MOTIVO_EVENTO_DESCONHECIDO = "evento_desconhecido"
MOTIVO_ORIGEM = "origem"
MOTIVO_VERSAO = "versao"
MOTIVO_CAMPO_OBRIGATORIO = "campo_obrigatorio"
MOTIVO_TIPO = "tipo"
MOTIVO_DATA = "data"


class FalhaPersistencia(Exception):
    """O banco recusou a gravação dos eventos (contada em `falhas_persistencia`)."""


@dataclass
class ResultadoColeta:
    aceitos: int = 0
    rejeitados: Counter = field(default_factory=Counter)
    duplicados: int = 0
    campos_descartados: int = 0

    @property
    def total_rejeitados(self) -> int:
        return sum(self.rejeitados.values())


class _Rejeitado(Exception):
    def __init__(self, motivo: str) -> None:
        super().__init__(motivo)
        self.motivo = motivo


# ── VALIDAÇÃO ──


def _valor_valido(
    campo: CampoEvento, valor: Any, agora: datetime, retencao: int
) -> Any:
    """Devolve o valor convertido ou lança `_Rejeitado`."""
    tipo = campo.tipo
    if tipo == "uuid":
        if not isinstance(valor, str) or len(valor) != 36:
            raise _Rejeitado(MOTIVO_TIPO)
        try:
            uuid.UUID(valor)
        except ValueError:
            raise _Rejeitado(MOTIVO_TIPO) from None
        return valor.lower()
    if tipo == "inteiro":
        if not isinstance(valor, int) or isinstance(valor, bool):
            raise _Rejeitado(MOTIVO_TIPO)
        if (campo.minimo is not None and valor < campo.minimo) or (
            campo.maximo is not None and valor > campo.maximo
        ):
            raise _Rejeitado(MOTIVO_TIPO)
        return valor
    if tipo == "booleano":
        if not isinstance(valor, bool):
            raise _Rejeitado(MOTIVO_TIPO)
        return valor
    if tipo == "enum":
        if valor not in campo.valores:
            raise _Rejeitado(MOTIVO_TIPO)
        return valor
    if tipo == "hash":
        if not isinstance(valor, str) or not _HASH_RE.match(valor):
            raise _Rejeitado(MOTIVO_TIPO)
        return valor
    if tipo == "texto":
        if not isinstance(valor, str) or not valor.strip():
            raise _Rejeitado(MOTIVO_TIPO)
        return valor.strip()[: campo.maximo or None]
    if tipo == "data":
        if not isinstance(valor, str):
            raise _Rejeitado(MOTIVO_DATA)
        try:
            instante = datetime.fromisoformat(valor)
        except ValueError:
            raise _Rejeitado(MOTIVO_DATA) from None
        if instante.tzinfo is None:
            raise _Rejeitado(MOTIVO_DATA)
        instante = saude.como_utc(instante)
        if instante > agora + TOLERANCIA_RELOGIO or instante < agora - timedelta(
            days=retencao
        ):
            raise _Rejeitado(MOTIVO_DATA)
        return instante
    raise _Rejeitado(MOTIVO_TIPO)


def validar_evento(
    bruto: Any,
    config: ConfiguracaoFaqMonitoramento,
    agora: datetime,
    origem: str = ORIGEM_FRONT,
) -> tuple[dict[str, Any], int]:
    """(campos validados, nº de campos descartados pela allowlist).

    Lança `_Rejeitado` com o motivo quando o evento não pode ser aceito.
    """
    if not isinstance(bruto, Mapping):
        raise _Rejeitado(MOTIVO_FORMATO)
    nome = bruto.get("evento")
    especificacao = EVENTOS.get(nome) if isinstance(nome, str) else None
    if especificacao is None:
        raise _Rejeitado(MOTIVO_EVENTO_DESCONHECIDO)
    if especificacao.origem != origem:
        raise _Rejeitado(MOTIVO_ORIGEM)
    versao = bruto.get("versao_schema")
    if isinstance(versao, bool) or versao not in VERSOES_SCHEMA_ACEITAS:
        raise _Rejeitado(MOTIVO_VERSAO)

    definidos = {**CAMPOS_COMUNS, **especificacao.campos}
    permitidos = {
        nome_campo
        for nome_campo in definidos
        if nome_campo in config.campos_permitidos
        and (nome_campo != "texto_pergunta" or config.guardar_texto_pergunta)
    }
    descartados = sum(1 for chave in bruto if chave not in permitidos)

    validados: dict[str, Any] = {}
    for nome_campo, campo in definidos.items():
        presente = nome_campo in bruto and bruto[nome_campo] is not None
        if not presente or nome_campo not in permitidos:
            if campo.obrigatorio:
                raise _Rejeitado(MOTIVO_CAMPO_OBRIGATORIO)
            continue
        if nome_campo == "evento":
            validados[nome_campo] = nome
        elif nome_campo == "versao_schema":
            validados[nome_campo] = versao
        else:
            validados[nome_campo] = _valor_valido(
                campo, bruto[nome_campo], agora, config.retencao_dias
            )

    texto = validados.get("texto_pergunta")
    if texto is not None and id_pergunta(texto, config) != validados.get("pergunta_id"):
        # Só se guarda o texto da própria pergunta exibida, nunca texto livre.
        del validados["texto_pergunta"]
        descartados += 1
    return validados, descartados


# ── PERSISTÊNCIA ──


def _novo_registro(
    campos: Mapping[str, Any], usuario_id: str, origem: str, config, agora
) -> FaqEvento:
    usuario_ref, modo = referencia_usuario(usuario_id, config)
    return FaqEvento(
        **campos,
        origem=origem,
        usuario_ref=usuario_ref,
        modo_id_usuario=modo,
        recebido_em=agora,
    )


def _gravar_sem_duplicar(
    db: Session,
    validos: Sequence[Mapping[str, Any]],
    usuario_id: str,
    origem: str,
    config: ConfiguracaoFaqMonitoramento,
    agora: datetime,
    resultado: ResultadoColeta,
) -> None:
    ids = [c["evento_id"] for c in validos]
    consulta = select(FaqEvento.evento_id).where(FaqEvento.evento_id.in_(ids))
    existentes = set(db.execute(consulta).scalars()) if ids else set()
    vistos: set[str] = set()
    for campos in validos:
        if campos["evento_id"] in existentes or campos["evento_id"] in vistos:
            resultado.duplicados += 1
            continue
        vistos.add(campos["evento_id"])
        db.add(_novo_registro(campos, usuario_id, origem, config, agora))
        resultado.aceitos += 1
    db.commit()


def registrar_eventos(
    db: Session,
    usuario_id: str,
    brutos: Sequence[Any],
    config: ConfiguracaoFaqMonitoramento,
    agora: datetime,
    *,
    origem: str = ORIGEM_FRONT,
    descartados_cliente: int = 0,
) -> ResultadoColeta:
    """Valida, deduplica por `evento_id` e grava. Monitoramento desligado: no-op."""
    resultado = ResultadoColeta()
    if not config.habilitado:
        return resultado

    validos: list[dict[str, Any]] = []
    for bruto in brutos:
        try:
            campos, descartados = validar_evento(bruto, config, agora, origem)
        except _Rejeitado as exc:
            resultado.rejeitados[exc.motivo] += 1
            continue
        resultado.campos_descartados += descartados
        validos.append(campos)

    try:
        _gravar_sem_duplicar(db, validos, usuario_id, origem, config, agora, resultado)
    except SQLAlchemyError:
        db.rollback()
        falhas = len(validos) - resultado.duplicados
        resultado.aceitos = 0
        print(
            f"[FAQ] ERRO persistencia de eventos falhou: eventos={falhas}", flush=True
        )
        _contabilizar_com_seguranca(db, agora, config, falhas_persistencia=falhas)
        raise FalhaPersistencia() from None

    _contabilizar_com_seguranca(
        db,
        agora,
        config,
        aceitos=resultado.aceitos,
        rejeitados=resultado.rejeitados,
        duplicados=resultado.duplicados,
        descartes_cliente=descartados_cliente,
    )
    if resultado.total_rejeitados or resultado.campos_descartados:
        print(
            f"[FAQ] coleta origem={origem} aceitos={resultado.aceitos} "
            f"rejeitados={dict(resultado.rejeitados)} "
            f"campos_descartados={resultado.campos_descartados}",
            flush=True,
        )
    return resultado


def _contabilizar_com_seguranca(db: Session, agora, config, **contadores) -> None:
    """A contagem de saúde nunca derruba a requisição; a falha vira log."""
    try:
        saude.contabilizar(db, agora, config, **contadores)
    except SQLAlchemyError:
        db.rollback()
        print("[FAQ] ERRO nao foi possivel registrar a saude da coleta.", flush=True)


def registrar_evento_servidor(
    db: Session,
    usuario_id: str,
    evento: str,
    sessao_faq_id: str,
    config: ConfiguracaoFaqMonitoramento,
    agora: datetime,
    **campos: Any,
) -> None:
    """Grava um evento de origem `back` pelo mesmo caminho de validação."""
    bruto = {
        "evento_id": str(uuid.uuid4()),
        "evento": evento,
        "versao_schema": VERSAO_SCHEMA_ATUAL,
        "escopo": "usuario",
        "sessao_faq_id": sessao_faq_id,
        "ocorrido_em": agora.isoformat(),
        **campos,
    }
    try:
        registrar_eventos(db, usuario_id, [bruto], config, agora, origem=ORIGEM_BACK)
    except FalhaPersistencia:
        pass  # já contada e registrada em log; o FAQ do usuário segue funcionando
