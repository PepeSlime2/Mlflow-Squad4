"""Identificação do usuário e da pergunta nos eventos (critérios 3, 8 e 9).

- `referencia_usuario`: o valor gravado em `faq_eventos.usuario_ref`, conforme
  o modo vigente **no momento da gravação**. Nunca há tabela de
  correspondência pseudônimo -> id: um registro pseudonimizado não é revertido
  por uma troca de modo posterior.
- `id_pergunta`: HMAC do texto normalizado. A mesma pergunta tem o mesmo id
  para todos os usuários (pronto para o FAQ global) sem guardar o texto.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import unicodedata

from faq.configuracao import (
    MODO_ANONIMO,
    MODO_ID_INTERNO,
    MODO_PSEUDONIMIZADO,
    ConfiguracaoFaqMonitoramento,
)

# Sem chave (salt próprio nem derivada da JWT), o id da pergunta usa uma chave aleatória do processo:
# fica estável até a API reiniciar e não pode ser recalculado por fora.
_CHAVE_DO_PROCESSO = secrets.token_bytes(32)
_PREFIXO_USUARIO = b"sb100-faq-usuario:"
_PREFIXO_PERGUNTA = b"sb100-faq-pergunta:"


def _hmac(chave: bytes, prefixo: bytes, valor: str) -> str:
    return hmac.new(chave, prefixo + valor.encode("utf-8"), hashlib.sha256).hexdigest()


def referencia_usuario(
    usuario_id: str, config: ConfiguracaoFaqMonitoramento
) -> tuple[str | None, str]:
    """(valor a gravar, modo efetivamente aplicado)."""
    if config.modo_id_usuario == MODO_ID_INTERNO:
        return usuario_id, MODO_ID_INTERNO
    if config.modo_id_usuario == MODO_PSEUDONIMIZADO and config.salt_id_usuario:
        chave = config.salt_id_usuario.encode("utf-8")
        return _hmac(chave, _PREFIXO_USUARIO, usuario_id), MODO_PSEUDONIMIZADO
    return None, MODO_ANONIMO


def normalizar_pergunta(texto: str) -> str:
    """Minúsculas, sem acentos e com espaços simples."""
    sem_acento = "".join(
        c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c)
    )
    return " ".join(sem_acento.lower().split())


def id_pergunta(texto: str, config: ConfiguracaoFaqMonitoramento) -> str:
    chave = (
        config.salt_id_usuario.encode("utf-8")
        if config.salt_id_usuario
        else _CHAVE_DO_PROCESSO
    )
    return _hmac(chave, _PREFIXO_PERGUNTA, normalizar_pergunta(texto))
