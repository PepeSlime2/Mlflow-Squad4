"""Configuração do monitoramento do FAQ (variáveis `FAQ_MONITORAMENTO_*`).

Os padrões são a política aprovada vigente. Valor inválido cai no fallback
mais restritivo e gera um aviso (sem expor o valor de segredos). Padrões,
valores possíveis e impacto de cada variável estão em FAQ_MONITORAMENTO.md.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache

import auth
from faq.catalogo import campos_do_catalogo, campos_obrigatorios

# ── MODOS DE IDENTIFICAÇÃO ──

MODO_PSEUDONIMIZADO = "pseudonimizado"
MODO_ID_INTERNO = "id_interno"
MODO_ANONIMO = "anonimo"
MODOS_ID_USUARIO: tuple[str, ...] = (MODO_PSEUDONIMIZADO, MODO_ID_INTERNO, MODO_ANONIMO)

# ── PADRÕES APROVADOS ──

PERMISSAO_MONITORAR = "faq:monitorar"
RETENCAO_PADRAO_DIAS = 90
RETENCAO_MAXIMA_DIAS = 365
HEARTBEAT_PADRAO_SEG = 300
HEARTBEAT_MIN_SEG = 30
HEARTBEAT_MAX_SEG = 3600
SALT_MIN_CARACTERES = 32

# ── ORIGEM DA CHAVE DE PSEUDONIMIZAÇÃO ──

ORIGEM_SALT_PROPRIA = "faq_monitoramento_salt_id_usuario"
ORIGEM_SALT_JWT = "jwt_secret_key"
ORIGEM_SALT_NENHUMA = "nenhuma"

# Rótulo fixo: a chave do FAQ é diferente da chave que assina os tokens.
_ROTULO_DERIVACAO = b"sb100-faq-monitoramento:chave-pseudonimizacao:v1"
_AVISO_SALT_CURTO = (
    "FAQ_MONITORAMENTO_SALT_ID_USUARIO com menos de "
    f"{SALT_MIN_CARACTERES} caracteres; usuario registrado como anonimo."
)
_AVISO_JWT_INSEGURA = (
    "JWT_SECRET_KEY ausente, curta ou com o valor padrao de desenvolvimento e "
    "FAQ_MONITORAMENTO_SALT_ID_USUARIO nao definida; usuario registrado como anonimo."
)

_VERDADEIROS = ("true", "1", "sim", "yes")
_FALSOS = ("false", "0", "nao", "não", "no")
_PERMISSAO_RE = re.compile(r"^[a-z_]+:[a-z_]+$")


@dataclass(frozen=True)
class ConfiguracaoFaqMonitoramento:
    habilitado: bool = True
    modo_id_usuario: str = MODO_PSEUDONIMIZADO
    salt_id_usuario: str = field(default="", repr=False)
    origem_salt: str = ORIGEM_SALT_NENHUMA
    retencao_dias: int = RETENCAO_PADRAO_DIAS
    permissoes_autorizadas: tuple[str, ...] = (PERMISSAO_MONITORAR,)
    guardar_texto_pergunta: bool = False
    campos_permitidos: frozenset[str] = field(default_factory=campos_do_catalogo)
    intervalo_heartbeat_seg: int = HEARTBEAT_PADRAO_SEG
    avisos: tuple[str, ...] = field(default=(), compare=False)

    @classmethod
    def do_ambiente(
        cls, env: Mapping[str, str] | None = None
    ) -> ConfiguracaoFaqMonitoramento:
        """Lê e valida as variáveis; nunca lança por valor inválido.

        Sem `env`, lê o ambiente real e usa a mesma `JWT_SECRET_KEY` do login
        (`auth.JWT_SECRET_KEY`); com `env`, lê `JWT_SECRET_KEY` dele (testes).
        """
        chave_jwt = (
            auth.JWT_SECRET_KEY if env is None else (env.get("JWT_SECRET_KEY") or "")
        ).strip()
        env = os.environ if env is None else env
        avisos: list[str] = []

        def bruto(nome: str) -> str:
            return (env.get(nome) or "").strip()

        habilitado = _booleano(
            bruto("FAQ_MONITORAMENTO_HABILITADO"), True, "HABILITADO", avisos
        )
        guardar_texto = _booleano(
            bruto("FAQ_MONITORAMENTO_GUARDAR_TEXTO_PERGUNTA"),
            False,
            "GUARDAR_TEXTO_PERGUNTA",
            avisos,
        )
        salt, origem_salt, aviso_salt = _chave_pseudonimizacao(
            bruto("FAQ_MONITORAMENTO_SALT_ID_USUARIO"), chave_jwt
        )
        return cls(
            habilitado=habilitado,
            modo_id_usuario=_modo(
                bruto("FAQ_MONITORAMENTO_MODO_ID_USUARIO"), salt, aviso_salt, avisos
            ),
            salt_id_usuario=salt,
            origem_salt=origem_salt,
            retencao_dias=_retencao(bruto("FAQ_MONITORAMENTO_RETENCAO_DIAS"), avisos),
            permissoes_autorizadas=_permissoes(
                bruto("FAQ_MONITORAMENTO_PERMISSOES_AUTORIZADAS"), avisos
            ),
            guardar_texto_pergunta=guardar_texto,
            campos_permitidos=_campos(
                bruto("FAQ_MONITORAMENTO_CAMPOS_PERMITIDOS"), avisos
            ),
            intervalo_heartbeat_seg=_heartbeat(
                bruto("FAQ_MONITORAMENTO_INTERVALO_HEARTBEAT_SEG"), avisos
            ),
            avisos=tuple(avisos),
        )


# ── VALIDADORES (fallback restritivo + aviso) ──


def _booleano(valor: str, padrao: bool, nome: str, avisos: list[str]) -> bool:
    if not valor:
        return padrao
    if valor.lower() in _VERDADEIROS:
        return True
    if valor.lower() in _FALSOS:
        return False
    avisos.append(f"FAQ_MONITORAMENTO_{nome} invalido; usando false.")
    return False


def _chave_pseudonimizacao(salt_proprio: str, chave_jwt: str) -> tuple[str, str, str]:
    """Escolhe a chave do HMAC: (chave, origem, aviso se não houver chave).

    1. `FAQ_MONITORAMENTO_SALT_ID_USUARIO`, se definida (substitui a padrão);
    2. senão, chave derivada da `JWT_SECRET_KEY` (padrão, nada a configurar).
    Salt próprio inválido não cai para a JWT: fica sem chave (mais restritivo).
    A `JWT_SECRET_KEY` vazia, curta ou igual ao valor público de
    desenvolvimento não serve, porque permitiria reverter os pseudônimos.
    """
    if salt_proprio:
        if len(salt_proprio) >= SALT_MIN_CARACTERES:
            return salt_proprio, ORIGEM_SALT_PROPRIA, ""
        return "", ORIGEM_SALT_NENHUMA, _AVISO_SALT_CURTO
    if len(chave_jwt) < SALT_MIN_CARACTERES or chave_jwt == auth.JWT_SECRET_KEY_PADRAO:
        return "", ORIGEM_SALT_NENHUMA, _AVISO_JWT_INSEGURA
    derivada = hmac.new(
        chave_jwt.encode("utf-8"), _ROTULO_DERIVACAO, hashlib.sha256
    ).hexdigest()
    return derivada, ORIGEM_SALT_JWT, ""


def _modo(valor: str, salt: str, aviso_salt: str, avisos: list[str]) -> str:
    modo = valor.lower() or MODO_PSEUDONIMIZADO
    if modo not in MODOS_ID_USUARIO:
        avisos.append("FAQ_MONITORAMENTO_MODO_ID_USUARIO invalido; usando anonimo.")
        return MODO_ANONIMO
    if modo == MODO_PSEUDONIMIZADO and not salt:
        avisos.append(aviso_salt)
        return MODO_ANONIMO
    return modo


def _retencao(valor: str, avisos: list[str]) -> int:
    if not valor:
        return RETENCAO_PADRAO_DIAS
    try:
        dias = int(valor)
    except ValueError:
        dias = 0
    if dias < 1:
        avisos.append(
            "FAQ_MONITORAMENTO_RETENCAO_DIAS invalido; usando "
            f"{RETENCAO_PADRAO_DIAS} dias."
        )
        return RETENCAO_PADRAO_DIAS
    if dias > RETENCAO_MAXIMA_DIAS:
        avisos.append(
            "FAQ_MONITORAMENTO_RETENCAO_DIAS acima do teto; usando "
            f"{RETENCAO_MAXIMA_DIAS} dias."
        )
        return RETENCAO_MAXIMA_DIAS
    return dias


def _permissoes(valor: str, avisos: list[str]) -> tuple[str, ...]:
    if not valor:
        return (PERMISSAO_MONITORAR,)
    itens = [p.strip() for p in valor.split(",") if p.strip()]
    validas = tuple(dict.fromkeys(p for p in itens if _PERMISSAO_RE.match(p)))
    if len(validas) != len(itens) or not validas:
        avisos.append(
            "FAQ_MONITORAMENTO_PERMISSOES_AUTORIZADAS com itens invalidos "
            "(formato area:acao); itens invalidos ignorados."
        )
    return validas or (PERMISSAO_MONITORAR,)


def _campos(valor: str, avisos: list[str]) -> frozenset[str]:
    catalogo = campos_do_catalogo()
    if not valor:
        return catalogo
    pedidos = {c.strip() for c in valor.split(",") if c.strip()}
    fora = sorted(pedidos - catalogo)
    if fora:
        avisos.append(
            "FAQ_MONITORAMENTO_CAMPOS_PERMITIDOS com campos fora do catalogo "
            f"ignorados: {', '.join(fora)}."
        )
    return frozenset((pedidos & catalogo) | campos_obrigatorios())


def _heartbeat(valor: str, avisos: list[str]) -> int:
    if not valor:
        return HEARTBEAT_PADRAO_SEG
    try:
        segundos = int(valor)
    except ValueError:
        segundos = 0
    if not HEARTBEAT_MIN_SEG <= segundos <= HEARTBEAT_MAX_SEG:
        avisos.append(
            "FAQ_MONITORAMENTO_INTERVALO_HEARTBEAT_SEG fora de "
            f"{HEARTBEAT_MIN_SEG}..{HEARTBEAT_MAX_SEG}; usando {HEARTBEAT_PADRAO_SEG}."
        )
        return HEARTBEAT_PADRAO_SEG
    return segundos


# ── CONFIGURAÇÃO VIGENTE ──


@lru_cache(maxsize=1)
def carregar_configuracao() -> ConfiguracaoFaqMonitoramento:
    """Lida uma vez por processo; mudar uma variável exige reiniciar a API."""
    config = ConfiguracaoFaqMonitoramento.do_ambiente()
    for aviso in config.avisos:
        print(f"[FAQ] AVISO {aviso}", flush=True)
    return config


def obter_configuracao() -> ConfiguracaoFaqMonitoramento:
    """Dependência FastAPI (substituível nos testes)."""
    return carregar_configuracao()
