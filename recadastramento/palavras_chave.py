"""Dicionário versionado de palavras-chave por perfil de público.

Qualquer mudança nos termos exige subir
`VERSAO_REGRAS` e atualizar `RECADASTRAMENTO.md` (o teste
`test_recadastramento_documento` falha se o documento ficar para trás).

Os termos são escritos como o usuário os digitaria; a comparação ignora
maiúsculas, acentos e aceita plural simples (ver `regras._compilar_termo`).
O perfil `visitante` não tem termos: nunca é destino de recadastramento.
"""

from __future__ import annotations

VERSAO_REGRAS = "2026-12-v1"

PALAVRAS_CHAVE: dict[str, tuple[str, ...]] = {
    "produtor_rural": (
        "minha propriedade",
        "minha fazenda",
        "meu sítio",
        "meu pomar",
        "minha lavoura",
        "meu talhão",
        "meus talhões",
        "minha produção",
        "minha colheita",
        "meu plantio",
    ),
    "cooperativa": (
        "cooperativa",
        "cooperados",
        "cooperado",
        "associados",
        "nossos produtores",
        "entrega coletiva",
        "compra coletiva",
    ),
    "empresa": (
        "nosso produto",
        "nossos produtos",
        "registro de produto",
        "nossos clientes",
        "comercialização",
        "lançamento do produto",
        "portfólio",
        "nossa empresa",
        "revenda",
    ),
    "pesquisador_universitario": (
        "experimento",
        "delineamento",
        "artigo",
        "tese",
        "dissertação",
        "metodologia",
        "revisão bibliográfica",
        "iniciação científica",
        "orientador",
        "análise estatística",
    ),
    "tecnico": (
        "receituário",
        "laudo",
        "visita técnica",
        "assistência técnica",
        "recomendar ao produtor",
        "recomendação ao produtor",
        "meus produtores",
        "atendo produtores",
        "extensão rural",
        "consultoria",
    ),
    "instituicao_publica": (
        "política pública",
        "políticas públicas",
        "fiscalização",
        "legislação",
        "defesa agropecuária",
        "regulamentação",
        "programa governamental",
        "órgão público",
        "edital",
        "secretaria de agricultura",
    ),
}
