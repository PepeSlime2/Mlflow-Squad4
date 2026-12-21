"""FAQ por usuário: perguntas mais frequentes do próprio histórico.

Lê só as perguntas do dono pela camada de finalidade já existente
(`recadastramento.fontes.perguntas_do_usuario`: select explícito de
`mensagens.content` com `role = 'user'`). O texto é devolvido apenas ao
próprio usuário; o monitoramento usa o `id` (HMAC), não o texto.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from faq.configuracao import ConfiguracaoFaqMonitoramento
from faq.identidade import id_pergunta, normalizar_pergunta
from recadastramento.fontes import perguntas_do_usuario

JANELA_HISTORICO = 200
LIMITE_PADRAO = 10
LIMITE_MAXIMO = 20


@dataclass(frozen=True)
class PerguntaFrequente:
    id: str
    texto: str
    total: int


def perguntas_frequentes(
    db: Session,
    usuario_id: str,
    config: ConfiguracaoFaqMonitoramento,
    limite: int = LIMITE_PADRAO,
) -> list[PerguntaFrequente]:
    """Agrupa pelo texto normalizado; ordena por frequência e, no empate, pela
    pergunta feita mais recentemente. O texto exibido é a última forma digitada."""
    contagem: dict[str, int] = {}
    ultima_forma: dict[str, str] = {}
    ultima_posicao: dict[str, int] = {}
    perguntas = perguntas_do_usuario(db, usuario_id, JANELA_HISTORICO)
    for posicao, pergunta in enumerate(perguntas):
        chave = normalizar_pergunta(pergunta)
        if not chave:
            continue
        contagem[chave] = contagem.get(chave, 0) + 1
        ultima_forma[chave] = " ".join(pergunta.split())
        ultima_posicao[chave] = posicao
    ordem = sorted(contagem, key=lambda c: (-contagem[c], -ultima_posicao[c]))
    return [
        PerguntaFrequente(
            id=id_pergunta(chave, config),
            texto=ultima_forma[chave],
            total=contagem[chave],
        )
        for chave in ordem[:limite]
    ]
