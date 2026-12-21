"""FAQ_MONITORAMENTO.md descreve o que o código implementa (critério 10)."""

from pathlib import Path

from faq.catalogo import CAMPOS_COMUNS, EVENTOS
from faq.configuracao import MODOS_ID_USUARIO
from faq.consulta import FiltrosConsulta
from faq.saude import STATUS_JANELA

DOCUMENTO = Path(__file__).parent.parent / "FAQ_MONITORAMENTO.md"

VARIAVEIS = (
    "FAQ_MONITORAMENTO_HABILITADO",
    "FAQ_MONITORAMENTO_MODO_ID_USUARIO",
    "FAQ_MONITORAMENTO_SALT_ID_USUARIO",
    "FAQ_MONITORAMENTO_RETENCAO_DIAS",
    "FAQ_MONITORAMENTO_PERMISSOES_AUTORIZADAS",
    "FAQ_MONITORAMENTO_GUARDAR_TEXTO_PERGUNTA",
    "FAQ_MONITORAMENTO_CAMPOS_PERMITIDOS",
    "FAQ_MONITORAMENTO_INTERVALO_HEARTBEAT_SEG",
)
INDICADORES = (
    "total_aberturas",
    "sessoes",
    "usuarios_ativos",
    "eventos_sem_usuario",
    "perguntas_mais_consultadas",
    "selecoes_de_pergunta",
    "listas_servidas",
    "listas_carregadas",
    "listas_vazias",
    "falhas_carregamento",
    "duracao_media_ms",
    "listas_servidas_sem_confirmacao_front",
)
ENDPOINTS = (
    "GET /faq/perguntas",
    "POST /faq/eventos",
    "GET /faq/monitoramento/eventos",
    "GET /faq/monitoramento/indicadores",
    "GET /faq/monitoramento/saude",
)


def test_documento_descreve_eventos_campos_configuracoes_e_indicadores() -> None:
    texto = DOCUMENTO.read_text(encoding="utf-8")

    faltando = [
        termo
        for termo in (
            *EVENTOS,
            *(c for esp in EVENTOS.values() for c in esp.campos),
            *CAMPOS_COMUNS,
            *VARIAVEIS,
            *MODOS_ID_USUARIO,
            *STATUS_JANELA,
            *INDICADORES,
            *ENDPOINTS,
            *FiltrosConsulta.__dataclass_fields__,
            "faq:monitorar",
            "python -m faq.expurgar",
            "python -m faq.conceder_permissao",
            "JWT_SECRET_KEY",
        )
        if f"`{termo}`" not in texto
    ]

    assert faltando == []


def test_documento_tem_politica_de_dados_limitacoes_e_quem_altera_configuracao() -> (
    None
):
    texto = DOCUMENTO.read_text(encoding="utf-8")

    for secao in (
        "## Catálogo de eventos",
        "## Indicadores",
        "## Configurações ajustáveis pelo PO",
        "## Política de dados",
        "## Retenção",
        "## Saúde da coleta",
        "## Permissões",
        "## Contrato da API",
        "## Limitações",
    ):
        assert secao in texto
    assert "política aplicada com valor padrão configurável" in texto
    assert "Quem altera" in texto
