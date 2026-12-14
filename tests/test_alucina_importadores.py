"""Testes dos importadores ALUCINA (E07.001) com fixtures reais de citros."""

from pathlib import Path

import pytest

from alucina.importadores import importar_arquivo
from alucina.validacao import ErroValidacao

FIXTURES = Path(__file__).parent / "fixtures" / "alucina"
FORMATOS = ["json", "csv", "txt"]


# ── CRITÉRIO 1: importação de JSON, CSV e TXT ──


@pytest.mark.parametrize("formato", FORMATOS)
def test_importa_arquivo_gera_registros_com_campos_canonicos(formato: str) -> None:
    fatos = importar_arquivo(FIXTURES / f"fatos_citros.{formato}")

    assert len(fatos) == 15
    assert [f.id for f in fatos] == [f"sb100-{n:03d}" for n in range(1, 16)]

    primeiro = fatos[0]
    assert primeiro.source_fact == (
        "A citricultura representa cerca de 55% do volume das oito principais "
        "frutíferas brasileiras."
    )
    assert primeiro.prompt == (
        "Qual é a participação da citricultura no volume das oito principais "
        "frutíferas brasileiras?"
    )
    assert primeiro.entities == ["citricultura", "frutíferas brasileiras"]
    assert primeiro.context is None
    assert primeiro.domain == "citros"

    com_contexto = fatos[5]
    assert com_contexto.id == "sb100-006"
    assert com_contexto.context == (
        "Porque pulverizações podem deixar nutrientes aderidos à superfície das "
        "folhas e causar erro na interpretação da análise."
    )
    assert com_contexto.entities == ["amostragem foliar", "talhão"]


def test_tres_formatos_produzem_os_mesmos_registros() -> None:
    por_formato = {
        formato: [
            f.model_dump()
            for f in importar_arquivo(FIXTURES / f"fatos_citros.{formato}")
        ]
        for formato in FORMATOS
    }

    assert por_formato["csv"] == por_formato["json"]
    assert por_formato["txt"] == por_formato["json"]


# ── CRITÉRIO 2: erro aponta campo e linha exatos, sem processamento parcial ──


@pytest.mark.parametrize(
    ("arquivo", "linha", "campo"),
    [
        ("sem_prompt.json", 8, "prompt"),
        ("entities_tipo_errado.json", 6, "entities"),
        ("sintaxe_invalida.json", 6, None),
        ("source_fact_vazio.csv", 4, "source_fact"),
        ("coluna_desconhecida.csv", 1, "promt"),
        ("campo_desconhecido.txt", 8, "promtp"),
        ("sem_prompt.txt", 6, "prompt"),
        ("linha_malformada.txt", 4, None),
    ],
)
def test_input_invalido_aponta_campo_e_linha_exatos(
    arquivo: str, linha: int, campo: str | None
) -> None:
    with pytest.raises(ErroValidacao) as exc:
        importar_arquivo(FIXTURES / "invalidos" / arquivo)

    erro = exc.value
    assert erro.linha == linha
    assert erro.campo == campo
    assert erro.arquivo == arquivo
    assert f"linha {linha}" in str(erro)
    if campo is not None:
        assert f"campo '{campo}'" in str(erro)


def test_falha_no_primeiro_erro_sem_devolver_registros_parciais() -> None:
    # id_duplicado.csv tem dois erros: id repetido (linha 3) e prompt vazio (linha 4).
    with pytest.raises(ErroValidacao) as exc:
        importar_arquivo(FIXTURES / "invalidos" / "id_duplicado.csv")

    assert (exc.value.linha, exc.value.campo) == (3, "id")
    assert "sb100-011" in str(exc.value)


def test_arquivo_fora_de_utf8_aponta_a_linha(tmp_path: Path) -> None:
    # Exportação típica do Excel no Windows (cp1252) em vez de UTF-8.
    arquivo = tmp_path / "fatos_cp1252.csv"
    arquivo.write_bytes(
        "id,source_fact,prompt\n"
        "sb100-001,Pertencem ao gênero Citrus spp.,A que gênero pertencem?\n"
        "sb100-004,De 1,2 a 1,6 g kg.,Qual é a faixa adequada de fósforo foliar?\n".encode(
            "cp1252"
        )
    )

    with pytest.raises(ErroValidacao) as exc:
        importar_arquivo(arquivo)

    assert exc.value.linha == 2
    assert "UTF-8" in str(exc.value)


def test_extensao_nao_suportada_e_rejeitada(tmp_path: Path) -> None:
    arquivo = tmp_path / "fatos.xlsx"
    arquivo.write_bytes(b"")

    with pytest.raises(ErroValidacao) as exc:
        importar_arquivo(arquivo)

    assert ".xlsx" in str(exc.value)
