"""Normalização de entidades: deduplicação de grafias variantes.

Duas grafias são a mesma entidade quando têm a mesma `chave_entidade`:
iguais após normalização Unicode de compatibilidade (K₂O = K2O), remoção de
acentos (fósforo = fosforo), caixa (Nitrogênio = NITROGÊNIO) e espaços
(análise  foliar = análise foliar). Prevalece a primeira grafia vista.
"""

import re
import unicodedata
from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from alucina.schema import FatoTeste

_ESPACOS = re.compile(r"\s+")


def _compacta_espacos(texto: str) -> str:
    return _ESPACOS.sub(" ", texto).strip()


def chave_entidade(entidade: str) -> str:
    """Chave de comparação: grafias variantes da mesma entidade têm a mesma chave."""
    compat = unicodedata.normalize("NFKD", entidade)
    sem_acentos = "".join(c for c in compat if not unicodedata.combining(c))
    return _compacta_espacos(sem_acentos.casefold())


def normalizar_entidades(entidades: Iterable[str]) -> list[str]:
    """Compacta espaços e remove grafias duplicadas, mantendo a 1ª e a ordem."""
    vistas: dict[str, str] = {}
    for entidade in entidades:
        grafia = _compacta_espacos(unicodedata.normalize("NFC", entidade))
        vistas.setdefault(chave_entidade(grafia), grafia)
    return list(vistas.values())


def canonizar_entidades(fatos: list["FatoTeste"]) -> list["FatoTeste"]:
    """Usa em todos os fatos a 1ª grafia de cada entidade vista no lote."""
    canonica: dict[str, str] = {}
    resultado = []
    for fato in fatos:
        entidades = [canonica.setdefault(chave_entidade(e), e) for e in fato.entities]
        resultado.append(
            fato.model_copy(update={"entities": normalizar_entidades(entidades)})
        )
    return resultado
