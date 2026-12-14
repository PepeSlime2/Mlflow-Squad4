"""Validadores de fatos de teste: erro com arquivo, linha e campo exatos."""

from dataclasses import dataclass, field

from pydantic import ValidationError

from alucina.entidades import canonizar_entidades
from alucina.schema import CAMPOS, FatoTeste

# Tradução das mensagens do Pydantic mais comuns para o usuário final.
_MENSAGENS = {
    "missing": "campo obrigatório ausente",
    "extra_forbidden": f"campo desconhecido (permitidos: {', '.join(CAMPOS)})",
    "string_too_short": "não pode ser vazio",
    "string_type": "deve ser texto",
    "list_type": "deve ser uma lista de textos",
}


class ErroValidacao(ValueError):
    """Entrada inválida. `linha` é 1-based; `campo` é None quando não se aplica."""

    def __init__(
        self,
        motivo: str,
        linha: int | None = None,
        campo: str | None = None,
        arquivo: str | None = None,
    ) -> None:
        self.motivo = motivo
        self.linha = linha
        self.campo = campo
        self.arquivo = arquivo
        super().__init__(self._formata())

    def _formata(self) -> str:
        partes = [p for p in (self.arquivo, self.linha and f"linha {self.linha}") if p]
        if self.campo is not None:
            partes.append(f"campo '{self.campo}'")
        prefixo = ", ".join(partes)
        return f"{prefixo}: {self.motivo}" if prefixo else self.motivo

    def com_arquivo(self, arquivo: str) -> "ErroValidacao":
        return ErroValidacao(self.motivo, self.linha, self.campo, arquivo)


@dataclass
class RegistroBruto:
    """Registro lido de um arquivo, antes da validação, com a origem de cada campo."""

    dados: dict
    linha: int
    linhas_campos: dict[str, int] = field(default_factory=dict)

    def linha_de(self, loc: tuple = ()) -> int:
        """Linha mais específica conhecida para `loc` (ex.: ("entities", 1))."""
        for tamanho in range(len(loc), 0, -1):
            chave = ".".join(str(p) for p in loc[:tamanho])
            if chave in self.linhas_campos:
                return self.linhas_campos[chave]
        return self.linha


def validar_registro(registro: RegistroBruto) -> FatoTeste:
    """Valida um registro bruto contra o schema canônico."""
    try:
        return FatoTeste.model_validate(registro.dados)
    except ValidationError as exc:
        # Erros em campos presentes (ex.: nome digitado errado) vêm antes de
        # "ausente", que costuma ser consequência deles; depois, ordem de linha.
        erro = min(
            exc.errors(),
            key=lambda e: (e["type"] == "missing", registro.linha_de(e["loc"])),
        )
        loc = erro["loc"]
        campo = str(loc[0]) if loc else None
        motivo = _MENSAGENS.get(erro["type"], erro["msg"])
        if len(loc) > 1 and isinstance(loc[1], int):
            motivo = f"item {loc[1] + 1}: {motivo}"
        raise ErroValidacao(motivo, registro.linha_de(loc), campo) from None


def validar_registros(registros: list[RegistroBruto]) -> list[FatoTeste]:
    """Valida todos os registros, na ordem do arquivo; falha no primeiro erro.

    Devolve os fatos com entidades canonizadas no lote (mesma grafia em todos).
    """
    if not registros:
        raise ErroValidacao("nenhum fato de teste encontrado")
    fatos: list[FatoTeste] = []
    linha_por_id: dict[str, int] = {}
    for registro in registros:
        fato = validar_registro(registro)
        if fato.id in linha_por_id:
            raise ErroValidacao(
                f"id '{fato.id}' duplicado (já usado na linha {linha_por_id[fato.id]})",
                registro.linha_de(("id",)),
                "id",
            )
        linha_por_id[fato.id] = registro.linha_de(("id",))
        fatos.append(fato)
    return canonizar_entidades(fatos)
