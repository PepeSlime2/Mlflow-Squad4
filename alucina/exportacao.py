"""Exportação do dataset anotado para o detector anti-alucinação (E07.007).

Gera `train.jsonl`, `val.jsonl`, `test.jsonl` e `manifest.json`. O split é
estratificado por `hallucination_type` e agrupado por `fato_id`: todas as
variantes de um fato ficam no mesmo split, para o detector não ver no teste o
fato que viu no treino.
"""

import hashlib
import json
import random
from collections import Counter
from datetime import date
from pathlib import Path

from alucina.contrato_detector import AVISO_USO_ETICO, VERSAO_CONTRATO, RegistroDetector
from alucina.vocabulario import CONVERSAO_TIPOS

RAIZ_REPOSITORIO = Path(__file__).resolve().parent.parent
DIRETORIO_PADRAO = RAIZ_REPOSITORIO / "data" / "alucina"  # data/ está no .gitignore
PROPORCOES_PADRAO: dict[str, float] = {"train": 0.6, "val": 0.2, "test": 0.2}
_TOTAL = "__total__"


class UsoEticoNaoConfirmado(PermissionError):
    """Exportação sem a confirmação explícita de uso ético."""


class DestinoNaoPermitido(PermissionError):
    """Destino dentro do repositório, fora de `data/` (seria versionado)."""


def exportar_jsonl(registros: list[RegistroDetector], caminho: str | Path) -> None:
    """Grava um `RegistroDetector` por linha, em UTF-8."""
    with Path(caminho).open("w", encoding="utf-8", newline="\n") as saida:
        saida.writelines(r.model_dump_json() + "\n" for r in registros)


# ── PARTICIONAMENTO ESTRATIFICADO ──


def _valida_proporcoes(proporcoes: dict[str, float]) -> None:
    if set(proporcoes) != {"train", "val", "test"}:
        raise ValueError("proporções devem ter exatamente train, val e test")
    if any(p <= 0 for p in proporcoes.values()):
        raise ValueError("proporções devem ser positivas")
    if abs(sum(proporcoes.values()) - 1.0) > 1e-9:
        raise ValueError("proporções devem somar 1")


def particionar(
    registros: list[RegistroDetector],
    proporcoes: dict[str, float] | None = None,
    semente: int = 0,
) -> dict[str, list[RegistroDetector]]:
    """Divide em train/val/test estratificando por tipo e agrupando por fato.

    Guloso: os fatos (grupos) são distribuídos um a um, começando pelos que
    têm os tipos mais raros; cada fato vai para o split em que mais aproxima
    as contagens por tipo dos alvos (proporção × total do tipo), com
    prioridade para cobrir um tipo ainda ausente do split. A semente desempata
    a ordem dos fatos.
    """
    proporcoes = proporcoes or PROPORCOES_PADRAO
    _valida_proporcoes(proporcoes)
    nomes = list(proporcoes)

    grupos: dict[str, list[RegistroDetector]] = {}
    for registro in registros:
        grupos.setdefault(registro.fato_id, []).append(registro)
    tipos_do_grupo = {
        fato: Counter(r.hallucination_type for r in regs) | Counter({_TOTAL: len(regs)})
        for fato, regs in grupos.items()
    }
    total: Counter[str] = sum(tipos_do_grupo.values(), Counter())
    alvo = {s: {t: proporcoes[s] * n for t, n in total.items()} for s in nomes}
    atual = {s: Counter() for s in nomes}

    ordem = list(grupos)
    random.Random(semente).shuffle(ordem)
    ordem.sort(
        key=lambda f: (
            min(total[t] for t in tipos_do_grupo[f] if t != _TOTAL),
            -tipos_do_grupo[f][_TOTAL],
        )
    )

    def _custo(split: str, fato: str) -> float:
        """Variação do erro quadrático, relativo ao total de cada tipo."""
        custo = 0.0
        for tipo, n in tipos_do_grupo[fato].items():
            antes = (atual[split][tipo] - alvo[split][tipo]) / total[tipo]
            custo += (antes + n / total[tipo]) ** 2 - antes**2
            if tipo != _TOTAL and atual[split][tipo] == 0 and total[tipo] >= len(nomes):
                custo -= 1.0  # cobrir o tipo no split vale mais que a proporção
        return custo

    destino_do_fato = {}
    for fato in ordem:
        escolhido = min(nomes, key=lambda s: _custo(s, fato))
        atual[escolhido] += tipos_do_grupo[fato]
        destino_do_fato[fato] = escolhido

    splits: dict[str, list[RegistroDetector]] = {s: [] for s in nomes}
    for registro in registros:  # mantém a ordem original dentro de cada split
        splits[destino_do_fato[registro.fato_id]].append(registro)
    return splits


def validar_dataset(splits: dict[str, list[RegistroDetector]]) -> None:
    """Invariantes do dataset: id único e cada fato em um único split."""
    ids: set[str] = set()
    split_do_fato: dict[str, str] = {}
    for nome, registros in splits.items():
        for registro in registros:
            if registro.id in ids:
                raise ValueError(f"id repetido no dataset: '{registro.id}'")
            ids.add(registro.id)
            anterior = split_do_fato.setdefault(registro.fato_id, nome)
            if anterior != nome:
                raise ValueError(
                    f"fato '{registro.fato_id}' em mais de um split ({anterior}, {nome})"
                )


# ── EXPORTAÇÃO COM CONTROLE DE USO ──


def verificar_destino(destino: str | Path) -> None:
    """Recusa destino dentro do repositório e fora de `data/` (seria versionado)."""
    destino = Path(destino)
    resolvido = destino.resolve()
    if resolvido.is_relative_to(RAIZ_REPOSITORIO) and not resolvido.is_relative_to(
        RAIZ_REPOSITORIO / "data"
    ):
        raise DestinoNaoPermitido(
            f"destino '{destino}' seria versionado no git; use data/ (ignorado) "
            "ou um diretório fora do repositório"
        )


def _sha256(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def _contagens(registros: list[RegistroDetector]) -> dict:
    return {
        "total": len(registros),
        "fatos": len({r.fato_id for r in registros}),
        "por_gold_label": dict(
            sorted(Counter(str(r.gold_label) for r in registros).items())
        ),
        "por_tipo": dict(
            sorted(Counter(r.hallucination_type for r in registros).items())
        ),
        "por_operador": dict(sorted(Counter(r.operator for r in registros).items())),
    }


def exportar_dataset(
    registros: list[RegistroDetector],
    destino: str | Path = DIRETORIO_PADRAO,
    *,
    aceite_uso_etico: bool,
    semente: int = 0,
    proporcoes: dict[str, float] | None = None,
) -> dict:
    """Particiona, valida e grava os splits + `manifest.json`; devolve o manifesto.

    Exige `aceite_uso_etico=True`: o dataset contém conteúdo fabricado.
    """
    if aceite_uso_etico is not True:
        raise UsoEticoNaoConfirmado(
            "o dataset contém conteúdo fabricado: confirme o uso ético "
            f"(aceite_uso_etico=True). Aviso: {AVISO_USO_ETICO}"
        )
    destino = Path(destino)
    verificar_destino(destino)
    proporcoes = proporcoes or PROPORCOES_PADRAO
    splits = particionar(registros, proporcoes, semente)
    validar_dataset(splits)

    destino.mkdir(parents=True, exist_ok=True)
    arquivos = {}
    for nome, regs in splits.items():
        caminho = destino / f"{nome}.jsonl"
        exportar_jsonl(regs, caminho)
        arquivos[caminho.name] = _sha256(caminho)

    tipos = {r.hallucination_type for r in registros}
    manifesto = {
        "versao_contrato": VERSAO_CONTRATO,
        "aviso_uso": AVISO_USO_ETICO,
        "gerado_em": date.today().isoformat(),
        "semente": semente,
        "proporcoes": proporcoes,
        "label_source": sorted({r.label_source for r in registros}),
        "tabela_conversao_tipos": CONVERSAO_TIPOS,
        "contagens": {nome: _contagens(regs) for nome, regs in splits.items()},
        "estratos_ausentes": {
            nome: sorted(tipos - {r.hallucination_type for r in regs})
            for nome, regs in splits.items()
        },
        "arquivos": arquivos,
    }
    (destino / "manifest.json").write_text(
        json.dumps(manifesto, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifesto
