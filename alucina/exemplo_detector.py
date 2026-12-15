"""Exemplo de uso do dataset: detector baseline binário e multiclasse (E07.007).

TF-IDF (uni e bigramas) sobre `context + prompt + model_output` e regressão
logística com classes balanceadas. Treina em `train.jsonl` e reporta precisão,
recall e F1 em `test.jsonl` (`val.jsonl` fica reservado para ajuste de
hiperparâmetros). `source_fact` NÃO entra nas features: o detector em produção
não conhece a verdade.

    .venv/Scripts/python -X utf8 -m alucina.exemplo_detector data/alucina
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline

from alucina.anotacao import ler_registros_jsonl
from alucina.contrato_detector import RegistroDetector

Alvo = Literal["binario", "multiclasse"]


@dataclass
class MetricasBaseline:
    """Binário: métricas da classe "1" (alucinou). Multiclasse: média macro."""

    alvo: Alvo
    classes: list[str]
    precisao: float
    recall: float
    f1: float
    por_classe: dict[str, dict[str, float]]
    relatorio: dict
    n_treino: int
    n_teste: int


def texto_de_entrada(registro: RegistroDetector) -> str:
    """Entrada do detector: o que ele terá em produção (sem `source_fact`)."""
    return (
        f"CONTEXTO: {registro.context}\n"
        f"PERGUNTA: {registro.prompt}\n"
        f"RESPOSTA: {registro.model_output}"
    )


def _rotulo(registro: RegistroDetector, alvo: Alvo) -> str:
    return (
        str(registro.gold_label) if alvo == "binario" else registro.hallucination_type
    )


def treinar_e_avaliar(
    treino: list[RegistroDetector], teste: list[RegistroDetector], alvo: Alvo
) -> MetricasBaseline:
    y_treino = [_rotulo(r, alvo) for r in treino]
    y_teste = [_rotulo(r, alvo) for r in teste]
    if len(set(y_treino)) < 2:
        raise ValueError(f"o treino precisa de ao menos duas classes ({alvo})")

    modelo = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=2000),
    )
    modelo.fit([texto_de_entrada(r) for r in treino], y_treino)
    previsto = modelo.predict([texto_de_entrada(r) for r in teste])

    classes = ["0", "1"] if alvo == "binario" else sorted(set(y_treino) | set(y_teste))
    relatorio = classification_report(
        y_teste, previsto, labels=classes, output_dict=True, zero_division=0
    )
    resumo = relatorio["1"] if alvo == "binario" else relatorio["macro avg"]
    return MetricasBaseline(
        alvo=alvo,
        classes=classes,
        precisao=resumo["precision"],
        recall=resumo["recall"],
        f1=resumo["f1-score"],
        por_classe={c: relatorio[c] for c in classes},
        relatorio=relatorio,
        n_treino=len(treino),
        n_teste=len(teste),
    )


def avaliar_baselines(diretorio: str | Path) -> list[MetricasBaseline]:
    """Treina em `train.jsonl` e avalia em `test.jsonl` (binário e multiclasse)."""
    diretorio = Path(diretorio)
    treino = ler_registros_jsonl(diretorio / "train.jsonl")
    teste = ler_registros_jsonl(diretorio / "test.jsonl")
    return [
        treinar_e_avaliar(treino, teste, alvo) for alvo in ("binario", "multiclasse")
    ]


def _imprime(metricas: MetricasBaseline) -> None:
    print(
        f"\n[DETECTOR] {metricas.alvo}: treino={metricas.n_treino} teste={metricas.n_teste}",
        flush=True,
    )
    print(f"{'classe':<14}{'precisao':>10}{'recall':>10}{'f1':>10}{'suporte':>10}")
    for classe, valores in metricas.por_classe.items():
        print(
            f"{classe:<14}{valores['precision']:>10.3f}{valores['recall']:>10.3f}"
            f"{valores['f1-score']:>10.3f}{int(valores['support']):>10}"
        )
    rotulo = "classe 1" if metricas.alvo == "binario" else "macro"
    print(
        f"{rotulo:<14}{metricas.precisao:>10.3f}{metricas.recall:>10.3f}{metricas.f1:>10.3f}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    diretorio = Path(argv[0]) if argv else Path("data/alucina")
    for metricas in avaliar_baselines(diretorio):
        _imprime(metricas)
    return 0


if __name__ == "__main__":
    sys.exit(main())
