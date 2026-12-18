import mlflow
import pandas as pd

mlflow.set_tracking_uri("http://localhost:5000")

exp = mlflow.get_experiment_by_name(
    "E07_021_33QAqwen3_4b_Reajuste"
)

runs = mlflow.search_runs(
    experiment_ids=[exp.experiment_id],
    output_format="pandas"
)

runs.to_csv("Métricas_E07_021_33QAqwen3_4b_Reavaliação.csv", index=False, encoding="utf-8-sig")

print(f"{len(runs)} runs exportadas")