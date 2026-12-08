import mlflow
import pandas as pd

mlflow.set_tracking_uri("http://localhost:5000")

exp = mlflow.get_experiment_by_name(
    "E07.021-33QAministral-3:8b"
)

runs = mlflow.search_runs(
    experiment_ids=[exp.experiment_id],
    output_format="pandas"
)

runs.to_csv("Métricas_E07_021_33QAministral-3_8b.csv", index=False, encoding="utf-8-sig")

print(f"{len(runs)} runs exportadas")