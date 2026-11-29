"""Stage 4: drift (PSI), MAE per chamber, retrain v2, promotion decision, findings.yaml.

Run from the repo root:  PYTHONPATH=src python -m mp297.stage4
"""
from pathlib import Path
import shutil
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from mp297.clean import clean_data
from mp297.monitor import last_fraction_by_date, mae_by_group, psi_table
from mp297.train import build_preprocessor

FINDINGS = Path("reports/findings.yaml")
V1_PATH = Path("models/model.joblib")
V2_PATH = Path("models/model_v2.joblib")


def monitoring_block(m: dict) -> str:
    def f(v):
        return "null" if v is None else (f'"{v}"' if isinstance(v, str) else repr(v))
    lines = ["monitoring:", "  psi:                     # cleaned train.csv vs later.csv, 10 bins"]
    lines += [f"    {k}: {v}" for k, v in m["psi"].items()]
    lines += [f"  most_drifted_feature: {m['most_drifted_feature']}", "  mae_by_group:            # v1 on later.csv, per value of chamber"]
    lines += [f"    '{k}': {v}" for k, v in m["mae_by_group"].items()]
    lines += [
        f"  worst_served_group: '{m['worst_served_group']}'",
        f"  mae_v1_on_check: {m['mae_v1_on_check']}    # v1 on the last 30% of later.csv (by date)",
        f"  mae_v2_on_check: {m['mae_v2_on_check']}    # v2 on the same rows",
        f"  decision: {m['decision']}           # promote or keep",
        "",
    ]
    return "\n".join(lines)


def write_findings(m: dict) -> None:
    text = FINDINGS.read_text(encoding="utf-8")
    head = text[: text.index("\nmonitoring:") + 1]  # monitoring is the last section
    new = head + monitoring_block(m)
    yaml.safe_load(new)  # fail loudly if the YAML is broken
    FINDINGS.write_text(new, encoding="utf-8")


def main() -> None:
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    d, t = params["data"], params["training"]
    nums, cats, target = d["num_features"], d["cat_features"], d["target"]
    cols = nums + cats

    train = clean_data(pd.read_csv(d["raw_train"]), is_train=True, params=params)
    # later.csv is clean: is_train=False so real values >= 30 are never divided by 10
    later = clean_data(pd.read_csv(d["raw_later"]), is_train=False, params=params)

    # 1. PSI (cleaned train vs later)
    psi = psi_table(train, later, nums, bins=10)
    most_drifted = max(psi, key=psi.get)

    # 2. v1 MAE per chamber on all of later.csv
    v1 = joblib.load(V1_PATH)
    mae_group = mae_by_group(later[target], v1.predict(later[cols]), later["chamber"])
    worst = max(mae_group, key=mae_group.get)

    # 3. Retrain v2 on train + first 70% of later; check set = last 30% by date
    later_fit, check = last_fraction_by_date(later, 0.3)
    combo = pd.concat([train[cols + [target]], later_fit[cols + [target]]], ignore_index=True)
    X_tr, X_val, y_tr, y_val = train_test_split(
        combo[cols], combo[target], test_size=t["test_size"], random_state=t["random_state"])

    candidates = {
        "ridge_alpha_1": Ridge(alpha=1.0),
        "rf_200_depth10": RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42),
        "gbr_100_lr01": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
        "gbr_200_lr005": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42),
    }
    mlflow.set_tracking_uri(t["mlflow_tracking_uri"])
    mlflow.set_experiment(t["experiment_name"])
    best = (float("inf"), None, None, None)
    for name, est in candidates.items():
        with mlflow.start_run(run_name=f"v2_{name}") as run:
            pipe = Pipeline([("prep", build_preprocessor(nums, cats)), ("model", est)]).fit(X_tr, y_tr)
            mae = float(mean_absolute_error(y_val, pipe.predict(X_val)))
            mlflow.log_param("stage", "v2_retrain")
            mlflow.log_param("model_type", name)
            mlflow.log_metric("val_mae", mae)
            info = mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")
            print(f"v2 {name}: val_mae={mae:.4f}")
            if mae < best[0]:
                best = (mae, pipe, info.model_uri, run.info.run_id)
    _, v2, v2_uri, v2_run = best

    # 4. Compare v1 vs v2 on the held-back check rows
    mae_v1 = round(float(mean_absolute_error(check[target], v1.predict(check[cols]))), 4)
    mae_v2 = round(float(mean_absolute_error(check[target], v2.predict(check[cols]))), 4)
    decision = "promote" if mae_v2 < mae_v1 else "keep"

    # 5. Register v2; move @champion only when promoted
    mv = mlflow.register_model(model_uri=v2_uri, name=t["registered_model_name"])
    joblib.dump(v2, V2_PATH)
    if decision == "promote":
        MlflowClient().set_registered_model_alias(t["registered_model_name"], "champion", str(mv.version))
        shutil.copy(V1_PATH, "models/model_v1_backup.joblib")  # local backup, do not commit
        shutil.copy(V2_PATH, V1_PATH)  # service loads models/model.joblib

    m = {"psi": psi, "most_drifted_feature": most_drifted, "mae_by_group": mae_group,
         "worst_served_group": worst, "mae_v1_on_check": mae_v1, "mae_v2_on_check": mae_v2,
         "decision": decision}
    write_findings(m)
    print(f"\nPSI: {psi}\nmost drifted: {most_drifted}\nMAE by chamber: {mae_group}")
    print(f"check rows: {len(check)}  v1={mae_v1}  v2={mae_v2}  -> {decision}")
    print(f"v2 registered as version {mv.version} (run {v2_run})")


if __name__ == "__main__":
    main()
