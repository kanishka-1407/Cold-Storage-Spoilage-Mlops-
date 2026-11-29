"""Stage 4: predict spoilage_pct for holdout_features.csv with the current champion model."""
from pathlib import Path
import joblib
import pandas as pd
import yaml

from mp297.clean import clean_data


def main() -> None:
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    d = params["data"]
    cols = d["num_features"] + d["cat_features"]
    raw = pd.read_csv(d["holdout_features"])
    X = clean_data(raw, is_train=False, params=params)
    model = joblib.load(params["training"]["champion_model_path"])
    out = pd.DataFrame({"record_id": raw["record_id"], d["target"]: model.predict(X[cols]).round(4)})
    assert len(out) == len(raw) and out[d["target"]].notna().all()
    Path("predictions").mkdir(exist_ok=True)
    out.to_csv("predictions/holdout_predictions.csv", index=False)
    print(f"wrote predictions/holdout_predictions.csv ({len(out)} rows)")


if __name__ == "__main__":
    main()
