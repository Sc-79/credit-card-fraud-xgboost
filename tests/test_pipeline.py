from pathlib import Path
import joblib
import pandas as pd
import yaml


def test_model_and_sample_prediction():
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    model_path = Path(config["model"]["save_path"])
    sample_path = Path(config["model"]["sample_data_path"])

    assert model_path.exists(), "Run 'python -m src.train' first!"
    assert sample_path.exists(), "Sample data not found!"

    model = joblib.load(model_path)
    df = pd.read_csv(sample_path).drop(columns=["Actual_Class"])
    preds = model.predict(df)
    assert len(preds) == len(df)