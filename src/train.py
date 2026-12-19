import logging
from pathlib import Path
import joblib
import yaml
from sklearn.compose import ColumnTransformer
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier
from src.data_loader import load_and_split_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def train():
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    X_train, X_test, y_train, y_test = load_and_split_data(config)

    # Calculate class imbalance weight (Normal / Fraud)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count
    logging.info(f"Class imbalance ratio (scale_pos_weight): {scale_pos_weight:.2f}")

    # Scale only Time and Amount using RobustScaler (resistant to outliers)
    preprocessor = ColumnTransformer(
        transformers=[
            ("robust_scaler", RobustScaler(), ["Time", "Amount"]),
        ],
        remainder="passthrough",
    )

    model_cfg = config["model"]
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            XGBClassifier(
                n_estimators=model_cfg["n_estimators"],
                max_depth=model_cfg["max_depth"],
                learning_rate=model_cfg["learning_rate"],
                scale_pos_weight=scale_pos_weight,
                random_state=config["data"]["random_state"],
                eval_metric="aucpr",
                n_jobs=-1,
            ),
        ),
    ])

    logging.info("Training XGBoost Fraud Detection pipeline...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    logging.info(f"ROC-AUC Score: {roc_auc:.4f}")
    logging.info(f"PR-AUC Score:  {pr_auc:.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=["Normal", "Fraud"]))

    save_path = Path(model_cfg["save_path"])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, save_path)
    logging.info(f"Model saved to {save_path}")

    # Save a small sample (normal + fraud rows) for frontend testing
    sample_df = X_test.copy()
    sample_df["Actual_Class"] = y_test.values
    sample_fraud = sample_df[sample_df["Actual_Class"] == 1].head(5)
    sample_normal = sample_df[sample_df["Actual_Class"] == 0].head(5)
    pd_sample = pd.concat([sample_fraud, sample_normal])
    pd_sample.to_csv(model_cfg["sample_data_path"], index=False)
    logging.info(f"Saved sample test cases to {model_cfg['sample_data_path']}")


if __name__ == "__main__":
    train()