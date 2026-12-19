import shutil
from pathlib import Path
import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split


def download_from_kaggle(dataset_handle: str, file_name: str, raw_dir: str) -> Path:
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    destination = raw_path / file_name

    if destination.exists():
        print(f"Dataset already exists locally: {destination}")
        return destination

    print(f"Downloading {dataset_handle} from Kaggle...")
    cached_path = Path(kagglehub.dataset_download(dataset_handle))
    source_file = cached_path / file_name

    if not source_file.exists():
        raise FileNotFoundError(f"{file_name} not found inside {cached_path}")

    shutil.copy(source_file, destination)
    print(f"Saved dataset to {destination}")
    return destination


def load_and_split_data(config: dict):
    data_cfg = config["data"]
    csv_path = download_from_kaggle(
        dataset_handle=data_cfg["kaggle_dataset"],
        file_name=data_cfg["file_name"],
        raw_dir=data_cfg["raw_dir"],
    )

    df = pd.read_csv(csv_path)
    target = data_cfg["target_column"]

    X = df.drop(columns=[target])
    y = df[target].astype(int)

    # Stratified split keeps the 0.17% fraud ratio identical in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
        stratify=y,
    )
    return X_train, X_test, y_train, y_test