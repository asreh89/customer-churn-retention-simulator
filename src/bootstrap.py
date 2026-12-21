"""Automatically prepare resources for dashboard deployment."""

import shutil
import subprocess
import sys

from urllib.request import urlopen

from src.data_prep import PROJECT_ROOT, load_config
from src.features import load_processed_data
from src.train import train_lightgbm, save_model


DATASET_URL = (
    "https://raw.githubusercontent.com/"
    "IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def ensure_demo_assets():
    """Download data and train the selected model if required."""

    config = load_config()

    raw_path = PROJECT_ROOT / config["data"]["raw_path"]

    processed_dir = (
        PROJECT_ROOT / config["data"]["processed_dir"]
    )

    model_name = config["final_model"]["name"]

    model_path = (
        PROJECT_ROOT
        / config["model"]["output_dir"]
        / f"{model_name}.joblib"
    )

    required_datasets = [
        processed_dir / "train.csv",
        processed_dir / "validation.csv",
        processed_dir / "test.csv"
    ]

    data_regenerated = False

    # Download the dataset if missing
    if not raw_path.exists():

        print("Downloading IBM Telco dataset...")

        raw_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = raw_path.with_suffix(".tmp")

        with urlopen(DATASET_URL, timeout=60) as response:
            with temporary_path.open("wb") as file:
                shutil.copyfileobj(response, file)

        temporary_path.replace(raw_path)

        print("Dataset downloaded successfully.")

    # Generate processed datasets if required
    if not all(path.exists() for path in required_datasets):

        print("Preparing customer datasets...")

        subprocess.run(
            [sys.executable, "-m", "src.data_prep"],
            cwd=PROJECT_ROOT,
            check=True
        )

        data_regenerated = True

    # Train the selected model if required
    if not model_path.exists() or data_regenerated:

        if model_name != "lightgbm":
            raise ValueError(
                "Deployment currently supports LightGBM."
            )

        print("Training the deployment model...")

        X_train, y_train = load_processed_data(
            config,
            "train"
        )

        model = train_lightgbm(
            X_train,
            y_train,
            config
        )

        save_model(
            model,
            model_name,
            config
        )

    print("All dashboard resources are ready.")


if __name__ == "__main__":
    ensure_demo_assets()