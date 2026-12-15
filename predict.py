
from pathlib import Path

import joblib
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "crop_prediction_model.pkl"


def predict_crop():

    # Load trained model package
    package = joblib.load(MODEL_PATH)

    model = package["model"]
    label_encoder = package["label_encoder"]
    features = package["features"]

    print("\n===== CROP RECOMMENDATION SYSTEM =====")

    # Collect input values
    values = []

    for feature in features:
        value = float(input(f"Enter {feature}: "))
        values.append(value)

    # Prepare input in the same feature order
    input_data = pd.DataFrame(
        [values],
        columns=features
    )

    # Predict crop
    prediction = model.predict(input_data)

    crop_name = label_encoder.inverse_transform(prediction)

    print("\n================================")
    print("Recommended Crop:", crop_name[0])
    print("================================")


if __name__ == "__main__":
    predict_crop()
