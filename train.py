
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# --------------------------------
# 1. Project Configuration
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "Crop_recommendation.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "crop_prediction_model.pkl"

FEATURES = [
    "K_first",
    "P",
    "K_second",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]

TARGET = "crops"


# --------------------------------
# 2. Load and Prepare Dataset
# --------------------------------

def load_dataset():

    data = pd.read_csv(DATA_PATH)

    expected_columns = [
        "K", "P", "K.1",
        "temperature", "humidity",
        "ph", "rainfall", "crops"
    ]

    if list(data.columns) != expected_columns:
        raise ValueError(
            "Unexpected dataset columns. "
            f"Found: {list(data.columns)}"
        )

    # Rename columns without changing their order
    data.columns = FEATURES + [TARGET]

    if data.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    print("\nDataset loaded successfully!")
    print("Dataset shape:", data.shape)

    print("\nCrop distribution:")
    print(data[TARGET].value_counts())

    return data


# --------------------------------
# 3. Train Random Forest Model
# --------------------------------

def train_model(data):

    X = data[FEATURES]
    y = data[TARGET]

    # Convert crop names into numerical labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # Initialize Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    # Train model
    print("\nTraining Random Forest model...")
    model.fit(X_train, y_train)

    return model, label_encoder, X_test, y_test


# --------------------------------
# 4. Evaluate Model
# --------------------------------

def evaluate_model(model, label_encoder, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "=" * 40)
    print("MODEL EVALUATION")
    print("=" * 40)

    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=range(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            zero_division=0
        )
    )


# --------------------------------
# 5. Save Trained Model
# --------------------------------

def save_model(model, label_encoder):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_package = {
        "model": model,
        "label_encoder": label_encoder,
        "features": FEATURES
    }

    joblib.dump(model_package, MODEL_PATH)

    print("\nModel saved successfully!")
    print("Model location:", MODEL_PATH)


# --------------------------------
# 6. Main Execution
# --------------------------------

def main():

    data = load_dataset()

    model, label_encoder, X_test, y_test = train_model(data)

    evaluate_model(
        model,
        label_encoder,
        X_test,
        y_test
    )

    save_model(model, label_encoder)


if __name__ == "__main__":
    main()
