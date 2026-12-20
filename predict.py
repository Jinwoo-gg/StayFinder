
import joblib
import pandas as pd

from pathlib import Path

# Find the saved model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "rent_model.pkl"

# Load the trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "rent_model.pkl not found inside the models folder!"
    )

model = joblib.load(MODEL_PATH)


def predict_rent(property_data):

    # Features expected by our trained model
    required_features = [
        "BHK",
        "Size",
        "Bathroom",
        "City",
        "Furnishing Status",
        "Area Type",
        "Tenant Preferred"
    ]

    # Check that all required inputs exist
    for feature in required_features:
        if feature not in property_data:
            raise ValueError(
                f"Missing property information: {feature}"
            )

    # Convert user input into a DataFrame
    input_data = pd.DataFrame(
        [property_data],
        columns=required_features
    )

    # Predict rent
    predicted_rent = model.predict(input_data)[0]

    return round(float(predicted_rent))
