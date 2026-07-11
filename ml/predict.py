# This file loads saved model and makes predictions on new input data

import pickle
import numpy as np
import pandas as pd
from dotenv import load_dotenv
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.logger import get_logger

load_dotenv()

logger = get_logger(__name__)


def load_artifacts():
    try:
        # Use environment variable if available, otherwise default path
        model_path = os.getenv("MODEL_PATH", "./ml/model.pkl")

        with open(model_path, "rb") as f:
            model = pickle.load(f)
        logger.info(f"Model loaded successfully from {model_path}")

        with open("./ml/scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        logger.info("Scaler loaded successfully")

        with open("./ml/selector.pkl", "rb") as f:
            selector = pickle.load(f)
        logger.info("Selector loaded successfully")

        with open("./ml/selected_features.pkl", "rb") as f:
            selected_features = pickle.load(f)
        logger.info("Selected features loaded successfully")

        return model, scaler, selector, selected_features

    except Exception as e:
        logger.error(f"Failed to load artifacts: {e}")
        raise


def predict(input_data: dict):
    try:
        model, scaler, selector, selected_features = load_artifacts()

        df = pd.DataFrame([input_data])

        df_scaled = scaler.transform(df)
        logger.info("Input data scaled successfully")

        df_selected = selector.transform(df_scaled)
        logger.info("Feature selection applied successfully")

        prediction = model.predict(df_selected)[0]
        probability = model.predict_proba(df_selected)[0][1]

        result = {
            "prediction": int(prediction),
            "probability": round(float(probability), 4),
            "message": "Will Purchase" if prediction == 1 else "Will Not Purchase"
        }

        logger.info(
            f"Prediction: {result['message']} - Probability: {result['probability']}"
        )

        return result

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise


if __name__ == "__main__":
    sample_input = {
        "Administrative": 0,
        "Administrative_Duration": 0.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 1,
        "ProductRelated_Duration": 0.0,
        "BounceRates": 0.2,
        "ExitRates": 0.2,
        "PageValues": 0.0,
        "SpecialDay": 0.0,
        "Month": 2,
        "OperatingSystems": 1,
        "Browser": 1,
        "Region": 1,
        "TrafficType": 1,
        "VisitorType": 2,
        "Weekend": 0
    }

    result = predict(sample_input)
    print(result)