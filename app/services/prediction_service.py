import json
from pathlib import Path
import joblib

from app.preprocessing.cleaning import DataCleaner
from app.preprocessing.encoding import CategoricalEncoder
from app.preprocessing.feature_engineering import FeatureEngineer
from app.preprocessing.outliers import OutlierProcessor

class PredictionError(Exception):
    """Prediction errors."""
    pass


class PredictionService:

    def __init__(self):
        self.cleaner = DataCleaner.load()

        self.encoder = CategoricalEncoder.load()

        self.outlier_processor = OutlierProcessor.load()

        self.scaler = joblib.load(
            "app/models/preprocessing_stage/scaler.joblib"
        )

        self.model = joblib.load(
            "app/models/LinearRegression.joblib"
        )
        
        self.inputs = self.model.feature_names_in_

        self.feature_engineer = FeatureEngineer()

    def _load_model(self):

        try:

            root_path = Path(__file__).resolve().parents[1]

            best_model_path = (
                root_path /
                "models" /
                "best_model.json"
            )

            with open(best_model_path, "r") as file:
                model_info = json.load(file)

            model_name = model_info["model_name"]

            model_path = (
                root_path /
                "models" /
                f"{model_name}.joblib"
            )

            return joblib.load(model_path)

        except Exception as e:
            raise PredictionError(
                f"Failed to load model: {e}"
            ) from e

    def predict(self, dataframe):
        try:

             dataframe = self.cleaner.transform(
                 dataframe
             )
             
             dataframe = (
                 self.outlier_processor
                 .transform(dataframe)
             )
             
             dataframe = (
                 self.scaler
                 .transform(dataframe)
             )


             prediction = self.model.predict(
                 dataframe
             )
             prediction = (
                self.outlier_processor
                .inverse_log_transform(
                    prediction
                )
            )
             
             print(self.inputs)
             
             return prediction

        except Exception as e:
            raise PredictionError(
            f"Prediction failed: {e}"
            ) from e