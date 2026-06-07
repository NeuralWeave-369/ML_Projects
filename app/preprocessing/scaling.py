import os
import joblib
import pandas as pd

from sklearn.preprocessing import StandardScaler


class ScalerError(Exception):
    """Error handling for feature scaling."""
    pass


class FeatureScaling:

    MODEL_PATH = (
        "app/models/preprocessing_stage/scaler.joblib"
    )

    def __init__(self):

        self.scaler = StandardScaler()

        self.columns = None

        self.is_fitted = False

    def fit(
        self,
        X_train: pd.DataFrame
    ):

        """
        Learn mean and standard deviation
        from training data.
        """

        try:

            self.columns = (
                X_train.columns
                .tolist()
            )

            self.scaler.fit(X_train)

            self.is_fitted = True

            return self

        except Exception as e:

            raise ScalerError(
                f"Failed to fit scaler: {e}"
            ) from e

    def transform(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:

        """
        Scale features using learned
        training statistics.
        """

        if not self.is_fitted:

            raise ScalerError(
                "Scaler must be fitted before transform()."
            )

        try:

            scaled_data = self.scaler.transform(X)

            scaled_df = pd.DataFrame(
                scaled_data,
                columns=self.columns,
                index=X.index
            )

            return scaled_df

        except Exception as e:

            raise ScalerError(
                f"Failed to transform data: {e}"
            ) from e

    def fit_transform(
        self,
        X: pd.DataFrame
    ):

        return (
            self.fit(X)
            .transform(X)
        )

    def save(self):

        if not self.is_fitted:

            raise ScalerError(
                "Cannot save an unfitted scaler."
            )

        try:

            os.makedirs(
                os.path.dirname(
                    self.MODEL_PATH
                ),
                exist_ok=True
            )

            joblib.dump(
                self,
                self.MODEL_PATH
            )

        except Exception as e:

            raise ScalerError(
                f"Failed to save scaler: {e}"
            ) from e

    @classmethod
    def load(cls):

        try:

            return joblib.load(
                cls.MODEL_PATH
            )

        except Exception as e:

            raise ScalerError(
                f"Failed to load scaler: {e}"
            ) from e