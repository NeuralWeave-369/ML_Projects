import os
import joblib
import pandas as pd
import numpy as np


class OutlierError(Exception):
    """Outlier error"""
    pass


class OutlierProcessor:

    """
    Uses IQR capping for outlier handling and
    log transformation for target normalization.
    """

    MODEL_PATH = (
        "app/models/preprocessing_stage/outlier_processor.joblib"
    )

    def __init__(self):

        self.bounds = {}
        self.columns = None
        self.is_fitted = False

    def fit(
        self,
        df: pd.DataFrame,
        columns: list[str]
    ):

        """
        Learn IQR bounds from training data.
        """

        try:

            self.columns = columns

            for col in columns:

                q1 = df[col].quantile(0.25)

                q3 = df[col].quantile(0.75)

                iqr = q3 - q1

                self.bounds[col] = {
                    "lower": q1 - (1.5 * iqr),
                    "upper": q3 + (1.5 * iqr)
                }

            self.is_fitted = True

            return self

        except Exception as e:

            raise OutlierError(
                f"Failed to fit outlier processor: {e}"
            ) from e

    def transform(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:

        """
        Apply learned IQR capping.
        """

        if not self.is_fitted:

            raise OutlierError(
                "Outlier processor must be fitted before transform()."
            )

        try:

            df = X.copy()

            for col in self.columns:

                if col not in df.columns:
                    continue

                df[col] = df[col].clip(
                    lower=self.bounds[col]["lower"],
                    upper=self.bounds[col]["upper"]
                )

            return df

        except Exception as e:

            raise OutlierError(
                f"Failed to transform data: {e}"
            ) from e

    def fit_transform(
        self,
        df: pd.DataFrame,
        columns: list[str]
    ) -> pd.DataFrame:

        return self.fit(
            df,
            columns
        ).transform(df)

    @staticmethod
    def log_transform(
        y: pd.Series
    ) -> pd.Series:

        try:

            return np.log1p(y)

        except Exception as e:

            raise OutlierError(
                f"Failed to apply log transform: {e}"
            ) from e

    @staticmethod
    def inverse_log_transform(
        y: pd.Series
    ) -> pd.Series:

        try:

            return np.expm1(y)

        except Exception as e:

            raise OutlierError(
                f"Failed to apply inverse log transform: {e}"
            ) from e

    def save(self):

        if not self.is_fitted:

            raise OutlierError(
                "Cannot save an unfitted OutlierProcessor."
            )

        try:

            os.makedirs(
                os.path.dirname(self.MODEL_PATH),
                exist_ok=True
            )

            joblib.dump(
                self,
                self.MODEL_PATH
            )

        except Exception as e:

            raise OutlierError(
                f"Failed to save OutlierProcessor: {e}"
            ) from e

    @classmethod
    def load(cls):

        try:

            return joblib.load(
                cls.MODEL_PATH
            )

        except Exception as e:

            raise OutlierError(
                f"Failed to load OutlierProcessor: {e}"
            ) from e