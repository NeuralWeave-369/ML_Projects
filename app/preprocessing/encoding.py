import os
import joblib
import pandas as pd

from sklearn.preprocessing import OneHotEncoder


class EncodingError(Exception):
    """
    Raised when categorical feature encoding fails.
    """
    pass


class CategoricalEncoder:

    MODEL_PATH = (
        "app/models/preprocessing_stage/encoder.joblib"
    )

    def __init__(self):

        self.encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        self.categorical_columns = None

        self.feature_names_after_encoding = None

        self.is_fitted = False

    def fit(
        self,
        X_train: pd.DataFrame
    ):

        try:

            self.categorical_columns = (
                X_train
                .select_dtypes(include=["object","string"])
                .columns
                .tolist()
            )

            if not self.categorical_columns:

                self.feature_names_after_encoding = (
                    X_train.columns.tolist()
                )

                self.is_fitted = True

                return self

            self.encoder.fit(
                X_train[self.categorical_columns]
            )

            encoded_columns = (
                self.encoder.get_feature_names_out(
                    self.categorical_columns
                )
                .tolist()
            )

            numeric_columns = (
                X_train.drop(
                    columns=self.categorical_columns
                )
                .columns
                .tolist()
            )

            self.feature_names_after_encoding = (
                numeric_columns +
                encoded_columns
            )

            self.is_fitted = True

            return self

        except Exception as e:

            raise EncodingError(
                f"Failed to fit categorical encoder: {e}"
            ) from e

    def transform(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:

        if not self.is_fitted:

            raise EncodingError(
                "Encoder must be fitted before transform()."
            )

        try:

            if not self.categorical_columns:

                return X.copy()

            encoded_data = self.encoder.transform(
                X[self.categorical_columns]
            )

            encoded_df = pd.DataFrame(
                encoded_data,
                columns=self.encoder.get_feature_names_out(
                    self.categorical_columns
                ),
                index=X.index
            )

            X = X.drop(
                columns=self.categorical_columns
            )

            X = pd.concat(
                [X, encoded_df],
                axis=1
            )

            # -------------------------
            # Important for inference
            # -------------------------

            X = X.reindex(
                columns=self.feature_names_after_encoding,
                fill_value=0
            )

            return X

        except Exception as e:

            raise EncodingError(
                f"Failed to transform categorical features: {e}"
            ) from e

    def fit_transform(
        self,
        X_train: pd.DataFrame
    ) -> pd.DataFrame:

        return (
            self.fit(X_train)
            .transform(X_train)
        )

    def save(self):

        if not self.is_fitted:

            raise EncodingError(
                "Cannot save unfitted encoder."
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

            raise EncodingError(
                f"Failed to save encoder: {e}"
            ) from e

    @classmethod
    def load(cls):

        try:

            return joblib.load(
                cls.MODEL_PATH
            )

        except Exception as e:

            raise EncodingError(
                f"Failed to load encoder: {e}"
            ) from e