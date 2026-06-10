import os
import joblib
import pandas as pd


class CleaningError(Exception):
    """Raised when cleaning operations fail."""
    pass


class DataCleaner:
    """
    Handles dataset cleaning and stores
    learned cleaning rules for inference.
    """

    MODEL_PATH = (
        "app/models/preprocessing_stage/cleaner.joblib"
    )

    def __init__(self):

        self.missing_values_before = None
        self.duplicated_before = None

        self.numeric_fill_values = {}
        self.categorical_fill_values = {}

        self.is_fitted = False

    def fit(self, df: pd.DataFrame):

        try:

            # ------------------
            # Dataset Analysis
            # ------------------

            self.missing_values_before = (
                df.isnull()
                .sum()
                .to_dict()
            )

            self.duplicated_before = (
                df.duplicated()
                .sum()
            )

            # ------------------
            # Learn Numeric Rules
            # ------------------

            numeric_cols = df.select_dtypes(
                include=["int64", "float64"]
            ).columns

            for col in numeric_cols:

                self.numeric_fill_values[col] = (
                    df[col].median()
                )

            # ------------------
            # Learn Categorical Rules
            # ------------------

            categorical_cols = df.select_dtypes(
                include=["object","string"]
            ).columns

            for col in categorical_cols:

                self.categorical_fill_values[col] = (
                    "UnKnown"
                )

            self.is_fitted = True

            return self

        except Exception as e:

            raise CleaningError(
                f"Failed to fit cleaner: {e}"
            ) from e

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:

        if not self.is_fitted:
            raise CleaningError(
                "DataCleaner must be fitted before transform()."
            )

        try:

            cleaned_df = df.copy()

            # ------------------
            # Apply Numeric Rules
            # ------------------

            for col, value in self.numeric_fill_values.items():

                if col in cleaned_df.columns:

                    cleaned_df[col] = (
                        cleaned_df[col]
                        .fillna(value)
                    )

            # ------------------
            # Apply Categorical Rules
            # ------------------

            for col, value in self.categorical_fill_values.items():

                if col in cleaned_df.columns:

                    cleaned_df[col] = (
                        cleaned_df[col]
                        .fillna(value)
                    )

            # ------------------
            # Remove Duplicates
            # ------------------

            cleaned_df = (
                cleaned_df
                .drop_duplicates()
            )

            return cleaned_df

        except Exception as e:

            raise CleaningError(
                f"Failed to transform dataset: {e}"
            ) from e

    def fit_transform(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        
        if df.empty:
            raise CleaningError(
                "DataFramer is Empty"
            )

        return (
            self.fit(df)
            .transform(df)
        )

    def save(self):

        if not self.is_fitted:

            raise CleaningError(
                "Cannot save an unfitted cleaner."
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

            raise CleaningError(
                f"Failed to save cleaner: {e}"
            ) from e

    @classmethod
    def load(cls):

        try:

            return joblib.load(
                cls.MODEL_PATH
            )

        except Exception as e:

            raise CleaningError(
                f"Failed to load cleaner: {e}"
            ) from e

    def get_cleaning_report(self):

        if not self.is_fitted:

            raise CleaningError(
                "Cleaner must be fitted before generating report."
            )

        return {
            "missing_values_before":
                self.missing_values_before,

            "duplicated_before":
                self.duplicated_before,

            "numeric_rules":
                len(self.numeric_fill_values),

            "categorical_rules":
                len(self.categorical_fill_values)
        }