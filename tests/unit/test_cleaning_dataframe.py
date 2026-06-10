import os
import pytest
import pandas as pd

from app.preprocessing.cleaning import (
DataCleaner,
CleaningError
)

class TestCleaning:
    def test_fit_learns_numeric_rules(self):

        df = pd.DataFrame({
            "age": [10, 20, None]
        })

        cleaner = DataCleaner()

        cleaner.fit(df)

        assert cleaner.is_fitted is True
        assert cleaner.numeric_fill_values["age"] == 15

    def test_fit_learns_categorical_rules(self):

        df = pd.DataFrame({
            "city": ["A", None, "B"]
        })

        cleaner = DataCleaner()

        cleaner.fit(df)

        assert (
            cleaner.categorical_fill_values["city"]
            == "UnKnown"
        )

    def test_transform_without_fit(self):

        df = pd.DataFrame({
            "age": [10, 20, 30]
        })

        cleaner = DataCleaner()

        with pytest.raises(CleaningError):
            cleaner.transform(df)

    def test_transform_fills_missing_numeric_values(self):

        df = pd.DataFrame({
            "age": [10, None, 30]
        })

        cleaner = DataCleaner()

        result = cleaner.fit_transform(df)

        assert result["age"].isnull().sum() == 0
        assert result["age"][1] == 20

    def test_transform_fills_missing_categorical_values(self):

        df = pd.DataFrame({
            "city": ["A", None, "B"]
        })

        cleaner = DataCleaner()

        result = cleaner.fit_transform(df)

        assert result["city"].isnull().sum() == 0
        assert result["city"][1] == "UnKnown"

    def test_transform_removes_duplicate_rows(self):

        df = pd.DataFrame({
            "a": [1, 1],
            "b": [2, 2]
        })

        cleaner = DataCleaner()

        result = cleaner.fit_transform(df)

        assert len(result) == 1

    def test_fit_transform_success(self):

        df = pd.DataFrame({
            "age": [10, None, 30]
        })

        cleaner = DataCleaner()

        result = cleaner.fit_transform(df)

        assert result.isnull().sum().sum() == 0

    def test_fit_transform_empty_dataframe(self):

        cleaner = DataCleaner()

        with pytest.raises(CleaningError):
            cleaner.fit_transform(
                pd.DataFrame()
            )

    def test_report_before_fit(self):

        cleaner = DataCleaner()

        with pytest.raises(CleaningError):
            cleaner.get_cleaning_report()

    def test_report_generation(self):

        df = pd.DataFrame({
            "age": [10, None, 30],
            "city": ["A", None, "B"]
        })

        cleaner = DataCleaner()

        cleaner.fit(df)

        report = cleaner.get_cleaning_report()

        assert report["numeric_rules"] == 1
        assert report["categorical_rules"] == 1

        assert (
            report["missing_values_before"]["age"]
            == 1
        )

        assert (
            report["missing_values_before"]["city"]
            == 1
        )

    def test_save_before_fit(self):

        cleaner = DataCleaner()

        with pytest.raises(CleaningError):
            cleaner.save()

    def test_save_and_load_cleaner(self):

        df = pd.DataFrame({
            "age": [10, None, 30]
        })

        cleaner = DataCleaner()

        cleaner.fit(df)

        cleaner.save()

        assert os.path.exists(
            cleaner.MODEL_PATH
        )

        loaded_cleaner = DataCleaner.load()

        assert loaded_cleaner.is_fitted is True

        assert (
            loaded_cleaner.numeric_fill_values["age"]
            == 20
        )
