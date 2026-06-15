import joblib
import pandas as pd
import pytest

from app.preprocessing.encoding import (
    CategoricalEncoder,
    EncodingError
)


class TestCategoricalEncoder:

    def test_fit_success(self):

        df = pd.DataFrame({
            "gender": ["M", "F", "M"],
            "age": [20, 25, 30]
        })

        encoder = CategoricalEncoder()

        result = encoder.fit(df)

        assert result is encoder
        assert encoder.is_fitted is True
        assert encoder.categorical_columns == ["gender"]

        assert "gender_F" in encoder.feature_names_after_encoding
        assert "gender_M" in encoder.feature_names_after_encoding
        assert "age" in encoder.feature_names_after_encoding

    def test_fit_with_no_categorical_columns(self):

        df = pd.DataFrame({
            "age": [20, 25],
            "salary": [1000, 2000]
        })

        encoder = CategoricalEncoder()

        encoder.fit(df)

        assert encoder.is_fitted is True
        assert encoder.categorical_columns == []
        assert encoder.feature_names_after_encoding == [
            "age",
            "salary"
        ]

    def test_transform_without_fit(self):

        df = pd.DataFrame({
            "gender": ["M"]
        })

        encoder = CategoricalEncoder()

        with pytest.raises(EncodingError) as exc:
            encoder.transform(df)

        assert "Encoder must be fitted" in str(exc.value)

    def test_transform_success(self):

        train_df = pd.DataFrame({
            "gender": ["M", "F"],
            "age": [20, 25]
        })

        test_df = pd.DataFrame({
            "gender": ["M"],
            "age": [30]
        })

        encoder = CategoricalEncoder()

        encoder.fit(train_df)

        transformed = encoder.transform(test_df)

        assert "age" in transformed.columns
        assert "gender_M" in transformed.columns
        assert "gender_F" in transformed.columns

        assert transformed.shape[0] == 1

    def test_transform_unknown_category(self):

        train_df = pd.DataFrame({
            "city": ["Delhi", "Mumbai"]
        })

        test_df = pd.DataFrame({
            "city": ["Chennai"]
        })

        encoder = CategoricalEncoder()

        encoder.fit(train_df)

        transformed = encoder.transform(test_df)

        assert transformed.shape == (1, 2)

        assert transformed.iloc[0].sum() == 0

    def test_fit_transform(self):

        df = pd.DataFrame({
            "gender": ["M", "F"],
            "age": [20, 25]
        })

        encoder = CategoricalEncoder()

        result = encoder.fit_transform(df)

        assert encoder.is_fitted is True
        assert "gender_M" in result.columns
        assert "gender_F" in result.columns

    def test_transform_no_categorical_columns(self):

        df = pd.DataFrame({
            "age": [20, 30]
        })

        encoder = CategoricalEncoder()

        encoder.fit(df)

        transformed = encoder.transform(df)

        pd.testing.assert_frame_equal(
            transformed,
            df
        )

    def test_save_unfitted_encoder(self):

        encoder = CategoricalEncoder()

        with pytest.raises(EncodingError) as exc:
            encoder.save()

        assert "Cannot save unfitted encoder" in str(exc.value)

    def test_save_success(self, tmp_path):

        df = pd.DataFrame({
            "gender": ["M", "F"]
        })

        encoder = CategoricalEncoder()

        encoder.fit(df)

        encoder.MODEL_PATH = str(
            tmp_path / "encoder.joblib"
        )

        encoder.save()

        assert (
            tmp_path / "encoder.joblib"
        ).exists()

    def test_load_success(self, tmp_path):

        df = pd.DataFrame({
            "gender": ["M", "F"]
        })

        encoder = CategoricalEncoder()

        encoder.fit(df)

        path = tmp_path / "encoder.joblib"

        joblib.dump(
            encoder,
            path
        )

        original_path = CategoricalEncoder.MODEL_PATH

        CategoricalEncoder.MODEL_PATH = str(path)

        loaded = CategoricalEncoder.load()

        assert isinstance(
            loaded,
            CategoricalEncoder
        )

        assert loaded.is_fitted is True

        CategoricalEncoder.MODEL_PATH = original_path

    def test_load_failure(self):

        original_path = CategoricalEncoder.MODEL_PATH

        CategoricalEncoder.MODEL_PATH = (
            "non_existent.joblib"
        )

        with pytest.raises(EncodingError):
            CategoricalEncoder.load()

        CategoricalEncoder.MODEL_PATH = original_path