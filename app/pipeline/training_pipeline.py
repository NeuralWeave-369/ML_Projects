from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

from app.preprocessing.cleaning import DataCleaner
from app.preprocessing.feature_engineering import FeatureEngineer
from app.preprocessing.feature_selection import Feature_selection
from app.preprocessing.train_test_split import  DataSpliter
from app.preprocessing.encoding import CategoricalEncoder
from app.preprocessing.outliers import OutlierProcessor
from app.preprocessing.scaling import FeatureScaling
from app.services.validation_service import validation_service


from app.services.training_service import model_training
from app.services.evaluation_service import ModelEvaluator

from app.preprocessing.features import FeatureSelection

manual_selection = FeatureSelection.selecte_manual()



#supported_features

MODEl_CONFIG = {
    "LinearRegression": {
        "model": LinearRegression(),
    },
    "Ridge": {
        "model": Ridge(),
    },
    "Lasso": {
        "model": Lasso(alpha=0.0001),
    },
    
}

class TrainingPipelineError(Exception):
    """Custom exception class for training pipeline errors."""
    pass


class TrainingPipeline:

    def __init__(self):

        self.cleaner = DataCleaner()
        self.feature_engineer = FeatureEngineer()
        self.splitter = DataSpliter()

        self.encoder = CategoricalEncoder()
        self.outlier_processor = OutlierProcessor()
        self.scaler = FeatureScaling()

        self.validator = validation_service()
        self.trainer = model_training()
        self.evaluator = ModelEvaluator()

    def run(
        self,
        df,
        model_name: str
    ):

        try:

            df = self._prepare_dataset(
                df,
                model_name
            )

            (
                X_train,
                X_test,
                y_train,
                y_test
            ) = self.splitter.split(df)

            (
                X_train,
                X_test,
                y_train
            ) = self._preprocess_training_data(
                X_train,
                X_test,
                y_train,
                model_name
            )

            model = self._get_model(
                model_name
            )

            cv_results = self._validate_model(
                model,
                X_train,
                y_train
            )

            trained_model = self._train_model(
                model,
                X_train,
                y_train
            )

            predictions = self._predict(
                trained_model,
                X_test
            )

            metrics = self._evaluate(
                trained_model,
                y_test,
                predictions
            )

            return {
                "model": trained_model,
                "metrics": metrics,
                "cv_results": cv_results
            }

        except Exception as e:

            raise TrainingPipelineError(
                f"Pipeline execution failed: {e}"
            ) from e

    # ==================================================
    # DATASET PREPARATION
    # ==================================================

    def _prepare_dataset(
        self,
        df,
        model_name
    ):

        df = self.cleaner.fit_transform(df)

        self.cleaner.save()

        df = self.feature_engineer.transform(df)
        

        selector = Feature_selection(
            features=manual_selection
        )

        df = selector.transform(df)

        return df

    # ==================================================
    # PREPROCESSING
    # ==================================================

    def _preprocess_training_data(
        self,
        X_train,
        X_test,
        y_train,
        model_name
    ):

        X_train = self.encoder.fit_transform(
            X_train
        )

        self.encoder.save()

        X_test = self.encoder.transform(
            X_test
        )


        X_train = (
            self.outlier_processor
            .fit_transform(
                X_train,
                    [
                        "LotFrontage",
                        "MasVnrArea"
                    ]
                )
            )

        self.outlier_processor.save()

        X_test = (
            self.outlier_processor
            .transform(X_test)
            )

        y_train = (
            self.outlier_processor
            .log_transform(y_train)
        )

        X_train = (
            self.scaler
            .fit_transform(X_train)
            )

        self.scaler.save()

        X_test = (
            self.scaler
            .transform(X_test)
            )

        return (
            X_train,
            X_test,
            y_train
        )

    # ==================================================
    # MODEL SELECTION
    # ==================================================

    def _get_model(
        self,
        model_name
    ):

        if model_name not in MODEl_CONFIG:

            raise TrainingPipelineError(
                f"Unsupported model: {model_name}"
            )

        return MODEl_CONFIG[
            model_name
        ]["model"]

    # ==================================================
    # CROSS VALIDATION
    # ==================================================

    def _validate_model(
        self,
        model,
        X_train,
        y_train
    ):

        return (
            self.validator
            .cross_validation(
                model=model,
                X=X_train,
                y=y_train,
                cv=5,
                scoring="r2"
            )
        )

    # ==================================================
    # TRAINING
    # ==================================================

    def _train_model(
        self,
        model,
        X_train,
        y_train
    ):

        return self.trainer.train(
            model,
            X_train,
            y_train
        )

    # ==================================================
    # PREDICTION
    # ==================================================

    def _predict(
        self,
        model,
        X_test
    ):

        predictions = model.predict(
            X_test
        )


        predictions = (
            self.outlier_processor
            .inverse_log_transform(
                predictions
                )
            )

        return predictions

    # ==================================================
    # EVALUATION
    # ==================================================

    def _evaluate(
        self,
        model,
        y_test,
        predictions
    ):

        return self.evaluator.evaluate(
            model,
            y_test,
            predictions
        )