from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)


class EvaluationError(Exception):
    """
    Raised when model evaluation fails.
    """
    pass


class ModelEvaluator:

    def evaluate(
        self,
        model,
        y_true,
        y_pred,
    ) -> dict:

        try:

            return {
                "model_name": model.__class__.__name__,
                "MAE": round(
                    mean_absolute_error(
                        y_true,
                        y_pred,
                    ),
                    4,
                ),
                "MSE": round(
                    mean_squared_error(
                        y_true,
                        y_pred,
                    ),
                    4,
                ),
                "RMSE": round(
                    root_mean_squared_error(
                        y_true,
                        y_pred,
                    ),
                    4,
                ),
                "R2": round(
                    r2_score(
                        y_true,
                        y_pred,
                    ),
                    4,
                ),
            }

        except Exception as e:
            raise EvaluationError(
                f"Model evaluation failed: {e}"
            ) from e