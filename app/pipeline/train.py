import json
import os

from app.dataset_loads import DataLoader
from app.pipeline.training_pipeline import TrainingPipeline


class TrainingPipelineError(Exception):
    """Custom exception class for training pipeline errors."""
    pass


SUPPORTED_MODELS = [
    "LinearRegression",
    "Ridge",
    "Lasso"
]


def train_models():

    loader = DataLoader()

    dataset, _ = loader.load()

    pipeline = TrainingPipeline()

    all_results = []

    for model_name in SUPPORTED_MODELS:

        results = pipeline.run(
            dataset,
            model_name
        )

        all_results.append(
            {
                "model_name": model_name,
                "cv_results": results["cv_results"],
                "metrics": results["metrics"],
            }
        )

        print("\n" + "=" * 60)

        print(
            f"MODEL: {model_name}"
        )

        print(
            f"CV Mean R² : "
            f"{results['cv_results']['cv_mean']:.4f}"
        )

        print(
            f"Test R²    : "
            f"{results['metrics']['R2']:.4f}"
        )

        print(
            f"MAE        : "
            f"{results['metrics']['MAE']:.4f}"
        )

        print(
            f"RMSE       : "
            f"{results['metrics']['RMSE']:.4f}"
        )

        print("=" * 60)

    return all_results


def save_results(results):

    try:

        os.makedirs(
            "app/models/reports",
            exist_ok=True
        )

        with open(
            "app/models/reports/results.json",
            "w"
        ) as file:

            json.dump(
                results,
                file,
                indent=4
            )

        best_model = max(
            results,
            key=lambda result: (
                result["cv_results"]["cv_mean"],
                result["metrics"]["R2"]
            )
        )

        with open(
            "app/models/reports/best_model.json",
            "w"
        ) as file:

            json.dump(
                {
                    "model_name":
                        best_model["model_name"],

                    "cv_mean":
                        best_model["cv_results"]["cv_mean"],

                    "r2":
                        best_model["metrics"]["R2"],

                    "mae":
                        best_model["metrics"]["MAE"],

                    "rmse":
                        best_model["metrics"]["RMSE"],
                },
                file,
                indent=4,
            )

        print(
            "\nBest Model Selected:"
        )

        print(
            best_model["model_name"]
        )

    except Exception as e:

        raise TrainingPipelineError(
            f"Failed to save results: {e}"
        ) from e


def main():

    results = train_models()

    save_results(results)


if __name__ == "__main__":
    main()