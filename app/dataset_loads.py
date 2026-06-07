import pandas as pd
from pathlib import Path


class DataLoadingError(Exception):
    """
    Raised when dataset loading fails.
    """
    pass


class DataLoader:
    """
    Handles dataset loading operations.
    """

    def __init__(
        self,
        dataset_name: str = "train.csv",
    ):
        self.dataset_name = dataset_name

        self.base_path = (
            Path(__file__)
            .resolve()
            .parents[1]
        )

        self.dataset_path = (
            self.base_path
            / "datasets"
            / self.dataset_name
        )

    def load(self):
        """
        Load dataset and create EDA copy.
        """

        try:

            if not self.dataset_path.exists():
                raise DataLoadingError(
                    f"Dataset not found: {self.dataset_path}"
                )

            dataset = pd.read_csv(
                self.dataset_path
            )

            dataset_copy = dataset.copy()

            return dataset, dataset_copy

        except Exception as e:
            raise DataLoadingError(
                f"Failed to load dataset: {e}"
            ) from e