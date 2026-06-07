import pandas as pd


class FeatureEngineeringError(Exception):
    """
    Raised when feature engineering fails.
    """
    pass


class FeatureEngineer:
    """
    Creates derived features from raw housing data.
    """

    def transform(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        try:

            engineered_df = df.copy()

            # Total Area
            engineered_df["TotalArea"] = (
                engineered_df["TotalBsmtSF"]
                + engineered_df["1stFlrSF"]
                + engineered_df["2ndFlrSF"]
            )

            # Total Bathrooms
            engineered_df["TotalBathrooms"] = (
                engineered_df["FullBath"]
                + (0.5 * engineered_df["HalfBath"])
                + engineered_df["BsmtFullBath"]
                + (0.5 * engineered_df["BsmtHalfBath"])
            )

            # House Age
            engineered_df["HouseAge"] = (
                engineered_df["YrSold"]
                - engineered_df["YearBuilt"]
            )

            # Remodel Age
            engineered_df["RemodelAge"] = (
                engineered_df["YrSold"]
                - engineered_df["YearRemodAdd"]
            )

            # Total Porch Area
            engineered_df["TotalPorchArea"] = (
                engineered_df["OpenPorchSF"]
                + engineered_df["3SsnPorch"]
                + engineered_df["EnclosedPorch"]
                + engineered_df["ScreenPorch"]
            )

            # Total Rooms
            engineered_df["TotalRooms"] = (
                engineered_df["TotRmsAbvGrd"]
                + engineered_df["BedroomAbvGr"]
            )

            # Has Garage
            engineered_df["HasGarage"] = (
                engineered_df["GarageArea"] > 0
            ).astype(int)

            # Has Basement
            engineered_df["HasBasement"] = (
                engineered_df["TotalBsmtSF"] > 0
            ).astype(int)

            # House Quality
            engineered_df["HouseQuality"] = (
                engineered_df["OverallQual"]
                * engineered_df["OverallCond"]
            )

            # Total Outside Area
            engineered_df["TotalOutsideArea"] = (
                engineered_df["WoodDeckSF"]
                + engineered_df["OpenPorchSF"]
                + engineered_df["ScreenPorch"]
            )

            return engineered_df

        except Exception as e:
            raise FeatureEngineeringError(
                f"Feature engineering failed: {e}"
            ) from e