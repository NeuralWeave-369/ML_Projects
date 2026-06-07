
class FeaturesError(Exception):
    """Custom exception class for feature selection errors."""
    pass


class FeatureSelection:
    """Custom exception class for feature selection errors."""
    @staticmethod
    def select_all(df):
        return df.copy()
    
    def selecte_manual():
       SELECTED_FEATURES = [
        "SalePrice",
        "OverallQual",
        "TotalArea",
        "GarageCars",
        "TotalBathrooms",
        "HouseQuality",
        "YearBuilt",
        "Fireplaces",
        "LotFrontage",
        "MasVnrArea"
]
       
       return SELECTED_FEATURES