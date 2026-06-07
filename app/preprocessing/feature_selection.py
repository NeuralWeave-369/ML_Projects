import pandas as pd

class FeatureError(Exception):
    """
    Custom exception class for feature selection errors.
    """
    pass

class Feature_selection:
    def __init__(self,features:list[str]):
        self.features = features
        
    def transform(self,df:pd.DataFrame)->pd.DataFrame:
        
        try:
            missing_features = [
                feature
                for feature in self.features
                if feature not in df.columns
            ]
            
            if missing_features:
                raise FeatureError(
                    f"Missing features: {', '.join(missing_features)}"
                )
                
            return df[self.features]
        except Exception as e:
            raise FeatureError(
                f"Failed to transform data: {e}"
            )