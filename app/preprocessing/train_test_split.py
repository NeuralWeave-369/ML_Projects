from sklearn.model_selection import train_test_split
import pandas as pd

class Data_spliterError(Exception):
    """ Error class for model selection"""
    pass

class  DataSpliter:
    def __init__(
        self,
        target_column:str = "SalePrice",
        test_size:float = 0.2,
        random_state:int = 42
    ):
        
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
    def split(self,df:pd.DataFrame):
        #validation
        
        try:
            if df.empty:
                raise Data_spliterError("DataFramer is Empty")
            
            if self.target_column not in df.columns:
                raise Data_spliterError(f"Target column {self.target_column} not found in DataFrame")
            
            X = df.drop(columns=[self.target_column])
            
            y = df[self.target_column]
            
            return train_test_split(X,y,test_size=self.test_size,random_state=self.random_state)
        except Exception as e:
            raise Data_spliterError(
                f"Failed to split data: {e}"
            )
        