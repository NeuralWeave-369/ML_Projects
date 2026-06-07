import os
import joblib as jlb

class training_Error(Exception):
    """ Custom exception class for training errors. """
    pass

class model_training:    
    def train(self,model,X_train,y_train,save_model:bool = True):
        try:
            model.fit(X_train,y_train)
            
            if save_model:
                
                os.makedirs("app/models",exist_ok=True)
                
                model_name = (model.__class__.__name__)
                
                model_path = (f"app/models/{model_name}.joblib")
                
                jlb.dump(model,model_path)
                
                return model 
        except Exception as e:
            raise training_Error(
                f"Failed to train model: {e}"
            ) from e 
        
                
        