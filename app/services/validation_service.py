from sklearn.model_selection import cross_val_score
import numpy as np

class validationError(Exception):
    """Custom exception class for validation errors."""
    pass

class validation_service:
    def cross_validation(self,model,X,y,cv:int = 5,scoring:str = "r2"):
        try:
            scores = cross_val_score(model,X,y,cv=cv,scoring=scoring)
            return {
                "cv_mean":float(np.mean(scores)),
                "cv_std":float(np.std(scores)),
                "cv_scores":list(scores),
                "cv_folds":cv,
                "scoring":scoring
                
                
            }
        except Exception as e:
            raise validationError(
                f"Failed to perform cross-validation: {e}"
            ) from e