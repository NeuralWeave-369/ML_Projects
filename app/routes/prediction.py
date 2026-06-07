from fastapi import APIRouter
import pandas as pd

from app.schemas.house_price_prediction import (
    HousePricePrediction
)

from app.services.prediction_service import (
    PredictionService
)

router = APIRouter(
    prefix="/model",
    tags=["prediction"]
)

prediction_service = PredictionService()


@router.post("/predict")
async def predict(
    house_requirements: HousePricePrediction
):
    data = house_requirements.model_dump()
    schema_names = {
       "OverallQual":data["overall_quality"],
       "TotalArea":data["total_living_area_sqft"],
       "GarageCars":data["garage_capacity"],
       "TotalBathrooms":data["total_bathrooms"],
       "HouseQuality":data["house_quality_score"],
       "YearBuilt":data["year_built"],
       "Fireplaces":data["number_of_fireplaces"],
       "LotFrontage":data["street_frontage_feet"],
       "MasVnrArea":data["masonry_veneer_area_sqft"]
    }
    

    dataframe = pd.DataFrame(
        [schema_names]
    )

    prediction = prediction_service.predict(
        dataframe
    )

    return {
        "predicted_price": f"${prediction[0]:,.2f}"
    }