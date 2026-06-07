from fastapi import FastAPI
app = FastAPI(
    title="House Price Prediction API",
    description="Predict house prices using Ridge Regression",
    version="1.0.0"
)
from app.routes.prediction import router as prediction_router
from app.routes.healthy import router as health_router
@app.get("/home")
def home():
    return {"message":"Hello world welcome to Pyhton Server"}

app.include_router(prefix="/api/v1",router=health_router)
app.include_router(prefix="/api/v1",router=prediction_router)





