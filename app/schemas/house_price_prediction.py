from pydantic import BaseModel, Field


class HousePricePrediction(BaseModel):

    overall_quality: int = Field(
        ge=1,
        le=10,
        description="Overall quality rating of the house (1-10)"
    )

    total_living_area_sqft: int = Field(
        ge=0,
        description="Total living area in square feet"
    )

    garage_capacity: int = Field(
        ge=0,
        le=10,
        description="Number of cars the garage can hold"
    )

    total_bathrooms: int = Field(
        ge=0,
        description="Total number of bathrooms"
    )

    house_quality_score: int = Field(
        ge=0,
        description="Engineered house quality score"
    )

    year_built: int = Field(
        ge=1800,
        le=2100,
        description="Year the house was built"
    )

    number_of_fireplaces: int = Field(
        ge=0,
        description="Number of fireplaces"
    )

    street_frontage_feet: int = Field(
        ge=0,
        description="Length of property frontage facing the street"
    )

    masonry_veneer_area_sqft: int = Field(
        ge=0,
        description="Masonry veneer area in square feet"
    )