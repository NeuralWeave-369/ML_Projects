# House Price Prediction System

Machine Learning based house price prediction system using
Linear Regression, Ridge Regression and Lasso Regression.

## Project Information

| Field | Value |
|---------|---------|
| Author | Venkat |
| Version | 1.0.0 |
| Status | Production Ready |
| Dataset | Ames Housing Dataset |
| API Framework | FastAPI |
| ML Library | Scikit-Learn |

## Overview

This project is an end-to-end Machine Learning application that predicts residential house prices using selected housing characteristics. The system includes data preprocessing, feature engineering, model training, evaluation, model selection, and deployment through a FastAPI REST API.

The primary objective was to build a practical prediction system requiring only a small set of high-impact features rather than forcing users to provide dozens of housing attributes.

---

# Project Architecture

```text
Raw Housing Dataset
        │
        ▼
Data Cleaning
        │
        ▼
Feature Engineering
        │
        ▼
Manual Feature Selection
        │
        ▼
Train/Test Split
        │
        ▼
Outlier Processing
        │
        ▼
Feature Scaling
        │
        ▼
Model Training
 ┌───────────────┬───────────────┬───────────────┐
 │ Linear Reg.   │ Ridge Reg.    │ Lasso Reg.    │
 └───────────────┴───────────────┴───────────────┘
        │
        ▼
Model Evaluation
        │
        ▼
Best Model Selection
        │
        ▼
FastAPI Deployment
```

---

# Dataset

Dataset: Ames Housing Dataset

Target Variable:

```text
SalePrice
```

The dataset contains residential property information such as:

* House quality
* Living area
* Garage capacity
* Year built
* Bathrooms
* Frontage
* Masonry veneer area
* Fireplaces

---

# Feature Engineering

The following engineered features were created:

### Total Area

```python
TotalArea = (
    TotalBsmtSF +
    1stFlrSF +
    2ndFlrSF
)
```

### Total Bathrooms

```python
TotalBathrooms = (
    FullBath +
    0.5 * HalfBath +
    BsmtFullBath +
    0.5 * BsmtHalfBath
)
```

### House Quality

```python
HouseQuality = (
    OverallQual *
    OverallCond
)
```

Additional engineered features:

* HouseAge
* RemodelAge
* TotalPorchArea
* TotalRooms
* HasGarage
* HasBasement
* TotalOutsideArea

---

# Final Selected Features

To improve usability and reduce user input complexity, the following high-impact features were selected:

| Feature        | Description              |
| -------------- | ------------------------ |
| OverallQual    | Overall quality rating   |
| TotalArea      | Total living area        |
| GarageCars     | Garage capacity          |
| TotalBathrooms | Total bathrooms          |
| HouseQuality   | Engineered quality score |
| YearBuilt      | Construction year        |
| Fireplaces     | Number of fireplaces     |
| LotFrontage    | Street frontage          |
| MasVnrArea     | Masonry veneer area      |

Total Features Used: 9

---

# Data Preprocessing

## Data Cleaning

Handled:

* Missing values
* Invalid values
* Dataset consistency checks

---

## Outlier Treatment

Applied IQR-based outlier treatment on:

```text
LotFrontage
MasVnrArea
```

---

## Target Transformation

Applied logarithmic transformation:

```python
y = log1p(SalePrice)
```

Inverse transformation during prediction:

```python
SalePrice = expm1(prediction)
```

---

## Feature Scaling

StandardScaler was used for:

* Linear Regression
* Ridge Regression
* Lasso Regression

---

# Models Compared

### Linear Regression

Advantages:

* Simple
* Interpretable
* Fast training

---

### Ridge Regression

Advantages:

* Handles multicollinearity
* Reduces overfitting
* Stable coefficient estimation

Default:

```python
alpha = 1.0
```

---

### Lasso Regression

Advantages:

* Automatic feature selection
* Regularization

Best configuration:

```python
alpha = 0.0001
```

---

# Model Evaluation Metrics

The following metrics were used:

## R² Score

Measures explained variance.

Higher is better.

---

## MAE

Mean Absolute Error

Measures average prediction error.

Lower is better.

---

## RMSE

Root Mean Squared Error

Penalizes larger errors.

Lower is better.

---

# Results

| Model             | Test R² |
| ----------------- | ------- |
| Linear Regression | 0.887   |
| Ridge Regression  | 0.889   |
| Lasso Regression  | 0.889   |

Observations:

* Ridge achieved the best overall performance.
* Lasso required alpha tuning.
* Linear Regression performed competitively despite its simplicity.

---

# Best Model

Selected Model:

```text
Ridge Regression
```

Reason:

* Highest R² score
* Strong generalization
* Stable coefficients
* Minimal hyperparameter sensitivity

---

# API Deployment

Framework:

```text
FastAPI
```

Endpoint:

```http
POST /model/predict
```

Request Example

```json
{
  "overall_quality": 7,
  "total_living_area_sqft": 1800,
  "garage_capacity": 2,
  "total_bathrooms": 3,
  "house_quality_score": 56,
  "year_built": 2005,
  "number_of_fireplaces": 1,
  "street_frontage_feet": 80,
  "masonry_veneer_area_sqft": 120
}
```

Response Example

```json
{
  "predicted_price": 212067.83
}
```

---

# Sample Predictions

### Example 1

Input

```json
{
  "overall_quality": 8,
  "total_living_area_sqft": 2500,
  "garage_capacity": 3,
  "total_bathrooms": 4,
  "house_quality_score": 72,
  "year_built": 2015,
  "number_of_fireplaces": 2,
  "street_frontage_feet": 95,
  "masonry_veneer_area_sqft": 200
}
```

Output

```json
{
  "predicted_price": 1008626.19
}
```

---

### Example 2

Input

```json
{
  "overall_quality": 4,
  "total_living_area_sqft": 900,
  "garage_capacity": 1,
  "total_bathrooms": 1,
  "house_quality_score": 20,
  "year_built": 1960,
  "number_of_fireplaces": 0,
  "street_frontage_feet": 40,
  "masonry_veneer_area_sqft": 0
}
```

Output

```json
{
  "predicted_price": 55967.39
}
```

---

### Example 3

Input

```json
{
  "overall_quality": 6,
  "total_living_area_sqft": 1600,
  "garage_capacity": 2,
  "total_bathrooms": 2,
  "house_quality_score": 42,
  "year_built": 1998,
  "number_of_fireplaces": 1,
  "street_frontage_feet": 70,
  "masonry_veneer_area_sqft": 100
}
```

Output

```json
{
  "predicted_price": 185229.42
}
```

---

# Technologies Used

### Machine Learning

* Scikit-Learn
* NumPy
* Pandas

### Backend

* FastAPI
* Pydantic
* Uvicorn

### Model Serialization

* Joblib

### Development

* Python 3.x
* Git
* GitHub

---

# Key Learnings

This project provided hands-on experience with:

* Data preprocessing pipelines
* Feature engineering
* Feature selection
* Regularization techniques
* Ridge vs Lasso comparison
* Outlier handling
* Model evaluation
* REST API deployment
* Production-ready ML workflow

The project demonstrates the trade-off between model complexity and user experience by achieving strong predictive performance using only nine carefully selected features.
