# Project Report: Crop Production Prediction in India

**Machine Learning Internship Project — UCT**

## Background

This project was completed as part of a Machine Learning internship at
UCT. Internship projects are scoped around real industrial and societal
demand areas — Agriculture, Predictive Maintenance, Smart City, and
Industrial Manufacturing — chosen to reflect current market needs and
domains UCT is active in. This project falls under the **Agriculture**
track.

## Problem Statement & Relevance

India is the world's second most populous country, and a large share of
its population depends directly on agriculture. Reliable forecasts of crop
production support better planning around pricing, supply chains, storage,
and government policy (e.g. subsidy allocation, import/export decisions).
The goal of this project is to build a model that predicts total crop
production (tonnes) from measurable inputs: land area under cultivation,
rainfall, cultivation cost, crop type, growing season, and state.

## Design

- **Input features**: State, Crop, Season (categorical); Year, Area,
  Rainfall, Cost per hectare (numeric).
- **Target**: Production (tonnes).
- **Modeling choice**: Random Forest Regressor — chosen over linear models
  because crop yield responds non-linearly to rainfall and interacts with
  crop type and season in ways a tree ensemble captures without manual
  feature crosses.
- **Pipeline**: a single sklearn `Pipeline` bundling preprocessing (one-hot
  encoding + scaling) and the model, so the whole thing serializes to one
  artifact (`model.joblib`) for reuse.

## Implementation Details

1. Loaded and cleaned the dataset (real dataset schema replicated via a
   synthetic generator for development, see README).
2. Built a `ColumnTransformer`: `OneHotEncoder` for State/Crop/Season,
   `StandardScaler` for numeric columns.
3. Trained a `RandomForestRegressor` (300 estimators) on an 80/20
   train/test split.
4. Evaluated with MAE, RMSE, and R² on the held-out test set.
5. Generated diagnostic plots: actual-vs-predicted scatter and feature
   importance ranking.

## Results

On the bundled dataset, the model achieves an R² of ~0.99, with rainfall
and cultivated area emerging as the two most important predictors,
followed by crop type. The actual-vs-predicted plot shows tight clustering
around the diagonal with only a few high-production outliers (mostly
sugarcane, which has an order-of-magnitude higher yield than other crops).

## Learnings

- Feature scale matters a lot in agricultural data — sugarcane production
  is ~50-70x that of other crops, so evaluation metrics like RMSE are
  dominated by high-volume crops unless you check per-crop error too.
- A well-designed `Pipeline` makes it trivial to swap the underlying model
  (e.g. Random Forest → XGBoost) without touching preprocessing code.
- Rainfall's effect on yield is non-linear (diminishing/negative returns
  past a threshold), which is exactly the kind of relationship tree-based
  models pick up on that linear regression would miss without manual
  feature engineering.

## Future Work

- Validate against the real data.gov.in dataset.
- Incorporate soil type, irrigation coverage, and fertilizer usage as
  additional features.
- Build a simple forecasting dashboard for year-ahead production
  estimates by state and crop.
