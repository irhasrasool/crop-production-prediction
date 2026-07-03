"""
train.py - Predicts crop production (tonnes) from area, rainfall, cost,
crop type, season, state and year.

Usage:
    python src/train.py
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "data/crop_production.csv"
TARGET = "Production_Tonnes"
CATEGORICAL = ["State", "Crop", "Season"]
NUMERIC = ["Year", "Area_Hectares", "Rainfall_mm", "Cost_Per_Hectare_INR"]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df


def build_pipeline():
    preprocessor = ColumnTransformer(transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    model = RandomForestRegressor(
        n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
    )
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    return pipe


def main():
    df = load_data()
    X = df[CATEGORICAL + NUMERIC]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    metrics = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4)}
    print("Test set performance:", metrics)

    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Actual vs predicted plot
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, preds, alpha=0.4, s=15)
    lims = [0, max(y_test.max(), preds.max())]
    plt.plot(lims, lims, "r--", linewidth=1)
    plt.xlabel("Actual Production (Tonnes)")
    plt.ylabel("Predicted Production (Tonnes)")
    plt.title("Actual vs Predicted Crop Production")
    plt.tight_layout()
    plt.savefig("outputs/actual_vs_predicted.png", dpi=150)
    plt.close()

    # Feature importance plot
    ohe = pipe.named_steps["preprocess"].named_transformers_["cat"]
    cat_feature_names = list(ohe.get_feature_names_out(CATEGORICAL))
    feature_names = cat_feature_names + NUMERIC
    importances = pipe.named_steps["model"].feature_importances_
    top_idx = np.argsort(importances)[-15:]
    plt.figure(figsize=(8, 6))
    plt.barh([feature_names[i] for i in top_idx], importances[top_idx])
    plt.xlabel("Importance")
    plt.title("Top 15 Feature Importances")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.close()

    joblib.dump(pipe, "outputs/model.joblib", compress=3)
    print("Saved model, metrics, and plots to outputs/")


if __name__ == "__main__":
    main()
