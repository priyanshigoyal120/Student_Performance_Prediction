
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

DATA_PATH = "dataset/student-mat.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "Dataset not found. Put student-mat.csv "
        "inside the dataset folder."
    )

df = pd.read_csv(DATA_PATH, sep=";")

print("\nDataset loaded successfully!")
print("Dataset Shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

# ==========================================
# 2. SELECT FEATURES
# ==========================================

features = [
    "school",
    "sex",
    "age",
    "address",
    "Medu",
    "Fedu",
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "higher",
    "internet",
    "absences",
    "health"
]

target = "G3"

X = df[features]
y = df[target]

print("\nSelected Features:")
print(X.columns.tolist())

print("\nTarget Variable:", target)

# ==========================================
# 3. IDENTIFY COLUMN TYPES
# ==========================================

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# ==========================================
# 4. DATA PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

# ==========================================
# 5. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# ==========================================
# 6. RANDOM FOREST MODEL
# ==========================================

rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    min_samples_split=4,
    random_state=42
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", rf_model)
    ]
)

# ==========================================
# 7. MODEL TRAINING
# ==========================================

print("\nTraining Machine Learning Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

# ==========================================
# 8. MODEL PREDICTION
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# 9. MODEL EVALUATION
# ==========================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")

print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.3f}")

# ==========================================
# 10. SAVE MODEL AND METRICS
# ==========================================

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/student_model.pkl")

metrics = {
    "MAE": round(float(mae), 3),
    "MSE": round(float(mse), 3),
    "RMSE": round(float(rmse), 3),
    "R2 Score": round(float(r2), 3)
}

with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# ==========================================
# 11. ACTUAL VS PREDICTED GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.7
)

plt.plot(
    [0, 20],
    [0, 20],
    linestyle="--"
)

plt.xlabel("Actual Final Grade")
plt.ylabel("Predicted Final Grade")

plt.title("Actual vs Predicted Student Performance")

plt.xlim(0, 20)
plt.ylim(0, 20)

plt.tight_layout()

plt.savefig("models/actual_vs_predicted.png")

plt.close()

# ==========================================
# 12. FEATURE IMPORTANCE
# ==========================================

trained_preprocessor = model.named_steps["preprocessor"]

feature_names = trained_preprocessor.get_feature_names_out()

importance = model.named_steps[
    "regressor"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=importance_df.head(15),
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Important Features")

plt.tight_layout()

plt.savefig("models/feature_importance.png")

plt.close()

importance_df.to_csv(
    "models/feature_importance.csv",
    index=False
)

# ==========================================
# 13. SAMPLE PREDICTION
# ==========================================

sample = X_test.iloc[[0]]

prediction = model.predict(sample)[0]

print("\nSample Student Information:")
print(sample)

print("\nPredicted Final Grade:", round(prediction, 2))
print("Actual Final Grade:", y_test.iloc[0])

print("\n====================================")
print("PROJECT TRAINING COMPLETED!")
print("Model saved in models/student_model.pkl")
print("====================================")
