import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor


# Load data
df = pd.read_csv("data/food_delivery_orders_dataset.csv")

# Keep completed orders
df = df[df["order_status"] == "Completed"].copy()

target = "actual_delivery_time_minutes"

# Remove leakage / identifiers
features_to_drop = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "driver_id",
    "order_timestamp",
    "order_date",
    "actual_delivery_time_minutes",
    "late_delivery",
    "customer_rating",
    "tip_amount",
    "cancellation_reason",
    "order_status"
]

X = df.drop(columns=features_to_drop)
y = df[target]


# Feature types
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()


# Preprocessing
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# Model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)


pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# Train
pipeline.fit(X, y)


# Get feature names after preprocessing
feature_names = pipeline.named_steps[
    "preprocessor"
].get_feature_names_out()

importances = pipeline.named_steps[
    "model"
].feature_importances_


# Create dataframe
importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})


# Sort
importance_df = importance_df.sort_values(
    "importance",
    ascending=False
)


print("\nTop 20 important features:")

print(
    importance_df.head(20).to_string(index=False)
)


# Plot
top_features = importance_df.head(15).sort_values(
    "importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["feature"],
    top_features["importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 15 Feature Importances")

plt.tight_layout()

plt.show()