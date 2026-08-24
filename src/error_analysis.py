import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("data/food_delivery_orders_dataset.csv")

df = df[df["order_status"] == "Completed"].copy()

print("Dataset shape:", df.shape)


# ==========================================
# 2. FEATURES
# ==========================================

target = "actual_delivery_time_minutes"

features = [
    "order_hour",
    "day_of_week",
    "is_weekend",
    "city",
    "delivery_area",
    "customer_age",
    "customer_type",
    "restaurant_type",
    "restaurant_primary_category",
    "restaurant_rating",
    "items_count",
    "subtotal",
    "discount_percent",
    "tax_amount",
    "service_fee",
    "delivery_fee",
    "order_total",
    "payment_method",
    "distance_km",
    "weather",
    "traffic_level",
    "delivery_partner_experience_months",
    "delivery_partner_rating",
    "restaurant_preparation_time_minutes"
]

X = df[features]
y = df[target]


# ==========================================
# 3. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ==========================================
# 4. FEATURE TYPES
# ==========================================

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()


# ==========================================
# 5. PREPROCESSING
# ==========================================

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# ==========================================
# 6. MODEL
# ==========================================

model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)


pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])


# ==========================================
# 7. TRAIN
# ==========================================

print("\nTraining final candidate model...")

pipeline.fit(X_train, y_train)

print("Training completed!")


# ==========================================
# 8. PREDICTIONS
# ==========================================

y_pred = pipeline.predict(X_test)


# ==========================================
# 9. METRICS
# ==========================================

mae = mean_absolute_error(y_test, y_pred)

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5

r2 = r2_score(y_test, y_pred)


print("\n================================")
print("MODEL RESULTS")
print("================================")

print(f"MAE:  {mae:.3f} minutes")
print(f"RMSE: {rmse:.3f} minutes")
print(f"R²:   {r2:.3f}")


# ==========================================
# 10. ERROR ANALYSIS
# ==========================================

results = X_test.copy()

results["actual"] = y_test.values
results["predicted"] = y_pred

results["error"] = (
    results["actual"] - results["predicted"]
)

results["absolute_error"] = (
    results["error"].abs()
)


# ==========================================
# 11. WORST PREDICTIONS
# ==========================================

print("\n================================")
print("TOP 20 WORST PREDICTIONS")
print("================================")

worst = results.sort_values(
    "absolute_error",
    ascending=False
).head(20)

print(
    worst[
        [
            "distance_km",
            "weather",
            "traffic_level",
            "restaurant_preparation_time_minutes",
            "order_hour",
            "actual",
            "predicted",
            "error",
            "absolute_error"
        ]
    ].to_string(index=False)
)


# ==========================================
# 12. ERROR BY WEATHER
# ==========================================

print("\n================================")
print("ERROR BY WEATHER")
print("================================")

weather_error = (
    results
    .groupby("weather")["absolute_error"]
    .mean()
    .sort_values(ascending=False)
)

print(weather_error)


# ==========================================
# 13. ERROR BY TRAFFIC
# ==========================================

print("\n================================")
print("ERROR BY TRAFFIC")
print("================================")

traffic_error = (
    results
    .groupby("traffic_level")["absolute_error"]
    .mean()
    .sort_values(ascending=False)
)

print(traffic_error)


# ==========================================
# 14. ERROR BY DISTANCE
# ==========================================

results["distance_group"] = pd.cut(
    results["distance_km"],
    bins=[0, 3, 6, 10, 100],
    labels=[
        "0-3 km",
        "3-6 km",
        "6-10 km",
        "10+ km"
    ]
)

print("\n================================")
print("ERROR BY DISTANCE")
print("================================")

distance_error = (
    results
    .groupby("distance_group", observed=True)["absolute_error"]
    .mean()
)

print(distance_error)


# ==========================================
# 15. ERROR BY RUSH HOUR
# ==========================================

results["rush_hour"] = results["order_hour"].isin(
    [12, 13, 18, 19, 20]
)

print("\n================================")
print("ERROR BY RUSH HOUR")
print("================================")

rush_error = (
    results
    .groupby("rush_hour")["absolute_error"]
    .mean()
)

print(rush_error)