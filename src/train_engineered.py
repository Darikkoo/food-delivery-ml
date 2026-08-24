import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("data/food_delivery_orders_dataset.csv")

print("Original shape:", df.shape)


# ==========================================
# 2. REMOVE CANCELLED ORDERS
# ==========================================

df = df[df["order_status"] == "Completed"].copy()

print("After removing cancelled orders:", df.shape)


# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

df["order_timestamp"] = pd.to_datetime(df["order_timestamp"])

# Rush hour
df["is_rush_hour"] = df["order_hour"].isin(
    [12, 13, 18, 19, 20, 21]
).astype(int)

# Distance / estimated time
df["distance_per_estimated_minute"] = (
    df["distance_km"] /
    df["estimated_delivery_time_minutes"].replace(0, 1)
)

# Preparation / estimated time
df["preparation_ratio"] = (
    df["restaurant_preparation_time_minutes"] /
    df["estimated_delivery_time_minutes"].replace(0, 1)
)

# Estimated time minus preparation time
df["estimated_minus_preparation"] = (
    df["estimated_delivery_time_minutes"]
    - df["restaurant_preparation_time_minutes"]
)

# Order value per item
df["order_value_per_item"] = (
    df["order_total"] /
    df["items_count"].replace(0, 1)
)

# Weekend + rush hour
df["weekend_rush"] = (
    df["is_weekend"] *
    df["is_rush_hour"]
)

# Long distance
df["long_distance"] = (
    df["distance_km"] > df["distance_km"].median()
).astype(int)


# ==========================================
# 4. TARGET
# ==========================================

target = "actual_delivery_time_minutes"

y = df[target]


# ==========================================
# 5. FEATURES
# ==========================================

features = [
    "order_hour",
    "day_of_week",
    "is_weekend",
    "is_rush_hour",
    "weekend_rush",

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
    "order_value_per_item",

    "payment_method",

    "distance_km",
    "long_distance",
    "distance_per_estimated_minute",

    "weather",
    "traffic_level",

    "delivery_partner_experience_months",
    "delivery_partner_rating",

    "restaurant_preparation_time_minutes",

    "estimated_delivery_time_minutes",
    "preparation_ratio",
    "estimated_minus_preparation"
]

X = df[features]


# ==========================================
# 6. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTrain size:", X_train.shape)
print("Test size:", X_test.shape)


# ==========================================
# 7. NUMERIC / CATEGORICAL FEATURES
# ==========================================

numeric_features = [
    "order_hour",
    "is_weekend",
    "is_rush_hour",
    "weekend_rush",
    "customer_age",
    "restaurant_rating",
    "items_count",
    "subtotal",
    "discount_percent",
    "tax_amount",
    "service_fee",
    "delivery_fee",
    "order_total",
    "order_value_per_item",
    "distance_km",
    "long_distance",
    "distance_per_estimated_minute",
    "delivery_partner_experience_months",
    "delivery_partner_rating",
    "restaurant_preparation_time_minutes",
    "estimated_delivery_time_minutes",
    "preparation_ratio",
    "estimated_minus_preparation"
]

categorical_features = [
    "day_of_week",
    "city",
    "delivery_area",
    "customer_type",
    "restaurant_type",
    "restaurant_primary_category",
    "payment_method",
    "weather",
    "traffic_level"
]


# ==========================================
# 8. PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            "passthrough",
            numeric_features
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)


# ==========================================
# 9. MODEL
# ==========================================

model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    random_state=42
)


# ==========================================
# 10. PIPELINE
# ==========================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# ==========================================
# 11. TRAIN
# ==========================================

print("\nTraining Gradient Boosting with engineered features...")

pipeline.fit(X_train, y_train)

print("Training completed!")


# ==========================================
# 12. PREDICTION
# ==========================================

y_pred = pipeline.predict(X_test)


# ==========================================
# 13. EVALUATION
# ==========================================

mae = mean_absolute_error(y_test, y_pred)

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5

r2 = r2_score(
    y_test,
    y_pred
)


print("\n================================")
print("ENGINEERED MODEL RESULTS")
print("================================")

print(f"MAE:  {mae:.3f} minutes")
print(f"RMSE: {rmse:.3f} minutes")
print(f"R²:   {r2:.3f}")