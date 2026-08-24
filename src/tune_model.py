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

df = df[df["order_status"] == "Completed"].copy()


# ==========================================
# 2. FEATURES
# ==========================================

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
    "restaurant_preparation_time_minutes",
    "estimated_delivery_time_minutes"
]

target = "actual_delivery_time_minutes"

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

numeric_features = [
    "order_hour",
    "is_weekend",
    "customer_age",
    "restaurant_rating",
    "items_count",
    "subtotal",
    "discount_percent",
    "tax_amount",
    "service_fee",
    "delivery_fee",
    "order_total",
    "distance_km",
    "delivery_partner_experience_months",
    "delivery_partner_rating",
    "restaurant_preparation_time_minutes",
    "estimated_delivery_time_minutes"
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
# 5. PREPROCESSOR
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
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)


# ==========================================
# 6. MODELS TO COMPARE
# ==========================================

models = {

    "GBR_100_01_3": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    ),

    "GBR_200_05_3": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),

    "GBR_200_05_4": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    ),

    "GBR_300_05_3": GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}


# ==========================================
# 7. TRAIN & EVALUATE
# ==========================================

results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = mean_squared_error(
        y_test,
        y_pred
    ) ** 0.5

    r2 = r2_score(
        y_test,
        y_pred
    )

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })


# ==========================================
# 8. RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "MAE"
)

print("\n================================")
print("HYPERPARAMETER COMPARISON")
print("================================")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)