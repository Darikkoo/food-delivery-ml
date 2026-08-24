import pandas as pd

from sklearn.model_selection import KFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer


# ==============================
# 1. LOAD DATA
# ==============================

df = pd.read_csv("data/food_delivery_orders_dataset.csv")

print("Original shape:", df.shape)


# ==============================
# 2. REMOVE CANCELLED ORDERS
# ==============================

df = df[df["order_status"] == "Completed"].copy()

print("After removing cancelled orders:", df.shape)


# ==============================
# 3. TARGET
# ==============================

target = "actual_delivery_time_minutes"


# ==============================
# 4. FEATURES
# ==============================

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


# ==============================
# 5. FEATURE TYPES
# ==============================

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()


# ==============================
# 6. PREPROCESSING
# ==============================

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


# ==============================
# 7. MODEL
# ==============================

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


# ==============================
# 8. 5-FOLD CROSS VALIDATION
# ==============================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


results = cross_validate(
    pipeline,
    X,
    y,
    cv=kf,
    scoring={
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2"
    }
)


# ==============================
# 9. RESULTS
# ==============================

mae = -results["test_mae"]
rmse = -results["test_rmse"]
r2 = results["test_r2"]


print("\n================================")
print("5-FOLD CV WITHOUT ESTIMATED TIME")
print("================================")

print(f"MAE:  {mae.mean():.3f} ± {mae.std():.3f}")
print(f"RMSE: {rmse.mean():.3f} ± {rmse.std():.3f}")
print(f"R²:   {r2.mean():.3f} ± {r2.std():.3f}")