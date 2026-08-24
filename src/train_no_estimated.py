import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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


print("\nNumber of features:", len(features))
print("Features:")
print(features)


# ==============================
# 5. TRAIN / TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("\nTrain size:", X_train.shape)
print("Test size:", X_test.shape)


# ==============================
# 6. NUMERIC / CATEGORICAL
# ==============================

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()


print("\nNumeric features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)


# ==============================
# 7. PREPROCESSING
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
# 8. MODEL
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
# 9. TRAIN
# ==============================

print("\nTraining Gradient Boosting without estimated delivery time...")

pipeline.fit(X_train, y_train)

print("Training completed!")


import joblib

joblib.dump(pipeline, "models/delivery_time_model.pkl")
print("\nModel saved successfully!")
print("Saved to: models/delivery_time_model.pkl")

# ==============================
# 10. PREDICTION
# ==============================

y_pred = pipeline.predict(X_test)


# ==============================
# 11. RESULTS
# ==============================

mae = mean_absolute_error(y_test, y_pred)

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5

r2 = r2_score(y_test, y_pred)


print("\n================================")
print("MODEL WITHOUT ESTIMATED TIME")
print("================================")

print(f"MAE:  {mae:.3f} minutes")
print(f"RMSE: {rmse:.3f} minutes")
print(f"R²:   {r2:.3f}")