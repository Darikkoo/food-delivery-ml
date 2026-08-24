import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df = pd.read_csv("data/food_delivery_orders_dataset.csv")
print("Original shape:", df.shape)

df = df[df["order_status"] == "Completed"].copy()
print("After removing cancelled orders:", df.shape)

target = "actual_delivery_time_minutes"

features_to_drop = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "driver_id",

    "order_timestamp",
    "order_date",

    "actual_delivery_time_minutes",
    "estimated_delivery_time_minutes",
    "late_delivery",
    "customer_rating",
    "tip_amount",

    "cancellation_reason",
    "order_status"
]

X = df.drop(columns=features_to_drop)
y = df[target]


print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:")
print(y.describe())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTrain size:", X_train.shape)
print("Test size:", X_test.shape)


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

print("\nTraining model...")

pipeline.fit(X_train, y_train)

print("Training completed!")

y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5

r2 = r2_score(y_test, y_pred)


print("\n========== MODEL RESULTS ==========")

print(f"MAE:  {mae:.2f} minutes")
print(f"RMSE: {rmse:.2f} minutes")
print(f"R²:   {r2:.3f}")