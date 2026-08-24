import pandas as pd

# Load dataset
df = pd.read_csv("data/food_delivery_orders_dataset.csv")

# Remove cancelled orders
df = df[df["order_status"] == "Completed"].copy()

# Convert timestamp
df["order_timestamp"] = pd.to_datetime(df["order_timestamp"])

# -----------------------------
# Feature Engineering
# -----------------------------

# 1. Rush hour
df["is_rush_hour"] = df["order_hour"].isin([
    12, 13, 18, 19, 20, 21
]).astype(int)

# 2. Distance per estimated minute
df["distance_per_estimated_minute"] = (
    df["distance_km"] /
    df["estimated_delivery_time_minutes"].replace(0, 1)
)

# 3. Preparation time ratio
df["preparation_ratio"] = (
    df["restaurant_preparation_time_minutes"] /
    df["estimated_delivery_time_minutes"].replace(0, 1)
)

# 4. Difference between estimated and preparation time
df["estimated_minus_preparation"] = (
    df["estimated_delivery_time_minutes"]
    - df["restaurant_preparation_time_minutes"]
)

# 5. Order value per item
df["order_value_per_item"] = (
    df["order_total"] /
    df["items_count"].replace(0, 1)
)

# 6. Weekend + rush hour
df["weekend_rush"] = (
    df["is_weekend"] * df["is_rush_hour"]
)

# 7. Long-distance order
df["long_distance"] = (
    df["distance_km"] > df["distance_km"].median()
).astype(int)

# Show results
print("Original shape:", (50000, 37))
print("After feature engineering:", df.shape)

print("\nNew features:")
new_features = [
    "is_rush_hour",
    "distance_per_estimated_minute",
    "preparation_ratio",
    "estimated_minus_preparation",
    "order_value_per_item",
    "weekend_rush",
    "long_distance"
]

print(new_features)

print("\nSample:")
print(df[new_features].head())