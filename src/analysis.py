import pandas as pd

df = pd.read_csv("data/food_delivery_orders_dataset.csv")

# Only completed orders
df = df[df["order_status"] == "Completed"].copy()

target = "actual_delivery_time_minutes"

numeric_columns = [
    "order_hour",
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
    "estimated_delivery_time_minutes",
    "actual_delivery_time_minutes"
]

correlation = (
    df[numeric_columns]
    .corr()[target]
    .sort_values(ascending=False)
)

print("\nCorrelation with actual delivery time:")
print(correlation)

# ==========================================
# Estimated vs Actual Delivery Time
# ==========================================

df["prediction_error"] = (
    df["actual_delivery_time_minutes"]
    - df["estimated_delivery_time_minutes"]
)

print("\nEstimated vs Actual:")

print(
    df[
        [
            "estimated_delivery_time_minutes",
            "actual_delivery_time_minutes",
            "prediction_error"
        ]
    ].describe()
)


print("\nAverage prediction error:")

print(
    df["prediction_error"].mean()
)


print("\nMean absolute difference:")

print(
    df["prediction_error"].abs().mean()
)

print("\nRows where estimated == actual:")

same = (
    df["estimated_delivery_time_minutes"]
    == df["actual_delivery_time_minutes"]
)

print(same.sum())

print(
    "Percentage:",
    same.mean() * 100
)