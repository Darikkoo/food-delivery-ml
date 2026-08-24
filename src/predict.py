import pandas as pd
import joblib


# ==============================
# 1. LOAD MODEL
# ==============================

model = joblib.load("models/delivery_time_model.pkl")

print("Model loaded successfully!")


# ==============================
# 2. NEW ORDER
# ==============================

new_order = pd.DataFrame([{
    "order_hour": 19,
    "day_of_week": "Wednesday",
    "is_weekend": 0,
    "city": "City_A",
    "delivery_area": "City_A_Area_1",
    "customer_age": 25,
    "customer_type": "Regular",
    "restaurant_type": "Fast Food",
    "restaurant_primary_category": "Local",
    "restaurant_rating": 4.5,
    "items_count": 2,
    "subtotal": 25.0,
    "discount_percent": 10,
    "tax_amount": 2.5,
    "service_fee": 1.0,
    "delivery_fee": 5.0,
    "order_total": 31.0,
    "payment_method": "Credit Card",
    "distance_km": 6.5,
    "weather": "Rain",
    "traffic_level": "High",
    "delivery_partner_experience_months": 24,
    "delivery_partner_rating": 4.6,
    "restaurant_preparation_time_minutes": 25
}])


# ==============================
# 3. PREDICT
# ==============================

prediction = model.predict(new_order)

predicted_time = prediction[0]


# ==============================
# 4. RESULT
# ==============================

print("\n================================")
print("DELIVERY TIME PREDICTION")
print("================================")

print(f"Distance: {new_order['distance_km'].iloc[0]} km")
print(f"Weather: {new_order['weather'].iloc[0]}")
print(f"Traffic: {new_order['traffic_level'].iloc[0]}")
print(
    f"Restaurant preparation time: "
    f"{new_order['restaurant_preparation_time_minutes'].iloc[0]} min"
)

print(f"\nPredicted delivery time: {predicted_time:.1f} minutes")