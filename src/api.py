from fastapi import FastAPI
import joblib
import pandas as pd


# Load model
model = joblib.load("models/delivery_time_model.pkl")

# Create FastAPI app
app = FastAPI(
    title="Food Delivery Time Prediction API",
    description="ML API for predicting food delivery time",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Food Delivery Prediction API is running!"
    }


@app.post("/predict")
def predict_delivery_time(
    order_hour: int,
    day_of_week: str,
    is_weekend: int,
    city: str,
    delivery_area: str,
    customer_age: int,
    customer_type: str,
    restaurant_type: str,
    restaurant_primary_category: str,
    restaurant_rating: float,
    items_count: int,
    subtotal: float,
    discount_percent: int,
    tax_amount: float,
    service_fee: float,
    delivery_fee: float,
    order_total: float,
    payment_method: str,
    distance_km: float,
    weather: str,
    traffic_level: str,
    delivery_partner_experience_months: int,
    delivery_partner_rating: float,
    restaurant_preparation_time_minutes: int
):

    data = {
        "order_hour": order_hour,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "city": city,
        "delivery_area": delivery_area,
        "customer_age": customer_age,
        "customer_type": customer_type,
        "restaurant_type": restaurant_type,
        "restaurant_primary_category": restaurant_primary_category,
        "restaurant_rating": restaurant_rating,
        "items_count": items_count,
        "subtotal": subtotal,
        "discount_percent": discount_percent,
        "tax_amount": tax_amount,
        "service_fee": service_fee,
        "delivery_fee": delivery_fee,
        "order_total": order_total,
        "payment_method": payment_method,
        "distance_km": distance_km,
        "weather": weather,
        "traffic_level": traffic_level,
        "delivery_partner_experience_months": delivery_partner_experience_months,
        "delivery_partner_rating": delivery_partner_rating,
        "restaurant_preparation_time_minutes": restaurant_preparation_time_minutes
    }

    df = pd.DataFrame([data])

    prediction = model.predict(df)[0]

    return {
        "predicted_delivery_time_minutes": round(float(prediction), 2)
    }