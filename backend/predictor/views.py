import os

import joblib
import pandas as pd

from django.http import JsonResponse
from rest_framework.decorators import api_view


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "..",
    "models",
    "delivery_time_model.pkl"
)

model = joblib.load(MODEL_PATH)


@api_view(["POST"])
def predict_delivery_time(request):

    data = request.data

    input_data = pd.DataFrame([{
        "order_hour": data["order_hour"],
        "day_of_week": data["day_of_week"],
        "is_weekend": data["is_weekend"],
        "city": data["city"],
        "delivery_area": data["delivery_area"],
        "customer_age": data["customer_age"],
        "customer_type": data["customer_type"],
        "restaurant_type": data["restaurant_type"],
        "restaurant_primary_category": data[
            "restaurant_primary_category"
        ],
        "restaurant_rating": data["restaurant_rating"],
        "items_count": data["items_count"],
        "subtotal": data["subtotal"],
        "discount_percent": data["discount_percent"],
        "tax_amount": data["tax_amount"],
        "service_fee": data["service_fee"],
        "delivery_fee": data["delivery_fee"],
        "order_total": data["order_total"],
        "payment_method": data["payment_method"],
        "distance_km": data["distance_km"],
        "weather": data["weather"],
        "traffic_level": data["traffic_level"],
        "delivery_partner_experience_months": data[
            "delivery_partner_experience_months"
        ],
        "delivery_partner_rating": data[
            "delivery_partner_rating"
        ],
        "restaurant_preparation_time_minutes": data[
            "restaurant_preparation_time_minutes"
        ],
    }])

    prediction = model.predict(input_data)[0]

    return JsonResponse({
        "predicted_delivery_time_minutes": round(
            float(prediction), 2
        )
    })