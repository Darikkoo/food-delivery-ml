from django.urls import path

from .views import predict_delivery_time


urlpatterns = [
    path(
        "predict/",
        predict_delivery_time,
        name="predict-delivery-time"
    ),
]