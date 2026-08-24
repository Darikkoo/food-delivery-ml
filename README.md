# 🍔 Food Delivery Time Prediction

Machine Learning project for predicting food delivery time based on
order, restaurant, delivery partner, traffic, weather, and customer data.

The project uses a Gradient Boosting Regression model to predict the
actual delivery time in minutes.

---

## 📌 Project Overview

Food delivery time depends on many factors such as:

- Delivery distance
- Weather conditions
- Traffic level
- Restaurant preparation time
- Order characteristics
- Delivery partner experience
- Time of the day
- Customer and restaurant information

The goal of this project is to build a Machine Learning model that can
predict how many minutes a food delivery order will take.

### 🎯 Prediction Target

The target variable is:

`actual_delivery_time_minutes`

The model predicts the delivery time in minutes.

Example:

```text
Input:
Distance: 6.5 km
Weather: Rain
Traffic: High
Restaurant preparation time: 25 minutes

Prediction:
64.4 minutes