import { useState } from "react";
import "./App.css";

function App() {
  const [formData, setFormData] = useState({
    order_hour: 18,
    day_of_week: "Monday",
    is_weekend: 0,
    city: "City_A",
    delivery_area: "City_A_Area_1",
    customer_age: 25,
    customer_type: "Regular",
    restaurant_type: "Fast Food",
    restaurant_primary_category: "Local",
    restaurant_rating: 4.5,
    items_count: 2,
    subtotal: 25,
    discount_percent: 0,
    tax_amount: 2,
    service_fee: 1,
    delivery_fee: 3,
    order_total: 31,
    payment_method: "Credit Card",
    distance_km: 6.5,
    weather: "Rain",
    traffic_level: "High",
    delivery_partner_experience_months: 24,
    delivery_partner_rating: 4.5,
    restaurant_preparation_time_minutes: 25,
  });

  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (e) => {
    const { name, value } = e.target;

    const numericFields = [
      "order_hour",
      "is_weekend",
      "customer_age",
      "items_count",
      "subtotal",
      "discount_percent",
      "tax_amount",
      "service_fee",
      "delivery_fee",
      "order_total",
      "distance_km",
      "restaurant_rating",
      "delivery_partner_experience_months",
      "delivery_partner_rating",
      "restaurant_preparation_time_minutes",
    ];

    setFormData((prev) => ({
      ...prev,
      [name]: numericFields.includes(name) ? Number(value) : value,
    }));
  };

  const handleSubmit = async (e) => {
  e.preventDefault();

  setLoading(true);
  setPrediction(null);
  setError("");

  try {
    const response = await fetch(
      "http://127.0.0.1:8000/api/predict/",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(formData),
      }
    );

    if (!response.ok) {
      const errorText = await response.text();
      console.error("Django error:", errorText);
      throw new Error(`HTTP ${response.status}`);
    }

    const data = await response.json();

    console.log("Prediction:", data);

    setPrediction(data.predicted_delivery_time_minutes);

  } catch (err) {
    console.error("Prediction error:", err);

    setError(
      "Could not connect to the prediction server. Make sure Django is running."
    );
  } finally {
    setLoading(false);
  }
};

  return (
    <div className="app">
      <div className="container">
        <header className="header">
          <div className="badge">ML POWERED</div>

          <h1>Food Delivery ETA Predictor</h1>

          <p>
            Predict estimated delivery time using a Gradient Boosting
            machine learning model.
          </p>
        </header>

        <form className="card" onSubmit={handleSubmit}>
          <h2>Delivery Information</h2>

          <div className="grid">
            <div className="field">
              <label>Distance (km)</label>
              <input
                type="number"
                step="0.1"
                name="distance_km"
                value={formData.distance_km}
                onChange={handleChange}
              />
            </div>

            <div className="field">
              <label>Preparation time (min)</label>
              <input
                type="number"
                name="restaurant_preparation_time_minutes"
                value={formData.restaurant_preparation_time_minutes}
                onChange={handleChange}
              />
            </div>

            <div className="field">
              <label>Weather</label>
              <select
                name="weather"
                value={formData.weather}
                onChange={handleChange}
              >
                <option>Clear</option>
                <option>Cloudy</option>
                <option>Rain</option>
                <option>Storm</option>
              </select>
            </div>

            <div className="field">
              <label>Traffic level</label>
              <select
                name="traffic_level"
                value={formData.traffic_level}
                onChange={handleChange}
              >
                <option>Low</option>
                <option>Medium</option>
                <option>High</option>
              </select>
            </div>

            <div className="field">
              <label>Order hour</label>
              <input
                type="number"
                min="0"
                max="23"
                name="order_hour"
                value={formData.order_hour}
                onChange={handleChange}
              />
            </div>

            <div className="field">
              <label>Day of week</label>
              <select
                name="day_of_week"
                value={formData.day_of_week}
                onChange={handleChange}
              >
                <option>Monday</option>
                <option>Tuesday</option>
                <option>Wednesday</option>
                <option>Thursday</option>
                <option>Friday</option>
                <option>Saturday</option>
                <option>Sunday</option>
              </select>
            </div>

            <div className="field">
              <label>Restaurant rating</label>
              <input
                type="number"
                step="0.1"
                min="1"
                max="5"
                name="restaurant_rating"
                value={formData.restaurant_rating}
                onChange={handleChange}
              />
            </div>

            <div className="field">
              <label>Items count</label>
              <input
                type="number"
                min="1"
                name="items_count"
                value={formData.items_count}
                onChange={handleChange}
              />
            </div>

            <div className="field">
              <label>Customer type</label>
              <select
                name="customer_type"
                value={formData.customer_type}
                onChange={handleChange}
              >
                <option>New</option>
                <option>Regular</option>
                <option>Premium</option>
              </select>
            </div>

            <div className="field">
              <label>Driver experience (months)</label>
              <input
                type="number"
                name="delivery_partner_experience_months"
                value={formData.delivery_partner_experience_months}
                onChange={handleChange}
              />
            </div>

            <div className="field">
              <label>Driver rating</label>
              <input
                type="number"
                step="0.1"
                min="1"
                max="5"
                name="delivery_partner_rating"
                value={formData.delivery_partner_rating}
                onChange={handleChange}
              />
            </div>

            <div className="field">
              <label>Order total</label>
              <input
                type="number"
                step="0.01"
                name="order_total"
                value={formData.order_total}
                onChange={handleChange}
              />
            </div>
          </div>

          <button type="submit" disabled={loading}>
            {loading ? "Predicting..." : "Predict Delivery Time"}
          </button>
        </form>

        {prediction !== null && (
          <div className="result">
            <span>Predicted delivery time</span>

            <strong>
              {Number(prediction).toFixed(2)} minutes
            </strong>

            <small>
              Approximately{" "}
              {Math.floor(prediction / 60)}h{" "}
              {Math.round(prediction % 60)}min
            </small>
          </div>
        )}

        {error && <div className="error">{error}</div>}
      </div>
    </div>
  );
}

export default App;