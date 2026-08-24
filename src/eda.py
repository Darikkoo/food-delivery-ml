import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# =========================
# 1. LOAD DATA
# =========================

df = pd.read_csv("data/food_delivery_orders_dataset.csv")

print("Original dataset shape:", df.shape)


# =========================
# 2. CHECK MISSING VALUES
# =========================

print("\nMissing values:")
print(df.isnull().sum())


# =========================
# 3. KEEP COMPLETED ORDERS
# =========================

df = df[df["order_status"] == "Completed"].copy()

print("\nAfter removing cancelled orders:")
print(df.shape)


# =========================
# 4. CHECK TARGET
# =========================

print("\nTarget statistics:")
print(df["actual_delivery_time_minutes"].describe())


# =========================
# 5. TARGET DISTRIBUTION
# =========================

plt.figure(figsize=(10, 6))

sns.histplot(
    df["actual_delivery_time_minutes"],
    bins=30,
    kde=True
)

plt.title("Actual Delivery Time Distribution")
plt.xlabel("Delivery Time (minutes)")
plt.ylabel("Number of Orders")

plt.show()