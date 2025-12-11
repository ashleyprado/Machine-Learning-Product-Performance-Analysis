import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error


df = pd.read_csv("../data/product_sales.csv")

# Fix missing names
mode_name = df["product_name"].mode()[0]
df["product_name"] = df["product_name"].fillna(mode_name)

# Numerical features for regression
numeric_cols = ["price", "cost", "units_sold", "promotion_frequency", "shelf_level"]
target_col = "profit"

X = df[numeric_cols]
y = df[target_col]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

linear_pred = linear_model.predict(X_test)

linear_mse = mean_squared_error(y_test, linear_pred)
linear_mae = mean_absolute_error(y_test, linear_pred)


poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)

poly_pred = poly_model.predict(X_test_poly)

poly_mse = mean_squared_error(y_test, poly_pred)
poly_mae = mean_absolute_error(y_test, poly_pred)


print("\nMODEL PERFORMANCE COMPARISON")
print("---------------------------------")
print(f"Linear Regression - MSE: {linear_mse:.3f}, MAE: {linear_mae:.3f}")
print(f"Polynomial Regression (Degree 2) - MSE: {poly_mse:.3f}, MAE: {poly_mae:.3f}")


# 6. VISUALIZATION: Actual vs Predicted

plt.figure(figsize=(7, 6))
plt.scatter(y_test, poly_pred, c='purple', alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         color='red', linestyle='--', linewidth=2)

plt.xlabel("Actual Profit")
plt.ylabel("Predicted Profit")
plt.title("Actual vs Predicted Profit (Best Model: Polynomial Regression)")
plt.grid(True)

plt.savefig("../results/actual_vs_predicted.png", dpi=200)
plt.close()

print("\nRegression complete. Plot saved in /results/")
