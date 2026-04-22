import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Data
df = pd.read_csv("C:/Users/arttu/PycharmProjects/DAAA26_Individual_Assignment/Data/bike_store_sales_valid.csv", sep = ";")

# Parsed date
df["Date_parsed"] = pd.to_datetime(df["Date"], format="%d.%m.%Y", errors="coerce")
# Removing rows with invalid dates
df = df[df["Date_parsed"].notna()].copy()

# Q3
# Can we predict future sales trends?
# Method: Monthly Aggregation and Regression

print("=" * 50)
print("Q3: Future Sales Trends")
print("=" * 50)

monthly = df.groupby(df["Date_parsed"].dt.to_period("M")).agg(
    Revenue=("Revenue", "sum"),
    Profit=("Profit", "sum"),
    Order_Quantity=("Order_Quantity", "sum"),
    Avg_Unit_Price=("Unit_Price", "mean")
).reset_index()

monthly["Date_parsed"] = monthly["Date_parsed"].dt.to_timestamp()
monthly["t"] = np.arange(len(monthly))
monthly["month_num"] = monthly["Date_parsed"].dt.month

# Month dummy variables

X3 = pd.get_dummies(monthly[["t", "month_num"]], columns=["month_num"], drop_first=True)
y3 = monthly["Revenue"]

# Time-based split: first 80% train, last 20% test

split_index = int(len(monthly) * 0.8)

X3_train = X3.iloc[:split_index]
X3_test = X3.iloc[split_index:]
y3_train = y3.iloc[:split_index]
y3_test = y3.iloc[split_index:]

model_q3 = LinearRegression()
model_q3.fit(X3_train, y3_train)
pred3 = model_q3.predict(X3_test)

r2_q3 = r2_score(y3_test, pred3)
mae_q3 = mean_absolute_error(y3_test, pred3)

print(f"Monthly observations: {len(monthly)}")
print(f"R²:  {r2_q3:.4f}")
print(f"MAE: {mae_q3:.2f}")
print()

top_months = monthly.sort_values("Revenue", ascending=False).head(10).copy()
top_months["Date_parsed"] = top_months["Date_parsed"].dt.strftime("%Y-%m")

print("Top 10 revenue months:")
print(top_months[["Date_parsed", "Revenue", "Profit", "Order_Quantity"]])
print()

# Forecast vs actual for test period

results_q3 = monthly.iloc[split_index:].copy()
results_q3["Predicted_Revenue"] = pred3
results_q3["Error"] = results_q3["Revenue"] - results_q3["Predicted_Revenue"]

print("Test period actual vs predicted:")
print(results_q3[["Date_parsed", "Revenue", "Predicted_Revenue", "Error"]])
print()
