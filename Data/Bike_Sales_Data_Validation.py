import pandas as pd

df = pd.read_csv("C:/Users/arttu/PycharmProjects/DAAA26_Individual_Assignment/Data/bike_store_sales_valid.csv", sep = ";")

# Basic structure checks

print("Rows, Columns:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

# Missing values

print("\nMissing values by column:")
print(df.isna().sum())

# Duplicate rows

duplicate_count = df.duplicated().sum()
print("\nDuplicate rows:", duplicate_count)

# Date validation

df["Date_parsed"] = pd.to_datetime(df["Date"], format="%d.%m.%Y", errors="coerce")

invalid_dates = df[df["Date_parsed"].isna()]
print("\nInvalid date rows:", len(invalid_dates))

day_mismatch = df[df["Day"] != df["Date_parsed"].dt.day]
month_mismatch = df[df["Month"].str.strip().str.lower() != df["Date_parsed"].dt.month_name().str.lower()]
year_mismatch = df[df["Year"] != df["Date_parsed"].dt.year]

print("Day mismatches:", len(day_mismatch))
print("Month mismatches:", len(month_mismatch))
print("Year mismatches:", len(year_mismatch))

# Numeric validation

numeric_checks = {
    "negative_age": df[df["Customer_Age"] < 0],
    "negative_quantity": df[df["Order_Quantity"] < 0],
    "negative_unit_cost": df[df["Unit_Cost"] < 0],
    "negative_unit_price": df[df["Unit_Price"] < 0],
    "negative_cost": df[df["Cost"] < 0],
    "negative_revenue": df[df["Revenue"] < 0]
}

for check_name, result in numeric_checks.items():
    print(f"{check_name}: {len(result)}")

# Business rule validation

df["expected_cost"] = df["Order_Quantity"] * df["Unit_Cost"]
df["expected_profit"] = (df["Order_Quantity"] * df["Unit_Price"]) - df["Cost"]
df["expected_revenue"] = df["Cost"] + df["Profit"]

cost_errors = df[df["Cost"] != df["expected_cost"]]
profit_errors = df[df["Profit"] != df["expected_profit"]]
revenue_errors = df[df["Revenue"] != df["expected_revenue"]]

print("\nBusiness rule errors:")
print("Cost errors:", len(cost_errors))
print("Profit errors:", len(profit_errors))
print("Revenue errors:", len(revenue_errors))

# Text cleanup checks

text_cols = [
    "Age_Group", "Customer_Gender", "Country", "State",
    "Product_Category", "Sub_Category", "Product", "Month"
]

for col in text_cols:
    leading_trailing_spaces = (df[col] != df[col].astype(str).str.strip()).sum()
    print(f"{col} rows with leading/trailing spaces: {leading_trailing_spaces}")

# Category consistency

print("\nDistinct values:")
print("Customer_Gender:", df["Customer_Gender"].dropna().unique())
print("Age_Group:", df["Age_Group"].dropna().unique())
print("Product_Category:", df["Product_Category"].dropna().unique())


# Descriptive statistics

print("\nDescriptive statistics:")
print(df[[
    "Customer_Age", "Order_Quantity", "Unit_Cost",
    "Unit_Price", "Profit", "Cost", "Revenue"
]].describe())