import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split


# Data
df = pd.read_csv("C:/Users/arttu/PycharmProjects/DAAA26_Individual_Assignment/Data/bike_store_sales_valid.csv", sep = ";")

print("Data loaded successfully.")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print()

# Parsed date
df["Date_parsed"] = pd.to_datetime(df["Date"], format="%d.%m.%Y", errors="coerce")
# Removing rows with invalid dates
df = df[df["Date_parsed"].notna()].copy()

# Q1
# What factors influence the total sales?
# Method: Multiple Linear Regression

print("=" * 50)
print("Q1: Revenue Drivers")
print("=" * 50)

features_q1 = [
    "Order_Quantity",
    "Unit_Cost",
    "Unit_Price",
    "Customer_Age",
    "Country",
    "Product_Category",
    "Sub_Category",
    "Customer_Gender",
    "Year"
]

target_q1 = "Revenue"

num_q1 = [
    "Order_Quantity",
    "Unit_Cost",
    "Unit_Price",
    "Customer_Age",
    "Year"
]

cat_q1 = [
    "Country",
    "Product_Category",
    "Sub_Category",
    "Customer_Gender"
]

X1 = df[features_q1]
y1 = df[target_q1]

pre_q1 = ColumnTransformer([
    ("num", StandardScaler(), num_q1),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_q1)
])

pipe_q1 = Pipeline([
    ("pre", pre_q1),
    ("model", LinearRegression())
])

X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.2, random_state=42
)

pipe_q1.fit(X1_train, y1_train)
pred1 = pipe_q1.predict(X1_test)

r2_q1 = r2_score(y1_test, pred1)
mae_q1 = mean_absolute_error(y1_test, pred1)

print(f"R²:  {r2_q1:.4f}")
print(f"MAE: {mae_q1:.2f}")
print()

# Coefficients

ohe_q1 = pipe_q1.named_steps["pre"].named_transformers_["cat"]
feature_names_q1 = num_q1 + list(ohe_q1.get_feature_names_out(cat_q1))

coef_df = pd.DataFrame({
    "feature": feature_names_q1,
    "coefficient": pipe_q1.named_steps["model"].coef_
})

coef_df["abs_coefficient"] = coef_df["coefficient"].abs()
coef_df = coef_df.sort_values("abs_coefficient", ascending=False)

print("The 10 strongest coefficients:")
print(coef_df[["feature", "coefficient"]].head(10))
print()
