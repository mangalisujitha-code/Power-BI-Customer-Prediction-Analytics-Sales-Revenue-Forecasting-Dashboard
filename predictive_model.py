
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Step 1: Load dataset
df = pd.read_csv("historical_sales.csv")

print("Original Dataset:")
print(df.head())

# Step 2: Clean data
df["Date"] = pd.to_datetime(
    df["Date"], dayfirst=True, errors="coerce"
)

df["Revenue"] = pd.to_numeric(
    df["Revenue"], errors="coerce"
)

df = df.dropna(subset=["Date", "Revenue"])
df = df.drop_duplicates()

# Step 3: Group revenue by date
daily_sales = df.groupby("Date")["Revenue"].sum().reset_index()

daily_sales = daily_sales.sort_values("Date")

# Step 4: Create day number
daily_sales["Day"] = (
    daily_sales["Date"] - daily_sales["Date"].min()
).dt.days

X = daily_sales[["Day"]]
y = daily_sales["Revenue"]

# Step 5: Split training and testing data
split = int(len(daily_sales) * 0.8)

if split < 2 or split >= len(daily_sales):
    raise ValueError("Not enough records for training and testing.")

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Step 6: Train model
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# Step 7: Predict test data
predictions = model.predict(X_test)

# Step 8: Evaluate model
# Model Evaluation
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Evaluation:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# Save evaluation metrics
metrics = pd.DataFrame({
    "Metric": ["MAE", "MSE", "R2 Score"],
    "Value": [mae, mse, r2]
})

metrics.to_csv("model_metrics.csv", index=False)

print("Model metrics saved successfully!")

# Step 9: Predict future 30 days
future_dates = pd.date_range(
    start=daily_sales["Date"].max() + pd.Timedelta(days=1),
    periods=30,
    freq="D"
)

future_days = (
    future_dates - daily_sales["Date"].min()
).days

future_X = pd.DataFrame({"Day": future_days})

future_predictions = model.predict(future_X)

# Step 10: Save predicted data
future_sales = pd.DataFrame({
    "Date": future_dates,
    "Predicted_Revenue": future_predictions
})

future_sales.to_csv("predicted_sales.csv", index=False)

print("\nFuture Revenue Prediction:")
print(future_sales)

print("\nPrediction saved successfully!")

# Step 11: Visualize results
plt.figure(figsize=(12, 6))

plt.plot(
    daily_sales["Date"],
    daily_sales["Revenue"],
    label="Actual Revenue",
    marker="o"
)

plt.plot(
    future_sales["Date"],
    future_sales["Predicted_Revenue"],
    label="Predicted Revenue",
    linestyle="--",
    marker="."
)

plt.xlabel("Date")
plt.ylabel("Revenue")
plt.title("Historical Revenue and Future Revenue Prediction")

plt.legend()
plt.xticks(rotation=45)
plt.grid()
plt.tight_layout()

plt.savefig("sales_forecasting.png")
plt.show()
