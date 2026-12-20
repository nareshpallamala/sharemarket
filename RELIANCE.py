import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

print("====================================")
print("     AI STOCK PRICE PREDICTION")
print("====================================")

# Enter Indian stock symbol
stock = input("Enter Stock Symbol (RELIANCE.NS): ")

print("\nDownloading stock data...")

data = yf.download(
    stock,
    period="5y",
    interval="1d",
    auto_adjust=True,
    progress=False
)

if data.empty:
    print("Stock data not available. Check symbol.")
    raise SystemExit

# Handle Yahoo Finance column format
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# Create prediction features
df = data[["Close", "Volume"]].copy()

df["Return"] = df["Close"].pct_change()
df["MA5"] = df["Close"].rolling(5).mean()
df["MA20"] = df["Close"].rolling(20).mean()
df["MA50"] = df["Close"].rolling(50).mean()

# Predict next day's closing price
df["Target"] = df["Close"].shift(-1)

df = df.replace([np.inf, -np.inf], np.nan).dropna()

features = ["Close", "Volume", "Return",
            "MA5", "MA20", "MA50"]

X = df[features]
y = df["Target"]

# Chronological training and testing
split = int(len(df) * 0.80)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("\nTraining AI model...")

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    min_samples_leaf=2
)

model.fit(X_train, y_train)

# Evaluate on unseen historical data
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

# Predict next trading day's price
latest = data[["Close", "Volume"]].copy()

latest["Return"] = latest["Close"].pct_change()
latest["MA5"] = latest["Close"].rolling(5).mean()
latest["MA20"] = latest["Close"].rolling(20).mean()
latest["MA50"] = latest["Close"].rolling(50).mean()

latest = latest.dropna()

next_prediction = model.predict(
    latest[features].iloc[[-1]]
)[0]

current_price = float(latest["Close"].iloc[-1])

change = next_prediction - current_price

print("\n========== PREDICTION RESULT ==========")

print("Stock:", stock)
print("Current Price: ₹", round(current_price, 2))
print("Predicted Next Close: ₹", round(next_prediction, 2))
print("Expected Change: ₹", round(change, 2))
print("Historical Test MAE: ₹", round(mae, 2))

if change > 0:
    print("Model Signal: UPWARD")
elif change < 0:
    print("Model Signal: DOWNWARD")
else:
    print("Model Signal: NEUTRAL")

print("======================================")
print("Prediction is experimental, not guaranteed.")
