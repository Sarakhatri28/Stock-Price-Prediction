import pickle
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta

# Load trained model
model = pickle.load(open('model.pkl', 'rb'))

# Select stock
stock = "AAPL"   # change if needed

# ---------------------------
# 🔥 FUTURE PREDICTION (7 DAYS)
# ---------------------------
data = yf.download(stock, period="1d")

latest = data[['Open', 'High', 'Low', 'Close', 'Volume']].iloc[-1]

current_input = latest.values.reshape(1, -1)

future_data = []
start_date = datetime.today()

print("\n📅 Future 7 Days Prediction:\n")

for i in range(7):
    pred = model.predict(current_input)[0]

    next_date = start_date + timedelta(days=i+1)

    future_data.append((next_date.strftime("%Y-%m-%d"), round(float(pred), 2)))

    # Update all features (important)
    current_input[0][0] = pred
    current_input[0][1] = pred
    current_input[0][2] = pred
    current_input[0][3] = pred

    print(next_date.strftime("%Y-%m-%d"), "→", round(float(pred), 2))


# ---------------------------
# 📊 ACTUAL vs PREDICTED (7 DAYS)
# ---------------------------
history = yf.download(stock, period="30d")

history = history[['Open', 'High', 'Low', 'Close', 'Volume']]

# FIX: flatten arrays
actual = history['Close'].tail(7).values.flatten()

X_hist = history.tail(7)[['Open', 'High', 'Low', 'Close', 'Volume']]
predicted = model.predict(X_hist).flatten()

dates = history.tail(7).index.strftime('%Y-%m-%d').tolist()

print("\n📊 Actual vs Predicted (Last 7 Days):\n")

for i in range(len(actual)):
    a = float(actual[i])
    p = float(predicted[i])
    print(f"{dates[i]} → Actual={round(a,2)} | Predicted={round(p,2)}")