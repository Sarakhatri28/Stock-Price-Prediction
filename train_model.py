import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor
import pickle

# Download stock data
data = yf.download("AAPL", start="2020-01-01", end="2024-01-01")

data = data[['Open', 'High', 'Low', 'Close', 'Volume']]

# Create target column
data['Prediction'] = data['Close'].shift(-5)
data = data.dropna()

X = data[['Open', 'High', 'Low', 'Close', 'Volume']]
y = data['Prediction']

# Train model
model = GradientBoostingRegressor()
model.fit(X, y)

# Save model
pickle.dump(model, open('model.pkl', 'wb'))

print("Model trained successfully!")