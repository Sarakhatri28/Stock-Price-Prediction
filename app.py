from flask import Flask, render_template, request
import pickle
import yfinance as yf
from datetime import datetime, timedelta

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html',
                           future_data=[],
                           stock="AAPL",
                           actual=[],
                           predicted=[],
                           dates=[],
                           error=None)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 🔍 Get input OR dropdown
        stock_input = request.form.get('stock_input')
        stock_select = request.form.get('stock_select')

        if stock_input and stock_input.strip() != "":
            stock = stock_input.strip().upper()
        else:
            stock = stock_select

        if not stock:
            return render_template('index.html',
                                   future_data=[],
                                   stock="AAPL",
                                   actual=[],
                                   predicted=[],
                                   dates=[],
                                   error="Please enter or select a stock!")

        # Get latest data
        data = yf.download(stock, period="1d")

        if data.empty:
            return render_template('index.html',
                                   future_data=[],
                                   stock=stock,
                                   actual=[],
                                   predicted=[],
                                   dates=[],
                                   error="Invalid stock symbol!")

        latest = data[['Open', 'High', 'Low', 'Close', 'Volume']].iloc[-1]
        current_input = latest.values.reshape(1, -1)

        future_data = []
        start_date = datetime.today()

        # 🔥 7-day prediction
        for i in range(7):
            pred = model.predict(current_input)[0]

            next_date = start_date + timedelta(days=i+1)

            future_data.append({
                "date": next_date.strftime("%Y-%m-%d"),
                "price": round(float(pred), 2)
            })

            # update features
            current_input[0][0] = pred
            current_input[0][1] = pred
            current_input[0][2] = pred
            current_input[0][3] = pred

        # 📊 Actual vs predicted
        history = yf.download(stock, period="30d")
        history = history[['Open', 'High', 'Low', 'Close', 'Volume']]

        actual = history['Close'].tail(7).values.flatten()
        X_hist = history.tail(7)[['Open', 'High', 'Low', 'Close', 'Volume']]
        predicted = model.predict(X_hist).flatten()
        dates = history.tail(7).index.strftime('%Y-%m-%d').tolist()

        return render_template('index.html',
                               future_data=future_data,
                               stock=stock,
                               actual=actual.tolist(),
                               predicted=predicted.tolist(),
                               dates=dates,
                               error=None)

    except Exception as e:
        return render_template('index.html',
                               future_data=[],
                               stock="AAPL",
                               actual=[],
                               predicted=[],
                               dates=[],
                               error=str(e))

if __name__ == "__main__":
    app.run(debug=True)