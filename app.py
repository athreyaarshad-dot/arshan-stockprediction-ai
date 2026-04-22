from flask import Flask, jsonify
import yfinance as yf
import numpy as np
import pandas as pd

#  CORS FIX (IMPORTANT)
from flask_cors import CORS

#  Import your AI model
from model import prepare_data, feature_selection, lstm_predict

# Initialize app
app = Flask(__name__)
CORS(app)  # يسمح للفرونت إند بالاتصال بالباك إند

#  Fetch stock data
def get_stock_data(symbol):
    df = yf.download(symbol, period="1mo", interval="1d")
    df = df.dropna()
    return df

#  Prediction API
@app.route("/predict/<symbol>")
def predict(symbol):
    try:
        df = get_stock_data(symbol)

        if df.empty:
            return jsonify({"error": "No data found"}), 400

        # Prepare data
        scaled, scaler = prepare_data(df)

        # Random Forest (feature selection)
        rf = feature_selection(scaled)

        # LSTM prediction
        forecast = lstm_predict(scaled, scaler)

        # Current price
        last_price = df['Close'].iloc[-1]

        return jsonify({
            "price": float(last_price),
            "forecast": forecast
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


#  Run server
if __name__ == "__main__":
    app.run(debug=True)