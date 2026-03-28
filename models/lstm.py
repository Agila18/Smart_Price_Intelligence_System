import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense
import warnings

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

def predict_prices_lstm(product_name, location="Chennai", seq_length=10, forecast_days=30):
    # Setup paths
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    clean_csv = os.path.join(base_dir, 'data', 'prices_clean.csv')
    model_path = os.path.join(base_dir, 'models', f'lstm_{product_name}_{location}.h5')
    
    if not os.path.exists(clean_csv):
        raise FileNotFoundError(f"Cleaned dataset not found at {clean_csv}")
        
    df = pd.read_csv(clean_csv)
    df = df[(df['product_name'] == product_name) & (df['location'] == location)].copy()
    
    if df.empty:
        raise ValueError(f"No data available for product: {product_name}")
        
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values('date', inplace=True)
    
    prices = df['price'].values.reshape(-1, 1)
    
    if len(prices) <= seq_length:
        raise ValueError(f"Not enough data to create sequences of length {seq_length}")
        
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_prices = scaler.fit_transform(prices)
    
    # Check if a pre-trained model exists
    if os.path.exists(model_path):
        print(f"Loading existing model for {product_name}...")
        model = load_model(model_path)
    else:
        print(f"Training new LSTM model for {product_name}...")
        
        X, y = [], []
        for i in range(len(scaled_prices) - seq_length):
            X.append(scaled_prices[i:i+seq_length])
            y.append(scaled_prices[i+seq_length])
            
        X, y = np.array(X), np.array(y)
        
        # Build Model
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(seq_length, 1)),
            LSTM(32, return_sequences=False),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        # Train Model
        model.fit(X, y, epochs=50, batch_size=16, verbose=0)
        
        # Save Model
        model.save(model_path)
        print(f"Model saved to {model_path}")
        
    # Generate Predictions Iteratively
    print(f"Generating {forecast_days}-day forecast...")
    
    # Start with the last known sequence
    current_seq = scaled_prices[-seq_length:].copy()
    predictions_scaled = []
    
    for _ in range(forecast_days):
        # Predict next value (batch shape: 1, seq_length, 1)
        next_pred = model.predict(current_seq.reshape(1, seq_length, 1), verbose=0)[0][0]
        predictions_scaled.append(next_pred)
        
        # Update sequence: remove oldest, append newest
        current_seq = np.append(current_seq[1:], [[next_pred]], axis=0)
        
    # Inverse transform predictions back to original price scale
    predictions_actual = scaler.inverse_transform(np.array(predictions_scaled).reshape(-1, 1))
    
    # Return as a flat list of Python floats rounded to 2 decimals
    return [round(float(p), 2) for p in predictions_actual.flatten()]

if __name__ == "__main__":
    products = ['Tomato', 'Onion']
    print("Testing LSTM Model Forecasts...")
    for prod in products:
        try:
            forecast = predict_prices_lstm(prod)
            print(f"\n{prod} - Next 5 days forecast: {forecast[:5]}")
            print(f"{prod} - Day 30 forecast: {forecast[-1]}")
        except Exception as e:
            print(f"Test failed for {prod}: {e}")
