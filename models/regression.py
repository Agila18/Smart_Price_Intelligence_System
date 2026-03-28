import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA
import warnings

# Suppress ConvergenceWarnings from statsmodels for the baseline test
warnings.filterwarnings("ignore")

def predict_prices(product_name, location="Chennai", model_type='linear') -> dict:
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    clean_csv = os.path.join(base_dir, 'data', 'prices_clean.csv')
    
    if not os.path.exists(clean_csv):
        raise FileNotFoundError(f"Cleaned dataset not found at {clean_csv}")
        
    df = pd.read_csv(clean_csv)
    
    df = df[(df['product_name'] == product_name) & (df['location'] == location)].copy()
    if df.empty:
        raise ValueError(f"No data available for product: {product_name} in {location}")
        
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values('date', inplace=True)
    
    predictions = {}
    
    if model_type == 'linear':
        features = ['day_index', 'ma_7', 'ma_30']
        
        train_df = df.dropna(subset=features + ['price']).copy()
        if train_df.empty:
            raise ValueError("Not enough clean records to train Linear Regression.")
            
        X = train_df[features].values
        y = train_df['price'].values
        
        model = LinearRegression()
        model.fit(X, y)
        
        last_day_index = train_df['day_index'].iloc[-1]
        
        # Build a history buffer of up to 30 days to calculate moving averages recursively
        history = list(train_df['price'].values)
        if len(history) < 30:
            history = [history[0]] * (30 - len(history)) + history
        history = history[-30:]
        
        future_prices = []
        
        for step in range(1, 31):
            next_day_idx = last_day_index + step
            current_ma_7 = np.mean(history[-7:])
            current_ma_30 = np.mean(history[-30:])
            
            # Predict the next day's price
            pred_price = model.predict([[next_day_idx, current_ma_7, current_ma_30]])[0]
            future_prices.append(pred_price)
            
            # Update the queue for next iteration
            history.append(pred_price)
            history.pop(0)  # maintain length 30
            
        predictions = {
            'tomorrow': round(float(future_prices[0]), 2),
            '3_days': round(float(future_prices[2]), 2),
            '7_days': round(float(future_prices[6]), 2),
            '30_days': round(float(future_prices[29]), 2)
        }
        
    elif model_type == 'arima':
        y = df['price'].values
        
        try:
            # simple autoregressive integrated moving average (ARIMA) base order
            model = ARIMA(y, order=(5, 1, 0))
            fitted = model.fit()
            
            # Forecast exactly 30 steps into the future
            forecasts = fitted.forecast(steps=30)
            
            predictions = {
                'tomorrow': round(float(forecasts[0]), 2),
                '3_days': round(float(forecasts[2]), 2),
                '7_days': round(float(forecasts[6]), 2),
                '30_days': round(float(forecasts[29]), 2)
            }
        except Exception as e:
            print(f"Error training ARIMA model safely: {e}")
            predictions = {
                'tomorrow': None,
                '3_days': None,
                '7_days': None,
                '30_days': None
            }
    else:
        raise ValueError("model_type must be exactly 'linear' or 'arima'")
        
    return predictions

def get_location_comparison(product_name, model_type='linear'):
    """Iterates across the 4 major cities to generate a side-by-side array of forecasts."""
    locations = ["Chennai", "Coimbatore", "Bangalore", "Mumbai"]
    comparison = {}
    
    for loc in locations:
        try:
            loc_preds = predict_prices(product_name, location=loc, model_type=model_type)
            comparison[loc] = loc_preds
        except Exception as e:
            comparison[loc] = {"error": str(e)}
            
    return comparison

if __name__ == "__main__":
    product = 'Tomato'
    print(f"Testing ML Multi-City Baseline for {product}...")
    try:
        results = get_location_comparison(product, model_type='linear')
        for loc, data in results.items():
            print(f"\nLocation: {loc}")
            print(f"Predictions: {data}")
    except Exception as e:
        print(f"Test failed: {e}")
