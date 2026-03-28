import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate_model(product_name, location="Chennai", model_type='linear'):
    """
    Perform train/test split evaluation on the selected model.
    Returns dict with MAE, RMSE, R², MAPE.
    """
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    clean_csv = os.path.join(base_dir, 'data', 'prices_clean.csv')
    
    if not os.path.exists(clean_csv):
        return {'error': 'No cleaned data available.'}
        
    df = pd.read_csv(clean_csv)
    df = df[(df['product_name'] == product_name) & (df['location'] == location)].copy()
    
    if len(df) < 10:
        return {'error': 'Not enough data points for evaluation.'}
        
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values('date', inplace=True)
    
    # 80/20 split
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    if model_type == 'linear':
        features = ['day_index', 'ma_7', 'ma_30']
        
        train_clean = train_df.dropna(subset=features + ['price'])
        test_clean = test_df.dropna(subset=features + ['price'])
        
        if train_clean.empty or test_clean.empty:
            return {'error': 'Insufficient clean data after dropping NaN values.'}
            
        X_train = train_clean[features].values
        y_train = train_clean['price'].values
        X_test = test_clean[features].values
        y_test = test_clean['price'].values
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
    elif model_type == 'arima':
        from statsmodels.tsa.arima.model import ARIMA
        import warnings
        warnings.filterwarnings('ignore')
        
        y_train = train_df['price'].values
        y_test = test_df['price'].values
        
        try:
            arima_model = ARIMA(y_train, order=(5, 1, 0))
            fitted = arima_model.fit()
            y_pred = fitted.forecast(steps=len(y_test))
        except Exception as e:
            return {'error': f'ARIMA evaluation failed: {str(e)}'}
    else:
        return {'error': f'Unsupported model_type: {model_type}'}
    
    # Calculate metrics
    mae = round(float(mean_absolute_error(y_test, y_pred)), 3)
    rmse = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 3)
    r2 = round(float(r2_score(y_test, y_pred)), 4)
    
    # MAPE (Mean Absolute Percentage Error)
    non_zero_mask = y_test != 0
    if non_zero_mask.any():
        mape = round(float(np.mean(np.abs((y_test[non_zero_mask] - y_pred[non_zero_mask]) / y_test[non_zero_mask])) * 100), 2)
    else:
        mape = None
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'mape': mape,
        'test_size': len(y_test),
        'actual': y_test.tolist(),
        'predicted': y_pred.tolist()
    }
