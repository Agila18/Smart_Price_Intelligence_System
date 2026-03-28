import os
import pandas as pd
import numpy as np
from datetime import timedelta

def compute_inflation(df=None, period_days=30):
    """
    Calculate a weighted average price increase across all products
    as a single 'inflation index' percentage over the given period.
    """
    if df is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        clean_csv = os.path.join(base_dir, 'data', 'prices_clean.csv')
        if not os.path.exists(clean_csv):
            return {'index': 0, 'detail': []}
        df = pd.read_csv(clean_csv)
        
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    max_date = df['date'].max()
    period_start = max_date - timedelta(days=period_days)
    
    recent = df[df['date'] >= period_start]
    
    product_changes = []
    for prod, grp in recent.groupby('product_name'):
        grp = grp.sort_values('date')
        if len(grp) < 2:
            continue
        start_price = grp['price'].iloc[0]
        end_price = grp['price'].iloc[-1]
        if start_price > 0:
            pct = ((end_price - start_price) / start_price) * 100
            product_changes.append({
                'product': prod,
                'start_price': round(start_price, 2),
                'end_price': round(end_price, 2),
                'change_pct': round(pct, 2)
            })
            
    if not product_changes:
        return {'index': 0, 'detail': []}
        
    avg_inflation = round(sum(p['change_pct'] for p in product_changes) / len(product_changes), 2)
    
    return {
        'index': avg_inflation,
        'period_days': period_days,
        'products_tracked': len(product_changes),
        'detail': sorted(product_changes, key=lambda x: x['change_pct'], reverse=True)
    }

def get_inflation_timeline(df=None, window=7):
    """
    Return a rolling inflation index time-series for sparkline charting.
    Computes a rolling average of daily price changes across all products.
    """
    if df is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        clean_csv = os.path.join(base_dir, 'data', 'prices_clean.csv')
        if not os.path.exists(clean_csv):
            return pd.DataFrame()
        df = pd.read_csv(clean_csv)
        
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # Compute daily average price across all products
    daily_avg = df.groupby('date')['price'].mean().reset_index()
    daily_avg.columns = ['date', 'avg_price']
    daily_avg.sort_values('date', inplace=True)
    
    # Compute rolling % change
    daily_avg['pct_change'] = daily_avg['avg_price'].pct_change() * 100
    daily_avg['rolling_inflation'] = daily_avg['pct_change'].rolling(window=window, min_periods=1).mean().round(3)
    
    return daily_avg.dropna(subset=['rolling_inflation'])
