import os
import pandas as pd
from datetime import datetime, timedelta
import sys

# Add models to path to use lstm predictor for substitute recommendations
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(base_dir, 'models'))
try:
    from lstm import predict_prices_lstm
except ImportError:
    # Fallback if lstm fails (e.g. TF not installed yet)
    try:
        from regression import predict_prices
    except ImportError:
        pass

def analyze_category_trends():
    """
    Computes average trend direction ('Rising', 'Stable', 'Falling') per category 
    based on the last 14 days of data in prices_clean.csv.
    Returns: dict like {'Vegetables': 'Rising', 'Dairy': 'Stable'}
    """
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    clean_csv = os.path.join(base_dir, 'data', 'prices_clean.csv')
    
    if not os.path.exists(clean_csv):
        return {}
        
    df = pd.read_csv(clean_csv)
    df['date'] = pd.to_datetime(df['date'])
    
    # Filter for the last 14 days of available data
    max_date = df['date'].max()
    fourteen_days_ago = max_date - timedelta(days=14)
    recent_df = df[df['date'] >= fourteen_days_ago].copy()
    
    if recent_df.empty:
        return {}
        
    category_trends = {}
    
    # Analyze each category
    for category, grp in recent_df.groupby('category'):
        # To find category trend, we'll look at the average price change of products in it
        product_changes = []
        
        for prod_name, prod_data in grp.groupby('product_name'):
            prod_data = prod_data.sort_values('date')
            if len(prod_data) < 2:
                continue
                
            start_price = prod_data['price'].iloc[0]
            end_price = prod_data['price'].iloc[-1]
            
            if start_price > 0:
                pct_change = (end_price - start_price) / start_price
                product_changes.append(pct_change)
                
        if not product_changes:
            category_trends[category] = 'Unknown'
            continue
            
        avg_change = sum(product_changes) / len(product_changes)
        
        if avg_change > 0.03:
             category_trends[category] = 'Rising'
        elif avg_change < -0.03:
             category_trends[category] = 'Falling'
        else:
             category_trends[category] = 'Stable'
             
    return category_trends

def suggest_substitute(product_name):
    """
    Returns a cheaper alternative from the same category if the given 
    product's predicted price is rising.
    """
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    clean_csv = os.path.join(base_dir, 'data', 'prices_clean.csv')
    
    if not os.path.exists(clean_csv):
        return None
        
    df = pd.read_csv(clean_csv)
    
    # Find the target product's current category and price
    target_data = df[df['product_name'] == product_name].copy()
    if target_data.empty:
        return None
        
    target_data.sort_values('date', inplace=True)
    category = target_data['category'].iloc[-1]
    current_price = target_data['price'].iloc[-1]
    
    # Determine if the product is actually rising
    try:
        # Try to use the deep learning LSTM model first if available
        predictions = predict_prices_lstm(product_name, location="Chennai", forecast_days=7)
        future_price_target = predictions[-1]
    except Exception:
        try:
             # Fallback to linear regression
             preds = predict_prices(product_name, location="Chennai", model_type='linear')
             future_price_target = preds['7_days']
        except Exception:
             # absolute fallback, just look at the last 7 days history
             if len(target_data) >= 7:
                 start = target_data['price'].iloc[-7]
                 end = current_price
                 future_price_target = current_price * (1 + ((end - start) / start))
             else:
                 future_price_target = current_price
                 
    # Only suggest substitute if it's rising by >= 3%
    target_pct_change = (future_price_target - current_price) / current_price
    if target_pct_change < 0.03:
         return f"{product_name} price is stable or falling. No substitute needed."
         
    # Find substitutes in the same category
    category_data = df[df['category'] == category].copy()
    other_products = category_data[category_data['product_name'] != product_name]['product_name'].unique()
    
    if len(other_products) == 0:
        return f"No other products found in the {category} category to suggest as a substitute."
        
    best_substitute = None
    best_savings = 0
    
    for sub_name in other_products:
        sub_data = df[df['product_name'] == sub_name].copy()
        sub_data.sort_values('date', inplace=True)
        sub_current = sub_data['price'].iloc[-1]
        
        # We want a substitute that is inherently cheaper
        if sub_current >= current_price:
            continue
            
        # Optional: check if the substitute itself is spiking
        try:
            sub_preds = predict_prices_lstm(sub_name, forecast_days=7)
            sub_future = sub_preds[-1]
        except Exception:
            sub_future = sub_current
            
        sub_pct_change = (sub_future - sub_current) / sub_current
        
        # If the substitute is stable or dropping, and cheaper than our rising target
        if sub_pct_change < 0.05:
            savings = current_price - sub_current
            if savings > best_savings:
                best_savings = savings
                best_substitute = sub_name
                
    if best_substitute:
        return f"Consider swapping to {best_substitute}. It is currently {best_savings:.2f} cheaper and its price is not trending upwards like {product_name}."
    else:
        return f"No stable, cheaper substitute found in the {category} category right now."

if __name__ == "__main__":
    print("Testing Category Analysis:")
    print(analyze_category_trends())
    
    print("\nTesting Substitute Suggestion:")
    print("For Tomato:", suggest_substitute("Tomato"))
