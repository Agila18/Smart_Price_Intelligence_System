import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def classify_trend(predictions):
    """
    Classify the overarching 30-day forecast trend based on linear slope.
    predictions: list of 30 numerical predicted prices
    """
    if not predictions or len(predictions) < 2:
        return 'unknown'
        
    # Calculate simple slope using first and last prediction
    start_price = predictions[0]
    end_price = predictions[-1]
    
    pct_change = (end_price - start_price) / start_price
    
    if pct_change > 0.05:
        return 'increasing'
    elif pct_change < -0.05:
        return 'decreasing'
    else:
        return 'stable'

def calculate_volatility(historical_prices):
    """
    Determine price stability using recent rolling standard deviation.
    historical_prices: list or pandas Series of historical prices
    """
    if len(historical_prices) < 7:
        return 'unknown'
        
    # Use pandas to get the std of the last 30 days
    recent_prices = pd.Series(historical_prices[-30:])
    std_dev = recent_prices.std()
    mean_price = recent_prices.mean()
    
    if mean_price == 0:
        return 'unknown'
        
    coefficient_of_variation = std_dev / mean_price
    
    if coefficient_of_variation < 0.05:
        return 'low'
    elif coefficient_of_variation < 0.15:
        return 'medium'
    else:
        return 'high'

def recommend(current_price, predictions):
    """
    Generate an actionable BUY NOW or WAIT recommendation.
    """
    if not predictions:
        return 'WAIT', "Insufficient forecast data to make a recommendation."
        
    # Look at the price 7 days from now
    target_idx = min(6, len(predictions) - 1)
    future_price = predictions[target_idx]
    
    pct_change = (future_price - current_price) / current_price
    
    if pct_change >= 0.05:
        # Price is going up, buy now before it does
        return 'BUY NOW', f"Price expected to rise by {pct_change*100:.1f}% in the next 7 days."
    elif pct_change <= -0.05:
        # Price is going down, wait for the drop
        return 'WAIT', f"Price expected to drop by {abs(pct_change)*100:.1f}% in the next 7 days."
    else:
        return 'WAIT', "Prices are expected to remain stable. No rush to buy."

def detect_spike(predictions, threshold=0.15):
    """
    Alert if prices are predicted to aggressively spike in the short term.
    """
    if len(predictions) < 3:
        return None
        
    current_price = predictions[0]
    day_2_price = predictions[2]
    
    pct_change = (day_2_price - current_price) / current_price
    
    if pct_change >= threshold:
        return f"URGENT: Price predicted to spike by {pct_change*100:.1f}% in 48 hours!"
        
    return None

def detect_seasonal_pattern(df, product_name):
    """
    Check historical data for recurring monthly patterns relative to baseline.
    """
    if df.empty or 'date' not in df.columns or 'price' not in df.columns:
        return "Insufficient historical data for seasonal analysis."
        
    # Filter for product
    prod_data = df[df['product_name'] == product_name].copy()
    if prod_data.empty:
        return f"No historical reference for {product_name}."
        
    prod_data['date'] = pd.to_datetime(prod_data['date'])
    prod_data['month'] = prod_data['date'].dt.month
    
    # Needs at least 60 days to even attempt a basic seasonal approximation
    if len(prod_data) < 60:
         return "Building historical profile (Needs more data for seasonality)."
         
    current_month = datetime.now().month
    
    # Calculate overall average vs current month average
    overall_avg = prod_data['price'].mean()
    
    month_data = prod_data[prod_data['month'] == current_month]
    if month_data.empty:
        return "Not enough data for the current month."
        
    month_avg = month_data['price'].mean()
    
    pct_diff = (month_avg - overall_avg) / overall_avg
    
    month_name = datetime.now().strftime('%B')
    if pct_diff > 0.10:
        return f"Historically, {product_name} runs {pct_diff*100:.1f}% more expensive in {month_name}."
    elif pct_diff < -0.10:
        return f"{month_name} is historically a cheap month for {product_name} ({abs(pct_diff)*100:.1f}% below average). Good time to stock up!"
    else:
        return f"Typical pricing expected for {month_name}."


# ==============================================================
# ADVANCED INTELLIGENCE SIGNALS
# ==============================================================

def price_percentile(product_name, location, current_price, df):
    """
    Where does today's price sit in the historical distribution?
    Returns a human-readable percentile string.
    """
    prod_data = df[(df['product_name'] == product_name) & (df['location'] == location)]
    if prod_data.empty or len(prod_data) < 7:
        return "Insufficient historical data for percentile analysis."

    prices = prod_data['price'].values
    percentile = float(np.sum(prices <= current_price) / len(prices) * 100)
    percentile = round(percentile, 1)

    if percentile >= 90:
        context = "near its historical high"
    elif percentile >= 75:
        context = "above average"
    elif percentile >= 50:
        context = "around its median"
    elif percentile >= 25:
        context = "below average"
    else:
        context = "near its historical low"

    return f"Price is at the {percentile:.0f}th percentile — {context}."


def days_since_last_low(product_name, location, df):
    """
    How many days ago was the price at its recent 30-day minimum?
    """
    prod_data = df[(df['product_name'] == product_name) & (df['location'] == location)].copy()
    if prod_data.empty or len(prod_data) < 7:
        return "Not enough data to determine last price low."

    prod_data['date'] = pd.to_datetime(prod_data['date'])
    prod_data.sort_values('date', inplace=True)

    # Look at last 30 data points
    recent = prod_data.tail(30)
    min_idx = recent['price'].idxmin()
    min_date = recent.loc[min_idx, 'date']
    min_price = recent.loc[min_idx, 'price']
    today = prod_data['date'].max()

    days_ago = (today - min_date).days

    if days_ago == 0:
        return f"Today's price ₹{min_price:.2f} is the 30-day low! Great time to buy."
    elif days_ago <= 3:
        return f"Price was at its 30-day low ₹{min_price:.2f} just {days_ago} day(s) ago — still near the bottom."
    else:
        return f"Last 30-day low of ₹{min_price:.2f} was {days_ago} days ago."


def predict_best_buy_window(predictions_30_day):
    """
    Scan 30-day predictions and return the optimal purchase day.

    Args:
        predictions_30_day: list of 30 predicted prices (index 0 = tomorrow)
    """
    if not predictions_30_day or len(predictions_30_day) < 2:
        return "Not enough forecast data to identify a buy window."

    min_idx = int(np.argmin(predictions_30_day))
    min_price = predictions_30_day[min_idx]
    target_date = (datetime.now() + timedelta(days=min_idx + 1)).strftime('%B %d')

    if min_idx == 0:
        return f"Best time to buy: Tomorrow (₹{min_price:.2f}) — prices only go up from here."
    elif min_idx <= 3:
        return f"Best time to buy: in {min_idx + 1} days, around {target_date} (₹{min_price:.2f})."
    else:
        return f"Best time to buy: in {min_idx + 1} days, around {target_date} (₹{min_price:.2f}). Consider waiting."


def category_rank(product_name, category, df):
    """
    Rank a product within its category by 30-day price increase %.
    Returns a human-readable rank string.
    """
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    max_date = df['date'].max()
    cutoff = max_date - timedelta(days=30)

    cat_data = df[(df['category'] == category) & (df['date'] >= cutoff)]
    if cat_data.empty:
        return "Not enough category data for ranking."

    product_changes = {}
    for prod, grp in cat_data.groupby('product_name'):
        grp = grp.sort_values('date')
        if len(grp) >= 2:
            start = grp['price'].iloc[0]
            end = grp['price'].iloc[-1]
            if start > 0:
                product_changes[prod] = ((end - start) / start) * 100

    if product_name not in product_changes:
        return f"Not enough data to rank {product_name} within {category}."

    # Sort by increase % descending
    ranked = sorted(product_changes.items(), key=lambda x: x[1], reverse=True)
    total = len(ranked)
    position = next(i + 1 for i, (name, _) in enumerate(ranked) if name == product_name)
    change_pct = product_changes[product_name]

    ordinal = lambda n: f"{n}{'th' if 11<=n<=13 else {1:'st',2:'nd',3:'rd'}.get(n%10,'th')}"

    if position <= 3:
        tone = "⚠️ One of the steepest increases"
    elif position <= total // 2:
        tone = "Above-average increase"
    else:
        tone = "Relatively stable compared to peers"

    return f"Rank {position} of {total} in {category} — {ordinal(position)} highest increase ({change_pct:+.1f}%). {tone}."


def cross_city_arbitrage(product_name, df):
    """
    Find which city currently has the lowest price for this product.
    Returns a formatted arbitrage insight string.
    """
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    latest_date = df['date'].max()

    latest = df[(df['product_name'] == product_name) & (df['date'] == latest_date)]
    if latest.empty:
        return f"No cross-city data available for {product_name}."

    prices_by_city = {}
    for _, row in latest.iterrows():
        prices_by_city[row['location']] = round(float(row['price']), 2)

    if len(prices_by_city) < 2:
        return "Need at least 2 cities for comparison."

    cheapest = min(prices_by_city, key=prices_by_city.get)
    costliest = max(prices_by_city, key=prices_by_city.get)

    savings = prices_by_city[costliest] - prices_by_city[cheapest]
    pct_savings = (savings / prices_by_city[costliest]) * 100

    city_str = " | ".join(f"{c}: ₹{p:.2f}" for c, p in sorted(prices_by_city.items(), key=lambda x: x[1]))

    return (f"🏆 Cheapest in **{cheapest}** at ₹{prices_by_city[cheapest]:.2f} — "
            f"save ₹{savings:.2f} ({pct_savings:.1f}%) vs {costliest}. [{city_str}]")

