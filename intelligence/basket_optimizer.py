import os
import pandas as pd

def optimize_basket(items, locations=None):
    """
    Given a shopping list of product names, find the cheapest city for each item
    and the single cheapest city overall.
    
    Args:
        items: list of product name strings, e.g. ['Tomato', 'Onion', 'Milk']
        locations: optional list of cities to compare. Defaults to all available.
        
    Returns:
        dict with keys: 'per_item' (list of dicts), 'best_city', 'total_cost_by_city',
        'max_savings'
    """
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    clean_csv = os.path.join(base_dir, 'data', 'prices_clean.csv')
    
    if not os.path.exists(clean_csv):
        return {'error': 'No cleaned data available.'}
        
    df = pd.read_csv(clean_csv)
    df['date'] = pd.to_datetime(df['date'])
    
    if locations is None:
        locations = df['location'].unique().tolist()
    
    # Get most recent price per product per location
    latest_date = df['date'].max()
    latest = df[df['date'] == latest_date]
    
    per_item = []
    city_totals = {loc: 0.0 for loc in locations}
    
    for item in items:
        item_data = latest[latest['product_name'] == item]
        
        if item_data.empty:
            per_item.append({
                'product': item,
                'cheapest_city': 'N/A',
                'cheapest_price': None,
                'prices': {}
            })
            continue
            
        prices_by_city = {}
        for loc in locations:
            loc_row = item_data[item_data['location'] == loc]
            if not loc_row.empty:
                price = round(float(loc_row['price'].iloc[0]), 2)
                prices_by_city[loc] = price
                city_totals[loc] += price
                
        if prices_by_city:
            cheapest_city = min(prices_by_city, key=prices_by_city.get)
            cheapest_price = prices_by_city[cheapest_city]
        else:
            cheapest_city = 'N/A'
            cheapest_price = None
            
        per_item.append({
            'product': item,
            'cheapest_city': cheapest_city,
            'cheapest_price': cheapest_price,
            'prices': prices_by_city
        })
    
    # Determine overall best city
    valid_totals = {k: round(v, 2) for k, v in city_totals.items() if v > 0}
    
    if valid_totals:
        best_city = min(valid_totals, key=valid_totals.get)
        worst_city = max(valid_totals, key=valid_totals.get)
        max_savings = round(valid_totals[worst_city] - valid_totals[best_city], 2)
    else:
        best_city = 'N/A'
        max_savings = 0
        
    return {
        'per_item': per_item,
        'best_city': best_city,
        'total_cost_by_city': valid_totals,
        'max_savings': max_savings
    }

def calculate_savings(basket_result):
    """Formatted savings summary string from optimize_basket output."""
    if 'error' in basket_result:
        return basket_result['error']
        
    best = basket_result['best_city']
    savings = basket_result['max_savings']
    totals = basket_result['total_cost_by_city']
    
    if best == 'N/A':
        return "Not enough data to calculate savings."
        
    summary = f"🏆 **{best}** is the cheapest city for your basket (Total: ₹{totals[best]:.2f}).\n"
    summary += f"💰 You save up to **₹{savings:.2f}** compared to the most expensive city.\n\n"
    summary += "| City | Total Cost |\n|---|---|\n"
    for city, total in sorted(totals.items(), key=lambda x: x[1]):
        marker = " ✅" if city == best else ""
        summary += f"| {city}{marker} | ₹{total:.2f} |\n"
        
    return summary
