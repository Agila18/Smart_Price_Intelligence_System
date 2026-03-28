import os
import time
import random
import requests
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime, timedelta

USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/113.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/113.0',
    'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/112.0.0.0 Safari/537.36'
]

def scrape_bigbasket():
    """Attempt to scrape BigBasket. Will likely fail or yield empty due to client-side rendering."""
    headers = {
        'User-Agent': random.choice(USER_AGENTS),
        'Accept-Language': 'en-US,en;q=0.9',
    }
    
    url = 'https://www.bigbasket.com/product/all/'
    try:
        response = requests.get(url, headers=headers, timeout=10)
        time.sleep(2)  # Generous delay of 2 seconds
        
        if response.status_code != 200:
            return None
            
        soup = BeautifulSoup(response.text, 'html.parser')
        
        products = []
        # Attempt to find item elements using generic scraping tactics
        items = soup.find_all('div', class_='prod-name') 
        
        for item in items:
            name_el = item.find('a')
            if not name_el: continue
            
            products.append({
                 'date': datetime.now().strftime('%Y-%m-%d'),
                 'product_name': name_el.text.strip(),
                 'price': 0.0, # Placeholder
                 'unit': '1 pc',
                 'category': 'Unknown',
                 'location': 'Online'
            })
            
        if not products:
            return None
            
        return pd.DataFrame(products)
        
    except Exception as e:
        print(f"Scrape attempt failed: {e}")
        return None

def generate_mock_data():
    """Generates 90 days of fallback simulated product data."""
    print("Generating fallback mock data for 90 days...")
    products_info = [
        {"name": "Tomato", "base_price": 30.0, "volatility": 2.5, "unit": "1 kg", "category": "Vegetables"},
        {"name": "Onion", "base_price": 40.0, "volatility": 3.0, "unit": "1 kg", "category": "Vegetables"},
        {"name": "Milk", "base_price": 60.0, "volatility": 0.5, "unit": "1 L", "category": "Dairy"},
        {"name": "Maggi", "base_price": 14.0, "volatility": 0.0, "unit": "70 g", "category": "Snacks"},
        {"name": "Carrot", "base_price": 50.0, "volatility": 2.0, "unit": "1 kg", "category": "Vegetables"}
    ]
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=90)
    
    data = []
    
    locations = ["Chennai", "Coimbatore", "Bangalore", "Mumbai"]
    
    for product in products_info:
        # Give each product a separate baseline track per city for realism
        for loc in locations:
            # Different base price modifications per city to simulate regional dynamics
            city_multiplier = {"Mumbai": 1.15, "Bangalore": 1.10, "Chennai": 1.0, "Coimbatore": 0.95}
            current_price = product["base_price"] * city_multiplier[loc]
            
            for day in range(91):
                current_date = start_date + timedelta(days=day)
                
                # Simulate price walk (fluctuation)
                if product["volatility"] > 0:
                    change = random.uniform(-product["volatility"], product["volatility"])
                    current_price += change
                
                # Maintain sensible prices based on base price bounds
                min_price = product["base_price"] * 0.5 * city_multiplier[loc]
                current_price = max(current_price, min_price)
                
                data.append({
                    "date": current_date.strftime("%Y-%m-%d"),
                    "product_name": product["name"],
                    "price": round(current_price, 2),
                    "unit": product["unit"],
                    "category": product["category"],
                    "location": loc
                })
            
    return pd.DataFrame(data)

def main():
    print("Starting data pipeline...")
    df = scrape_bigbasket()
    
    if df is None or df.empty:
        print("Scraping returned no data (likely due to JS rendering blocking standard requests). Falling back to mock generator.")
        df = generate_mock_data()
    else:
        print(f"Scraping successful. Retrieved {len(df)} products.")
        
    # Ensure data directory exists relative to this script
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    os.makedirs(data_dir, exist_ok=True)
    
    csv_path = os.path.join(data_dir, 'prices.csv')
    df.to_csv(csv_path, index=False)
    print(f"Data successfully saved to {csv_path}")

if __name__ == "__main__":
    main()
