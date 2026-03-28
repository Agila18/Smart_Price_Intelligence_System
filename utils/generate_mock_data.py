"""
Generate 180 days of realistic mock price data for 90+ products across 4 Indian cities.

Category-specific pricing rules:
  - Grocery:     High weekly variance (±15%), seasonal spikes, +0.3%/week inflation
  - Electronics: Slow decay (-0.2%/week), flash sale drops (-20% for 2 days every ~30 days)
  - Fashion:     Seasonal markdown (-30% every ~45 days), size/variant noise
  - Kitchen:     Stable + festive season spike (+15% in Oct-Nov)
  - Health:      Steady upward trend (+0.4%/week)
  - Home & Decor: Stable + festive spike (+15% Oct-Nov)
  - Smart Home:  Slow decay (-0.1%/week) as tech commoditizes
  - Travel:      Spikes before holiday windows (Apr-May, December)
"""

import os
import csv
import random
import math
from datetime import datetime, timedelta

# ============================================================
# CITY MULTIPLIERS
# ============================================================
CITY_MULTIPLIERS = {
    'Chennai':    1.00,
    'Coimbatore': 0.92,
    'Bangalore':  1.06,
    'Mumbai':     1.12
}
CITIES = list(CITY_MULTIPLIERS.keys())
DAYS = 180

# ============================================================
# PRODUCT CATALOGUE
# ============================================================

PRODUCTS = {
    # ---- GROCERY ----
    'Tomato':         {'base': 30,   'unit': 'kg',     'cat': 'Grocery'},
    'Onion':          {'base': 35,   'unit': 'kg',     'cat': 'Grocery'},
    'Carrot':         {'base': 40,   'unit': 'kg',     'cat': 'Grocery'},
    'Milk':           {'base': 54,   'unit': 'litre',  'cat': 'Grocery'},
    'Paneer':         {'base': 320,  'unit': 'kg',     'cat': 'Grocery'},
    'Cooking Oil':    {'base': 160,  'unit': 'litre',  'cat': 'Grocery'},
    'Rice':           {'base': 55,   'unit': 'kg',     'cat': 'Grocery'},
    'Maggi':          {'base': 14,   'unit': 'pack',   'cat': 'Grocery'},
    'Diapers':        {'base': 899,  'unit': 'pack',   'cat': 'Grocery'},
    'Coffee Beans':   {'base': 450,  'unit': 'kg',     'cat': 'Grocery'},
    'Dry Fruits':     {'base': 680,  'unit': 'kg',     'cat': 'Grocery'},
    'Detergent Pods': {'base': 349,  'unit': 'pack',   'cat': 'Grocery'},

    # ---- ELECTRONICS ----
    'USB-C Charger':       {'base': 799,  'unit': 'piece', 'cat': 'Electronics'},
    'Power Bank':          {'base': 1299, 'unit': 'piece', 'cat': 'Electronics'},
    'TWS Earbuds':         {'base': 1999, 'unit': 'piece', 'cat': 'Electronics'},
    'Smartwatch':          {'base': 3499, 'unit': 'piece', 'cat': 'Electronics'},
    'Phone Case':          {'base': 299,  'unit': 'piece', 'cat': 'Electronics'},
    'Screen Protector':    {'base': 199,  'unit': 'piece', 'cat': 'Electronics'},
    'USB Hub':             {'base': 899,  'unit': 'piece', 'cat': 'Electronics'},
    'Wireless Charging Pad': {'base': 999, 'unit': 'piece', 'cat': 'Electronics'},

    # ---- FASHION ----
    'Polo T-Shirt':    {'base': 699,  'unit': 'piece', 'cat': 'Fashion'},
    'Oversized Tee':   {'base': 599,  'unit': 'piece', 'cat': 'Fashion'},
    'Cargo Pants':     {'base': 1199, 'unit': 'piece', 'cat': 'Fashion'},
    'Track Pants':     {'base': 799,  'unit': 'piece', 'cat': 'Fashion'},
    'Athleisure Set':  {'base': 1499, 'unit': 'set',   'cat': 'Fashion'},
    'Sneakers':        {'base': 2499, 'unit': 'pair',  'cat': 'Fashion'},
    'Crocs':           {'base': 1999, 'unit': 'pair',  'cat': 'Fashion'},
    'Co-ord Set':      {'base': 1299, 'unit': 'set',   'cat': 'Fashion'},
    'Kurti':           {'base': 599,  'unit': 'piece', 'cat': 'Fashion'},
    'Printed Saree':   {'base': 1799, 'unit': 'piece', 'cat': 'Fashion'},

    # ---- KITCHEN ----
    'Air Fryer':           {'base': 4999, 'unit': 'piece', 'cat': 'Kitchen'},
    'Mixer Grinder':       {'base': 3499, 'unit': 'piece', 'cat': 'Kitchen'},
    'Electric Kettle':     {'base': 999,  'unit': 'piece', 'cat': 'Kitchen'},
    'Instant Pot':         {'base': 5999, 'unit': 'piece', 'cat': 'Kitchen'},
    'Hand Blender':        {'base': 1499, 'unit': 'piece', 'cat': 'Kitchen'},
    'Coffee Maker':        {'base': 2999, 'unit': 'piece', 'cat': 'Kitchen'},
    'Non-Stick Cookware':  {'base': 1299, 'unit': 'set',   'cat': 'Kitchen'},
    'Water Purifier':      {'base': 8999, 'unit': 'piece', 'cat': 'Kitchen'},

    # ---- HEALTH ----
    'Sunscreen':           {'base': 499,  'unit': 'tube',  'cat': 'Health'},
    'Pimple Patches':      {'base': 299,  'unit': 'pack',  'cat': 'Health'},
    'Vegan Protein Powder':{'base': 1999, 'unit': 'kg',    'cat': 'Health'},
    'Ashwagandha':         {'base': 399,  'unit': 'bottle','cat': 'Health'},
    'Resistance Bands':    {'base': 499,  'unit': 'set',   'cat': 'Health'},
    'Yoga Mat':            {'base': 799,  'unit': 'piece', 'cat': 'Health'},
    'Dumbbells':           {'base': 1299, 'unit': 'pair',  'cat': 'Health'},
    'Electric Toothbrush': {'base': 1499, 'unit': 'piece', 'cat': 'Health'},

    # ---- HOME & DECOR ----
    'Metal Wall Art':      {'base': 1299, 'unit': 'piece', 'cat': 'Home & Decor'},
    'LED Neon Sign':       {'base': 999,  'unit': 'piece', 'cat': 'Home & Decor'},
    'Storage Organizer':   {'base': 599,  'unit': 'piece', 'cat': 'Home & Decor'},
    'Artificial Plant':    {'base': 399,  'unit': 'piece', 'cat': 'Home & Decor'},
    'Cushion Cover':       {'base': 299,  'unit': 'set',   'cat': 'Home & Decor'},
    'Photo Frame':         {'base': 349,  'unit': 'piece', 'cat': 'Home & Decor'},
    'Bamboo Toothbrush':   {'base': 149,  'unit': 'pack',  'cat': 'Home & Decor'},

    # ---- SMART HOME ----
    'Smart Plug':          {'base': 699,  'unit': 'piece', 'cat': 'Smart Home'},
    'Smart Bulb':          {'base': 599,  'unit': 'piece', 'cat': 'Smart Home'},
    'WiFi Camera':         {'base': 2499, 'unit': 'piece', 'cat': 'Smart Home'},
    'Robot Vacuum':        {'base': 12999,'unit': 'piece', 'cat': 'Smart Home'},
    'Smart Door Lock':     {'base': 7999, 'unit': 'piece', 'cat': 'Smart Home'},
    'IR Remote':           {'base': 499,  'unit': 'piece', 'cat': 'Smart Home'},
    'Humidifier':          {'base': 1499, 'unit': 'piece', 'cat': 'Smart Home'},

    # ---- TRAVEL ----
    'Trolley Bag':         {'base': 2999, 'unit': 'piece', 'cat': 'Travel'},
    'Neck Pillow':         {'base': 499,  'unit': 'piece', 'cat': 'Travel'},
    'Packing Cubes':       {'base': 699,  'unit': 'set',   'cat': 'Travel'},
    'Power Strip':         {'base': 599,  'unit': 'piece', 'cat': 'Travel'},
    'Anti-Theft Backpack': {'base': 1999, 'unit': 'piece', 'cat': 'Travel'},
}

# ============================================================
# GROCERY SEASONAL MULTIPLIERS (month -> multiplier)
# ============================================================
GROCERY_SEASONAL = {
    'Tomato':  {1:0.90,2:0.92,3:1.00,4:1.25,5:1.40,6:1.35,7:1.10,8:1.05,9:0.95,10:0.88,11:0.85,12:0.88},
    'Onion':   {1:0.85,2:0.82,3:0.88,4:0.90,5:0.95,6:1.05,7:1.30,8:1.45,9:1.35,10:1.10,11:0.95,12:0.88},
    'Carrot':  {1:0.80,2:0.82,3:0.90,4:1.00,5:1.08,6:1.12,7:1.10,8:1.05,9:1.00,10:0.95,11:0.85,12:0.80},
    'Rice':    {1:1.02,2:1.03,3:1.05,4:1.06,5:1.08,6:1.10,7:1.12,8:1.10,9:1.05,10:0.95,11:0.92,12:0.93},
    'Milk':    {1:0.98,2:0.98,3:1.00,4:1.02,5:1.04,6:1.05,7:1.03,8:1.02,9:1.00,10:0.99,11:0.98,12:0.97},
    'Paneer':  {1:1.05,2:1.02,3:0.98,4:0.95,5:0.96,6:0.97,7:0.98,8:0.99,9:1.00,10:1.02,11:1.06,12:1.08},
}


# ============================================================
# PRICING ENGINE
# ============================================================
def _grocery_price(base, product_name, day_offset, month, weekday):
    """High variance, seasonal, inflationary."""
    seasonal = GROCERY_SEASONAL.get(product_name, {}).get(month, 1.0)
    inflation = 1.0 + (0.003 / 7) * day_offset          # +0.3% per week
    weekend = 1.0 + random.uniform(0.02, 0.05) if weekday >= 5 else 1.0
    noise = random.gauss(0, 0.15)                         # ±15% variance
    price = base * seasonal * inflation * weekend * (1 + noise)
    # 1% chance of supply-shock spike
    if random.random() < 0.01:
        price *= random.uniform(1.20, 1.40)
    return price


def _electronics_price(base, day_offset, _month):
    """Slow decay + flash sale drops."""
    decay = 1.0 - (0.002 / 7) * day_offset               # -0.2% per week
    noise = random.gauss(0, 0.03)
    price = base * decay * (1 + noise)
    # Flash sale: -20% for 2-day windows every ~30 days
    cycle_pos = day_offset % 30
    if cycle_pos in (14, 15):
        price *= random.uniform(0.78, 0.82)
    return price


def _fashion_price(base, day_offset, _month):
    """Seasonal markdown every ~45 days + size/variant noise."""
    noise = random.gauss(0, 0.05)                         # variant noise
    price = base * (1 + noise)
    # -30% markdown window (3 days every ~45 days)
    cycle_pos = day_offset % 45
    if cycle_pos in (30, 31, 32):
        price *= random.uniform(0.68, 0.73)
    return price


def _kitchen_home_price(base, _day_offset, month):
    """Stable baseline + festive spike in Oct-Nov."""
    noise = random.gauss(0, 0.02)
    festive = 1.15 if month in (10, 11) else 1.0
    return base * festive * (1 + noise)


def _health_price(base, day_offset, _month):
    """Steady upward trend (+0.4%/week)."""
    growth = 1.0 + (0.004 / 7) * day_offset
    noise = random.gauss(0, 0.03)
    return base * growth * (1 + noise)


def _smart_home_price(base, day_offset, _month):
    """Slow decay as tech commoditizes."""
    decay = 1.0 - (0.001 / 7) * day_offset               # -0.1% per week
    noise = random.gauss(0, 0.02)
    return base * decay * (1 + noise)


def _travel_price(base, _day_offset, month):
    """Spikes before holiday windows (Apr-May, December)."""
    noise = random.gauss(0, 0.04)
    holiday = 1.0
    if month in (4, 5):
        holiday = random.uniform(1.15, 1.30)
    elif month == 12:
        holiday = random.uniform(1.20, 1.35)
    return base * holiday * (1 + noise)


# ============================================================
# DISPATCHER
# ============================================================
CATEGORY_ENGINES = {
    'Grocery':      lambda b, p, d, m, w: _grocery_price(b, p, d, m, w),
    'Electronics':  lambda b, p, d, m, w: _electronics_price(b, d, m),
    'Fashion':      lambda b, p, d, m, w: _fashion_price(b, d, m),
    'Kitchen':      lambda b, p, d, m, w: _kitchen_home_price(b, d, m),
    'Health':       lambda b, p, d, m, w: _health_price(b, d, m),
    'Home & Decor': lambda b, p, d, m, w: _kitchen_home_price(b, d, m),
    'Smart Home':   lambda b, p, d, m, w: _smart_home_price(b, d, m),
    'Travel':       lambda b, p, d, m, w: _travel_price(b, d, m),
}


# ============================================================
# MAIN GENERATOR
# ============================================================
def generate():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    out_path = os.path.join(base_dir, 'data', 'prices.csv')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    today = datetime.now()
    start_date = today - timedelta(days=DAYS - 1)

    rows = []
    for day_offset in range(DAYS):
        current_date = start_date + timedelta(days=day_offset)
        date_str = current_date.strftime('%Y-%m-%d')
        month = current_date.month
        weekday = current_date.weekday()

        for product_name, config in PRODUCTS.items():
            base = config['base']
            unit = config['unit']
            category = config['cat']
            engine = CATEGORY_ENGINES.get(category, _kitchen_home_price)

            for city in CITIES:
                city_mult = CITY_MULTIPLIERS[city]
                raw_price = engine(base, product_name, day_offset, month, weekday)
                price = round(max(raw_price * city_mult, base * 0.4), 2)

                rows.append({
                    'date': date_str,
                    'product_name': product_name,
                    'price': price,
                    'unit': unit,
                    'category': category,
                    'location': city,
                    'base_price': base
                })

    # Write CSV
    fieldnames = ['date', 'product_name', 'price', 'unit', 'category', 'location', 'base_price']
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    product_count = len(PRODUCTS)
    print(f"✅ Generated {total:,} rows ({product_count} products × {len(CITIES)} cities × {DAYS} days)")
    print(f"📦 Products: {product_count}")
    print(f"🏙️  Cities: {', '.join(CITIES)}")
    print(f"📅 Date range: {start_date.strftime('%Y-%m-%d')} to {today.strftime('%Y-%m-%d')}")
    print(f"📁 Saved to {out_path}")


if __name__ == '__main__':
    generate()
