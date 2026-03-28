import os
import pandas as pd
import numpy as np

def clean_and_engineer_features():
    # Setup paths relative to the script location
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    input_csv = os.path.join(base_dir, 'data', 'prices.csv')
    output_csv = os.path.join(base_dir, 'data', 'prices_clean.csv')
    
    if not os.path.exists(input_csv):
        print(f"Error: Could not find inputs at {input_csv}")
        return
        
    print(f"Loading data from {input_csv}...")
    df = pd.read_csv(input_csv)
    
    print("Cleaning price column...")
    # Convert price column to string, strip rupees symbol, commas and convert to float
    df['price'] = df['price'].astype(str).str.replace('₹', '', regex=False)
    df['price'] = df['price'].str.replace(',', '', regex=False)
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    
    print("Dropping duplicates...")
    df.drop_duplicates(inplace=True)
    
    # Ensure correct datetime parsing
    df['date'] = pd.to_datetime(df['date'])
    
    # Sort values correctly to ensure chronological time-series logic per city
    df.sort_values(by=['location', 'product_name', 'date'], inplace=True)
    
    print("Handling missing values...")
    # Forward-fill missing prices per product and location
    df['price'] = df.groupby(['location', 'product_name'])['price'].ffill()
    df['price'] = df.groupby(['location', 'product_name'])['price'].bfill()
    
    print("Engineering time-series features...")
    # 1. day_index (integer from first recorded date per product/location)
    first_dates = df.groupby(['location', 'product_name'])['date'].transform('min')
    df['day_index'] = (df['date'] - first_dates).dt.days
    
    # 2. 7-day moving average
    df['ma_7'] = df.groupby(['location', 'product_name'])['price'].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    ).round(2)
    
    # 3. 30-day moving average
    df['ma_30'] = df.groupby(['location', 'product_name'])['price'].transform(
        lambda x: x.rolling(30, min_periods=1).mean()
    ).round(2)
    
    # 4. Rolling standard deviation (7-day window)
    df['std_7'] = df.groupby(['location', 'product_name'])['price'].transform(
        lambda x: x.rolling(7, min_periods=1).std()
    ).fillna(0).round(3)
    
    # 5. Day of week (0=Monday, 6=Sunday)
    df['day_of_week'] = df['date'].dt.dayofweek
    
    # Convert date back to string format for consistent CSV saving
    df['date'] = df['date'].dt.strftime('%Y-%m-%d')
    
    print(f"Saving cleaned dataset to {output_csv}...")
    df.to_csv(output_csv, index=False)
    print("Data processed perfectly into ML features!")

if __name__ == "__main__":
    clean_and_engineer_features()
