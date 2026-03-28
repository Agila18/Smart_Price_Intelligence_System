import schedule
import time
import os
import pandas as pd
from datetime import datetime

# Import the scraper functions
from scraper import scrape_bigbasket, generate_mock_data

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
CSV_PATH = os.path.join(DATA_DIR, 'prices.csv')
LOG_PATH = os.path.join(DATA_DIR, 'scrape_log.txt')

def job():
    print(f"[{datetime.now()}] Running daily scheduled scraper...")
    
    try:
        # Run the scraper
        df = scrape_bigbasket()
        if df is None or df.empty:
            print("Scraping failed or yielded no data. Falling back to mock generator.")
            df = generate_mock_data()
            
        # Append without duplicates
        if os.path.exists(CSV_PATH):
            existing_df = pd.read_csv(CSV_PATH)
            combined_df = pd.concat([existing_df, df])
            
            # Drop duplicates based on date and product name
            combined_df.drop_duplicates(subset=['date', 'product_name'], keep='last', inplace=True)
            
            # Sort chronologically
            combined_df.sort_values(by=['date', 'product_name'], ascending=[False, True], inplace=True)
            combined_df.to_csv(CSV_PATH, index=False)
            
            added_rows = len(combined_df) - len(existing_df)
        else:
            df.to_csv(CSV_PATH, index=False)
            added_rows = len(df)
            
        # Log the run
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_msg = f"{timestamp} - Run successful. Appended {max(0, added_rows)} new unique records.\n"
        
        with open(LOG_PATH, 'a') as f:
            f.write(log_msg)
            
        print(log_msg.strip())
        
    except Exception as e:
        error_msg = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - Run failed: {str(e)}\n"
        print(error_msg.strip())
        with open(LOG_PATH, 'a') as f:
            f.write(error_msg)

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    
    print("Initializing Scheduler...")
    
    # Schedule to run every day at 8 AM
    schedule.every().day.at("08:00").do(job)
    
    print(f"Scheduler started. Next run scheduled for {schedule.next_run()}")
    
    # Infinite loop to keep the scheduler running
    while True:
        schedule.run_pending()
        time.sleep(60) # Sleep 1 minute between checks

if __name__ == "__main__":
    main()
