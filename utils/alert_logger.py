import os
import pandas as pd
from datetime import datetime

def log_alert(product_name, location, spike_pct, alert_message):
    """Persist a triggered spike alert to data/alerts_log.csv with a timestamp."""
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    log_path = os.path.join(base_dir, 'data', 'alerts_log.csv')
    
    new_row = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'product_name': product_name,
        'location': location,
        'spike_pct': round(spike_pct, 2),
        'alert_message': alert_message
    }
    
    new_df = pd.DataFrame([new_row])
    
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
        
    combined.to_csv(log_path, index=False)

def get_alert_history(limit=50):
    """Return the most recent alerts from the log."""
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    log_path = os.path.join(base_dir, 'data', 'alerts_log.csv')
    
    if not os.path.exists(log_path):
        return pd.DataFrame()
        
    df = pd.read_csv(log_path)
    return df.tail(limit).sort_values('timestamp', ascending=False)
