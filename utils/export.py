import os
import io
import pandas as pd
from datetime import datetime

def generate_report_csv(product_name, location, predictions_dict, trend, volatility, recommendation, explanation):
    """
    Generate a downloadable CSV report combining current data, predictions, and intelligence.
    Returns a CSV string ready for st.download_button.
    """
    rows = []
    
    # Prediction rows
    for horizon, price in predictions_dict.items():
        rows.append({
            'Section': 'Forecast',
            'Metric': f'Predicted Price ({horizon})',
            'Value': f'₹{price:.2f}' if price else 'N/A'
        })
    
    # Intelligence rows
    rows.append({'Section': 'Intelligence', 'Metric': 'Trend Direction', 'Value': trend})
    rows.append({'Section': 'Intelligence', 'Metric': 'Volatility Level', 'Value': volatility})
    rows.append({'Section': 'Intelligence', 'Metric': 'Recommendation', 'Value': recommendation})
    rows.append({'Section': 'Intelligence', 'Metric': 'AI Explanation', 'Value': explanation})
    
    # Metadata
    rows.append({'Section': 'Metadata', 'Metric': 'Product', 'Value': product_name})
    rows.append({'Section': 'Metadata', 'Metric': 'Location', 'Value': location})
    rows.append({'Section': 'Metadata', 'Metric': 'Report Generated', 'Value': datetime.now().strftime('%Y-%m-%d %H:%M:%S')})
    
    report_df = pd.DataFrame(rows)
    return report_df.to_csv(index=False)
