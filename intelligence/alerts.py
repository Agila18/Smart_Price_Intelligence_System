"""
Comprehensive Alert & Notification System
==========================================
- check_all_alerts()     — scans all products for 4 alert types
- send_email_alert()     — HTML email via Gmail SMTP
- log_alert()            — persistent CSV logging
- AlertDashboard class   — analytics on alert history
"""

import os
import sys
import csv
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
LOG_PATH = os.path.join(BASE_DIR, 'data', 'alerts_log.csv')

# Try to load .env credentials
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, '.env'))
except ImportError:
    pass  # python-dotenv not installed — credentials must be set as env vars


# =================================================================
# 1. ALERT SCANNER
# =================================================================

def check_all_alerts(predictor, df, threshold=0.15):
    """
    Scan all products for 4 types of alerts.
    
    Args:
        predictor: PricePredictor instance (from models/predictor.py)
        df: Full cleaned DataFrame
        threshold: spike % threshold (default 15%)

    Returns:
        list of alert dicts: {product, location, alert_type, message, severity}
    """
    alerts = []
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    latest_date = df['date'].max()

    pairs = df.groupby(['product_name', 'location']).size().reset_index()[['product_name', 'location']]

    for _, row in pairs.iterrows():
        product = row['product_name']
        location = row['location']

        prod_data = df[(df['product_name'] == product) & (df['location'] == location)].sort_values('date')
        if prod_data.empty or len(prod_data) < 7:
            continue

        current_price = float(prod_data['price'].iloc[-1])

        # Get predictions
        try:
            pred_result = predictor.predict(product, location, model_type='linear')
            if 'error' in pred_result:
                continue
        except Exception:
            continue

        tmr = pred_result.get('tomorrow', current_price)
        d3 = pred_result.get('day_3', current_price)
        d7 = pred_result.get('day_7', current_price)

        # --- ALERT TYPE 1: SPIKE ---
        pct_d3 = ((d3 - current_price) / current_price) if current_price > 0 else 0
        if pct_d3 >= threshold:
            alerts.append({
                'product': product,
                'location': location,
                'alert_type': 'spike',
                'message': f"⚠️ {product} in {location}: +{pct_d3*100:.1f}% spike expected in 3 days (₹{current_price:.0f} → ₹{d3:.0f})",
                'severity': 'critical' if pct_d3 >= 0.25 else 'high'
            })

        # --- ALERT TYPE 2: BEST BUY WINDOW ---
        pct_d7 = ((d7 - current_price) / current_price) if current_price > 0 else 0
        if pct_d7 <= -0.05:
            alerts.append({
                'product': product,
                'location': location,
                'alert_type': 'best_buy_window',
                'message': f"💰 {product} in {location}: Price dropping {abs(pct_d7)*100:.1f}% in 7 days — wait to buy!",
                'severity': 'medium'
            })

        # --- ALERT TYPE 3: ALL-TIME HIGH ---
        hist_max = float(prod_data['price'].max())
        if current_price >= hist_max * 0.98:
            alerts.append({
                'product': product,
                'location': location,
                'alert_type': 'all_time_high',
                'message': f"📈 {product} in {location}: Price at ₹{current_price:.0f} — near all-time high of ₹{hist_max:.0f}",
                'severity': 'high'
            })

        # --- ALERT TYPE 4: FLASH DROP ---
        if len(prod_data) >= 2:
            yesterday_price = float(prod_data['price'].iloc[-2])
            daily_drop = ((current_price - yesterday_price) / yesterday_price) if yesterday_price > 0 else 0
            if daily_drop <= -0.10:
                alerts.append({
                    'product': product,
                    'location': location,
                    'alert_type': 'flash_drop',
                    'message': f"🔥 {product} in {location}: Flash drop of {abs(daily_drop)*100:.1f}% today! (₹{yesterday_price:.0f} → ₹{current_price:.0f})",
                    'severity': 'medium'
                })

    return alerts


# =================================================================
# 2. EMAIL NOTIFICATION
# =================================================================

def send_email_alert(alerts, recipient_email):
    """
    Send a formatted HTML email summary of triggered alerts.
    
    Requires env vars: SMTP_EMAIL, SMTP_PASSWORD
    Uses Gmail SMTP by default. Set SMTP_HOST/SMTP_PORT to override.
    
    Returns: (success: bool, message: str)
    """
    sender_email = os.getenv('SMTP_EMAIL')
    sender_password = os.getenv('SMTP_PASSWORD')
    smtp_host = os.getenv('SMTP_HOST', 'smtp.gmail.com')
    smtp_port = int(os.getenv('SMTP_PORT', '587'))

    if not sender_email or not sender_password:
        return False, "SMTP_EMAIL and SMTP_PASSWORD not set. Check your .env file."

    if not alerts:
        return False, "No alerts to send."

    # Build HTML
    severity_colors = {
        'critical': '#EF553B',
        'high': '#FFA15A',
        'medium': '#636EFA',
        'low': '#00CC96'
    }
    type_icons = {
        'spike': '⚠️',
        'best_buy_window': '💰',
        'all_time_high': '📈',
        'flash_drop': '🔥'
    }

    now = datetime.now().strftime('%B %d, %Y at %I:%M %p')

    rows_html = ""
    for a in alerts:
        color = severity_colors.get(a['severity'], '#636EFA')
        icon = type_icons.get(a['alert_type'], '🔔')
        rows_html += f"""
        <tr>
            <td style="padding:12px; border-bottom:1px solid #eee;">{icon} {a['product']}</td>
            <td style="padding:12px; border-bottom:1px solid #eee;">{a['location']}</td>
            <td style="padding:12px; border-bottom:1px solid #eee;">
                <span style="background:{color}; color:white; padding:3px 10px; border-radius:12px; font-size:0.85rem;">
                    {a['alert_type'].replace('_', ' ').title()}
                </span>
            </td>
            <td style="padding:12px; border-bottom:1px solid #eee;">{a['message']}</td>
            <td style="padding:12px; border-bottom:1px solid #eee; text-transform:uppercase; font-weight:600; color:{color};">
                {a['severity']}
            </td>
        </tr>
        """

    html_body = f"""
    <html>
    <body style="font-family: 'Segoe UI', Arial, sans-serif; background:#f4f6f9; padding:30px;">
        <div style="max-width:800px; margin:auto; background:white; border-radius:12px; overflow:hidden; box-shadow:0 4px 20px rgba(0,0,0,0.1);">
            <div style="background:linear-gradient(135deg, #0f0c29, #1a1a2e); padding:25px 30px; color:white;">
                <h1 style="margin:0; font-size:1.5rem;">📈 Smart Price Intelligence — Alert Summary</h1>
                <p style="margin:5px 0 0; color:#a0aec0; font-size:0.9rem;">{now}</p>
            </div>
            <div style="padding:20px 30px;">
                <p style="color:#4a5568;"><strong>{len(alerts)} alert(s)</strong> triggered across your tracked products.</p>
                <table style="width:100%; border-collapse:collapse; margin-top:15px;">
                    <tr style="background:#f7fafc;">
                        <th style="padding:10px; text-align:left; color:#718096; font-size:0.85rem;">PRODUCT</th>
                        <th style="padding:10px; text-align:left; color:#718096; font-size:0.85rem;">CITY</th>
                        <th style="padding:10px; text-align:left; color:#718096; font-size:0.85rem;">TYPE</th>
                        <th style="padding:10px; text-align:left; color:#718096; font-size:0.85rem;">MESSAGE</th>
                        <th style="padding:10px; text-align:left; color:#718096; font-size:0.85rem;">SEVERITY</th>
                    </tr>
                    {rows_html}
                </table>
            </div>
            <div style="padding:15px 30px; background:#f7fafc; color:#a0aec0; font-size:0.8rem; text-align:center;">
                Smart Price Intelligence Engine v2.0 — Automated Alert System
            </div>
        </div>
    </body>
    </html>
    """

    # Compose email
    msg = MIMEMultipart('alternative')
    msg['Subject'] = f"🔔 Price Alert: {len(alerts)} alert(s) triggered — {datetime.now().strftime('%b %d')}"
    msg['From'] = sender_email
    msg['To'] = recipient_email
    msg.attach(MIMEText(html_body, 'html'))

    try:
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(sender_email, sender_password)
            server.sendmail(sender_email, recipient_email, msg.as_string())
        return True, f"Email sent successfully to {recipient_email}."
    except smtplib.SMTPAuthenticationError:
        return False, "SMTP authentication failed. Check your email and app password."
    except Exception as e:
        return False, f"Failed to send email: {str(e)}"


# =================================================================
# 3. ALERT LOGGER
# =================================================================

def log_alert(alert):
    """
    Append a single alert dict to data/alerts_log.csv.
    
    Args:
        alert: dict with keys: product, location, alert_type, message, severity
    """
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    
    fieldnames = ['timestamp', 'product_name', 'location', 'alert_type', 'severity', 'message']
    file_exists = os.path.exists(LOG_PATH)

    with open(LOG_PATH, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'product_name': alert.get('product', ''),
            'location': alert.get('location', ''),
            'alert_type': alert.get('alert_type', ''),
            'severity': alert.get('severity', ''),
            'message': alert.get('message', '')
        })


def log_all_alerts(alerts):
    """Log a list of alerts at once."""
    for alert in alerts:
        log_alert(alert)
    return len(alerts)


# =================================================================
# 4. ALERT DASHBOARD
# =================================================================

class AlertDashboard:
    """
    Analytics layer on top of the alert log.
    
    Usage:
        dashboard = AlertDashboard()
        print(dashboard.alerts_this_week())
        print(dashboard.most_volatile_product())
        print(dashboard.most_stable_product())
        print(dashboard.summary())
    """

    def __init__(self):
        self.df = self._load()

    def _load(self):
        if not os.path.exists(LOG_PATH):
            return pd.DataFrame(columns=['timestamp', 'product_name', 'location', 'alert_type', 'severity', 'message'])
        df = pd.read_csv(LOG_PATH)
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        return df

    def reload(self):
        """Refresh data from disk."""
        self.df = self._load()
        return self

    def alerts_this_week(self):
        """Count of alerts triggered in the last 7 days."""
        if self.df.empty or 'timestamp' not in self.df.columns:
            return 0
        cutoff = datetime.now() - timedelta(days=7)
        return int(self.df[self.df['timestamp'] >= cutoff].shape[0])

    def most_volatile_product(self):
        """Product that triggered the most alerts overall."""
        if self.df.empty or 'product_name' not in self.df.columns:
            return 'N/A'
        counts = self.df['product_name'].value_counts()
        return str(counts.index[0]) if not counts.empty else 'N/A'

    def most_stable_product(self):
        """Product with the fewest alerts. Requires cross-referencing with the full product list."""
        if self.df.empty or 'product_name' not in self.df.columns:
            return 'N/A'
        counts = self.df['product_name'].value_counts()
        return str(counts.index[-1]) if not counts.empty else 'N/A'

    def alerts_by_type(self):
        """Breakdown of alerts by type."""
        if self.df.empty or 'alert_type' not in self.df.columns:
            return {}
        return self.df['alert_type'].value_counts().to_dict()

    def alerts_by_severity(self):
        """Breakdown by severity level."""
        if self.df.empty or 'severity' not in self.df.columns:
            return {}
        return self.df['severity'].value_counts().to_dict()

    def recent_alerts(self, n=10):
        """Return the N most recent alerts."""
        if self.df.empty:
            return pd.DataFrame()
        return self.df.sort_values('timestamp', ascending=False).head(n)

    def summary(self):
        """Full dashboard summary dict."""
        return {
            'total_alerts': len(self.df),
            'alerts_this_week': self.alerts_this_week(),
            'most_volatile': self.most_volatile_product(),
            'most_stable': self.most_stable_product(),
            'by_type': self.alerts_by_type(),
            'by_severity': self.alerts_by_severity()
        }


# =================================================================
# QUICK TEST
# =================================================================
if __name__ == '__main__':
    # Test AlertDashboard
    dash = AlertDashboard()
    print("Alert Dashboard Summary:")
    for k, v in dash.summary().items():
        print(f"  {k}: {v}")
