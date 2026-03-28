import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

# Setup paths for importing from neighboring directories
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(base_dir)

try:
    from models.predictor import PricePredictor
    from intelligence.engine import (
        classify_trend, calculate_volatility, recommend, detect_seasonal_pattern,
        price_percentile, days_since_last_low, predict_best_buy_window, category_rank, cross_city_arbitrage
    )
    from intelligence.alerts import check_all_alerts, AlertDashboard
    from intelligence.category_analysis import suggest_substitute, analyze_category_trends
    from intelligence.explainability import explain_prediction
    from intelligence.basket_optimizer import optimize_basket, calculate_savings
    from intelligence.inflation_tracker import compute_inflation, get_inflation_timeline
    from models.model_evaluation import evaluate_model
    from utils.export import generate_report_csv
except ImportError as e:
    st.error(f"Failed to import modules: {e}")
    st.stop()

# ==========================================
# PAGE CONFIG + PREMIUM CSS
# ==========================================
st.set_page_config(page_title="Smart Price Intelligence", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    /* Dark premium theme overrides */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #1a1a2e, #16213e);
    }
    
    /* Glassmorphism metric cards */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(99, 110, 250, 0.15);
    }
    div[data-testid="stMetric"] label {
        color: #a0aec0 !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #e2e8f0 !important;
        font-weight: 700 !important;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255,255,255,0.03);
        border-radius: 10px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #a0aec0;
        padding: 8px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(99, 110, 250, 0.2) !important;
        color: #636EFA !important;
        border-bottom: 2px solid #636EFA !important;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #e2e8f0 !important;
    }
    p, li, span {
        color: #cbd5e0;
    }
    
    /* Dataframe styling */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
    }
    
    /* Hide default decoration */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Custom badges */
    .badge {
        padding: 8px 16px; 
        border-radius: 20px; 
        color: white; 
        font-size: 0.9rem; 
        font-weight: 600;
        display: inline-block;
        margin-right: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# CACHED DATA & PREDICTOR
# ==========================================
@st.cache_resource
def get_predictor():
    return PricePredictor()

@st.cache_data(ttl=300)
def load_data():
    clean_csv = os.path.join(base_dir, 'data', 'prices_clean.csv')
    if os.path.exists(clean_csv):
         df = pd.read_csv(clean_csv)
         df['date'] = pd.to_datetime(df['date'])
         return df
    return pd.DataFrame()

df = load_data()
if df.empty:
    st.error("No data found. Please run the mock data generator first.")
    st.stop()

predictor = get_predictor()

# ==========================================
# HEADER & LIVE ALERTS
# ==========================================
head_col1, head_col2 = st.columns([3, 1])
with head_col1:
    st.markdown("<h1>📈 Smart Price Intelligence System v2.0</h1>", unsafe_allow_html=True)
with head_col2:
    last_updated = df['date'].max().strftime('%b %d, %Y')
    st.markdown(f"<div style='text-align:right; color:#a0aec0; margin-top:20px;'>Last Updated: {last_updated}</div>", unsafe_allow_html=True)

# Live Alert Banner
@st.cache_data(ttl=300)
def get_active_spikes(df):
    all_alerts = check_all_alerts(predictor, df)
    return [a for a in all_alerts if a['alert_type'] == 'spike']

active_spikes = get_active_spikes(df)
if active_spikes:
    spike_messages = " | ".join([a['message'] for a in active_spikes[:3]])
    suffix = "..." if len(active_spikes) > 3 else ""
    st.error(f"🚨 **LIVE SPIKE ALERTS:** {spike_messages}{suffix}")


# ==========================================
# TABS
# ==========================================
tab_main, tab_category, tab_analysis, tab_city, tab_alerts = st.tabs([
    "📊 Main Dashboard",
    "📦 Category Overview",
    "🔬 Deep Analysis",
    "🌍 City Comparison",
    "📋 Alert History"
])


# ==============================================================
# TAB 1: MAIN DASHBOARD (COMPLETELY OVERHAULED)
# ==============================================================
with tab_main:
    # --- ROW 1: FILTERS ---
    st.markdown("### 🎛️ Dashboard Controls")
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    
    locations = df['location'].dropna().unique().tolist()
    products = df['product_name'].dropna().unique().tolist()
    
    with f_col1:
        selected_product = st.selectbox("🛒 Product", products, index=products.index('Tomato') if 'Tomato' in products else 0)
    with f_col2:
        selected_location = st.selectbox("📍 City", locations, index=0)
    with f_col3:
        selected_model = st.selectbox("🤖 Predictive Model", ["LSTM", "Linear Regression"])
    with f_col4:
        min_date = df['date'].min().to_pydatetime()
        max_date = df['date'].max().to_pydatetime()
        date_range = st.slider("📅 Chart History Range", min_value=min_date, max_value=max_date, value=(max_date - timedelta(days=90), max_date), format="MMM DD")


    # Retrieve Data & Predictions
    target_data = df[(df['product_name'] == selected_product) & (df['location'] == selected_location)].copy()
    target_data.sort_values('date', inplace=True)
    
    if target_data.empty:
         st.warning("No data for this combination.")
         st.stop()
         
    current_price = target_data['price'].iloc[-1]
    unit = target_data['unit'].iloc[-1]
    
    model_key = 'lstm' if selected_model == "LSTM" else 'linear'
    pred_result = predictor.predict(selected_product, selected_location, model_type=model_key)
    
    if 'error' in pred_result:
        st.error(pred_result['error'])
        st.stop()

    tmr = pred_result['tomorrow']
    d3 = pred_result['day_3']
    d7 = pred_result['day_7']
    d30 = pred_result['day_30']
    conf = pred_result['confidence_score']
    used_model = pred_result['model_used']
    
    raw_30_list = [current_price, tmr, d3, d7, d30]  # Simplified for classification
    # Re-interpolate for the chart exactly 30 days
    # A crude linear interpolation between anchors for chart rendering:
    forecast_prices = [current_price]
    forecast_prices += np.linspace(current_price, tmr, 1).tolist()
    forecast_prices += np.linspace(tmr, d3, 2).tolist()[1:]
    forecast_prices += np.linspace(d3, d7, 4).tolist()[1:]
    forecast_prices += np.linspace(d7, d30, 23).tolist()[1:]

    # --- ROW 2: METRIC CARDS ---
    st.markdown("<br>", unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5)
    
    def metric_with_delta(col, title, future_val, current_val, is_pct=False):
        delta = future_val - current_val
        pct = (delta / current_val * 100) if current_val > 0 else 0
        if is_pct:
            col.metric(title, f"{future_val*100:.0f}%", f"{delta*100:+.0f}% (vs base)", delta_color="normal")
        else:
            col.metric(title, f"₹{future_val:.2f}", f"{pct:+.1f}%", delta_color="inverse")

    with m1:
        st.metric("Current Price", f"₹{current_price:.2f}", f"per {unit}", delta_color="off")
    metric_with_delta(m2, "Tomorrow", tmr, current_price)
    metric_with_delta(m3, "1 Week", d7, current_price)
    metric_with_delta(m4, "1 Month", d30, current_price)
    with m5:
        st.metric("Confidence Score", f"{conf*100:.0f}%", used_model, delta_color="normal")


    # --- ROW 3: INTELLIGENCE ROW ---
    st.markdown("### 🧠 Intelligence Engine")
    
    trend = classify_trend(forecast_prices)
    volatility = calculate_volatility(target_data['price'].values)
    rec_action, rec_reason = recommend(current_price, forecast_prices)
    
    # Advanced signals
    best_window = predict_best_buy_window(forecast_prices[1:])
    percentile_msg = price_percentile(selected_product, selected_location, current_price, df)
    
    i1, i2, i3 = st.columns([1.5, 2, 1.5])
    
    with i1:
        trend_color = "#00CC96" if trend == "decreasing" else "#EF553B" if trend == "increasing" else "#A0AEC0"
        vol_color = "#EF553B" if volatility == "high" else "#FFA15A" if volatility == "medium" else "#00CC96"
        st.markdown(f'<div class="badge" style="background:{trend_color};">Trend: {trend.title()}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="badge" style="background:{vol_color};">Volatility: {volatility.title()}</div>', unsafe_allow_html=True)
        
    with i2:
        rec_color = "#00CC96" if rec_action == 'BUY NOW' else "#FFA15A" if rec_action == 'WAIT' else "#A0AEC0"
        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.05); border-left:4px solid {rec_color}; padding:10px 15px; border-radius:4px;">
            <strong style="color:{rec_color}; font-size:1.1rem;">{rec_action}</strong><br>
            <span style="color:#cbd5e0; font-size:0.9rem;">{best_window}</span>
        </div>
        """, unsafe_allow_html=True)
        
    with i3:
        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.1); padding:12px; border-radius:8px; text-align:center;">
            <span style="font-size:0.85rem; color:#a0aec0; text-transform:uppercase;">Historical Context</span><br>
            <strong style="color:#e2e8f0;">{percentile_msg}</strong>
        </div>
        """, unsafe_allow_html=True)


    # --- ROW 4: AI EXPLANATION ---
    st.markdown("<br>", unsafe_allow_html=True)
    seasonal_pattern = detect_seasonal_pattern(df[df['location'] == selected_location], selected_product)
    explanation = explain_prediction(selected_product, trend, volatility, seasonal_pattern, None)
    st.info(f"**AI Analysis:** {explanation}\n\n*Targeted insight:* {days_since_last_low(selected_product, selected_location, df)} {category_rank(selected_product, target_data['category'].iloc[0], df)}")


    # --- ROW 5: HISTORICAL + FORECAST CHART ---
    st.markdown("### 📈 Price Trajectory")
    
    # Filter historical data exactly by date range slider
    hist_chart_df = target_data[(target_data['date'] >= date_range[0]) & (target_data['date'] <= date_range[1])].copy()
    if hist_chart_df.empty:
        hist_chart_df = target_data.tail(30)
        
    last_date = target_data['date'].iloc[-1].to_pydatetime()
    forecast_dates = [last_date + timedelta(days=i) for i in range(1, 31)]
    
    recent_std = hist_chart_df['price'].tail(14).std()
    if pd.isna(recent_std) or recent_std == 0:
        recent_std = current_price * 0.02
    
    # Confidence bounds mapping to confidence score
    band_mult = 0.5 + (1.0 - conf) * 2
    upper_band = [p + recent_std * np.sqrt(i + 1) * band_mult for i, p in enumerate(forecast_prices[1:])]
    lower_band = [p - recent_std * np.sqrt(i + 1) * band_mult for i, p in enumerate(forecast_prices[1:])]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_chart_df['date'], y=hist_chart_df['price'], mode='lines', name='Historical',
                             line=dict(color='#636EFA', width=3), hovertemplate='%{x|%b %d}<br>₹%{y:.2f}<extra></extra>'))
    
    fig.add_trace(go.Scatter(x=forecast_dates + forecast_dates[::-1], y=upper_band + lower_band[::-1],
                             fill='toself', fillcolor='rgba(99,110,250,0.1)', line=dict(color='rgba(0,0,0,0)'),
                             hoverinfo='skip', name='Confidence Band'))
                             
    fig.add_trace(go.Scatter(x=forecast_dates, y=forecast_prices[1:], mode='lines', name='Forecast',
                             line=dict(color='#EF553B', width=3, dash='dash'), hovertemplate='%{x|%b %d}<br>₹%{y:.2f}<extra></extra>'))

    for label, days, color in [('Tomorrow', 1, '#00CC96'), ('1 Week', 7, '#AB63FA'), ('1 Month', 30, '#FFA15A')]:
        milestone_x = (last_date + timedelta(days=days)).isoformat()
        fig.add_shape(type="line", x0=milestone_x, x1=milestone_x, y0=0, y1=1, yref="paper",
                      line=dict(color=color, width=1.5, dash="dot"))
        fig.add_annotation(x=milestone_x, y=1, yref="paper", text=label, showarrow=False,
                           font=dict(color=color, size=11), yshift=15)

    fig.update_layout(template='plotly_dark', height=450, margin=dict(l=40, r=30, t=30, b=40),
                      xaxis_title='Date', yaxis_title=f'Price (₹ per {unit})',
                      legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
                      hovermode='x unified', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)


    # --- ROW 6: CROSS-CITY COMPARISON TABLE ---
    st.markdown("### 🌍 Cross-City Overview")
    st.caption(cross_city_arbitrage(selected_product, df))
    
    comp_rows = []
    for loc in locations:
        loc_pred = predictor.predict(selected_product, loc, model_type=model_key)
        if 'error' not in loc_pred:
            comp_rows.append({
                'City': loc,
                'Current Price': f"₹{loc_pred['current_price']:.2f}",
                'Tomorrow': f"₹{loc_pred['tomorrow']:.2f}",
                '1 Week': f"₹{loc_pred['day_7']:.2f}",
                '1 Month': f"₹{loc_pred['day_30']:.2f}",
                '30-Day Change': f"{((loc_pred['day_30'] - loc_pred['current_price'])/loc_pred['current_price'])*100:+.1f}%"
            })
    
    if comp_rows:
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)


# ==============================================================
# OTHER TABS (Maintained from previous build, lightly updated)
# ==============================================================

with tab_category:
    st.markdown("## 📦 Macro Intelligence & Category Overview")

    # PRE-CALCULATE 30-DAY STATS
    df_cat = df.copy()
    max_d = df_cat['date'].max()
    recent_30 = df_cat[df_cat['date'] >= max_d - timedelta(days=30)]
    
    # Calculate 30-day % change for each (product, city)
    changes = []
    for (prod, loc), grp in recent_30.groupby(['product_name', 'location']):
        grp = grp.sort_values('date')
        if len(grp) >= 2:
            s, e = grp['price'].iloc[0], grp['price'].iloc[-1]
            if s > 0:
                changes.append({'Product': prod, 'City': loc, 'Change': ((e - s) / s) * 100, 'Current': e, 'Category': grp['category'].iloc[0]})
    change_df = pd.DataFrame(changes)

    # --- ROW 1: CATEGORY SUMMARY CARDS ---
    st.markdown("#### 📑 Category Summary")
    if not change_df.empty:
        cat_summaries = []
        for cat in change_df['Category'].unique():
            cat_data = change_df[change_df['Category'] == cat]
            avg_change = cat_data['Change'].mean()
            trend = "Rising 🔴" if avg_change > 1.5 else "Falling 🟢" if avg_change < -1.5 else "Stable ⚪"
            
            # Volatility (std dev of changes)
            vol = cat_data['Change'].std()
            vol_str = "High" if vol > 5 else "Low" if vol < 2 else "Medium"
            
            cat_summaries.append({
                'Category': cat,
                'Trend': trend,
                'Avg 30d Change': avg_change,
                'Volatility': vol_str
            })
            
        cat_summary_df = pd.DataFrame(cat_summaries)
        
        # Display as a grid of metrics
        num_cols = 4
        cols = st.columns(num_cols)
        for i, row in cat_summary_df.iterrows():
            col = cols[i % num_cols]
            color = "normal" if row['Avg 30d Change'] <= 0 else "inverse" 
            with col:
                st.metric(f"{row['Category']} ({row['Volatility']} Vol)", row['Trend'].split()[0], f"{row['Avg 30d Change']:+.1f}% avg", delta_color=color)
    
    st.markdown("---")

    # --- ROW 2: HEATMAP TABLE ---
    st.markdown("#### 🗺️ 30-Day Price Change Heatmap (Product × City)")
    if not change_df.empty:
        pivot_change = change_df.pivot(index='Product', columns='City', values='Change').fillna(0)
        
        # Style the dataframe using background_gradient
        styled_df = pivot_change.style.background_gradient(cmap='RdYlGn_r', axis=None).format("{:+.1f}%")
        st.dataframe(styled_df, use_container_width=True, height=400)

    st.markdown("---")

    # --- ROW 3: TOP MOVERS BAR CHART ---
    st.markdown("#### 🎢 Top Movers (Last 30 Days)")
    if not change_df.empty:
        avg_prod_change = change_df.groupby('Product')['Change'].mean().reset_index()
        top_rising = avg_prod_change.nlargest(10, 'Change')
        top_falling = avg_prod_change.nsmallest(5, 'Change')
        movers = pd.concat([top_rising, top_falling]).sort_values('Change', ascending=False)
        
        mover_fig = go.Figure(go.Bar(
            x=movers['Product'], y=movers['Change'],
            marker_color=['#EF553B' if v > 0 else '#00CC96' for v in movers['Change']],
            text=[f"{v:+.1f}%" for v in movers['Change']], textposition='outside'
        ))
        mover_fig.update_layout(template='plotly_dark', height=350, margin=dict(l=40, r=20, t=20, b=40), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(mover_fig, use_container_width=True)

    st.markdown("---")

    # --- ROW 4: SMART SUBSTITUTES & ARBITRAGE ---
    scol1, scol2 = st.columns([1, 1])
    
    with scol1:
        st.markdown("#### 🔄 Smart Substitutes")
        if not change_df.empty:
            subs = []
            rising = avg_prod_change[avg_prod_change['Change'] > 3.0]
            
            for _, r in rising.iterrows():
                prod = r['Product']
                cat = df[df['product_name'] == prod]['category'].iloc[0]
                
                # Find cheaper alternatives in the same category
                peers = change_df[(change_df['Category'] == cat) & (change_df['Product'] != prod)]
                if not peers.empty:
                    peers_avg = peers.groupby('Product').agg({'Current':'mean', 'Change':'mean'}).reset_index()
                    cheaper = peers_avg[peers_avg['Change'] <= 0].sort_values('Current')
                    if not cheaper.empty:
                        # Grab up to 2 substitutes
                        for i in range(min(2, len(cheaper))):
                            alt = cheaper.iloc[i]
                            subs.append({
                                'Rising Product': f"{prod} (+{r['Change']:.1f}%)",
                                'Substitute': alt['Product'],
                                'Alt Trend': f"{alt['Change']:+.1f}%",
                                'Avg Price': f"₹{alt['Current']:.2f}"
                            })
            if subs:
                st.dataframe(pd.DataFrame(subs), use_container_width=True, hide_index=True)
            else:
                st.info("No urgent substitutes identified at this moment.")
                
    with scol2:
        st.markdown("#### 🏆 Arbitrage Opportunities (>20% gap)")
        if not change_df.empty:
            arbs = []
            latest_prices = change_df.groupby(['Product', 'City'])['Current'].mean().unstack()
            
            for prod, row in latest_prices.iterrows():
                row = row.dropna()
                if len(row) >= 2:
                    min_city = row.idxmin()
                    max_city = row.idxmax()
                    min_p = row[min_city]
                    max_p = row[max_city]
                    diff_pct = ((max_p - min_p) / min_p) * 100
                    
                    if diff_pct >= 20:
                        arbs.append({
                            'Product': prod,
                            'Cheapest': f"{min_city} (₹{min_p:.0f})",
                            'Most Exp.': f"{max_city} (₹{max_p:.0f})",
                            'Gap': f"{diff_pct:.1f}%"
                        })
            
            if arbs:
                st.dataframe(pd.DataFrame(arbs).sort_values('Gap', ascending=False), use_container_width=True, hide_index=True)
            else:
                st.info("Market is efficient. No >20% arbitrage gaps right now.")


with tab_analysis:
    st.markdown("## 🔬 Deep-Dive Product Analysis")
    
    # Local selection (defaults to global but allows override)
    a_col1, a_col2 = st.columns([2, 1])
    with a_col1:
        ana_prod = st.selectbox("Select product for deep analysis:", products, index=products.index(selected_product), key="ana_prod_select")
    with a_col2:
        ana_city = st.selectbox("Select city:", locations, index=locations.index(selected_location), key="ana_city_select")

    ana_data = df[(df['product_name'] == ana_prod) & (df['location'] == ana_city)].copy()
    ana_data.sort_values('date', inplace=True)
    
    if ana_data.empty:
        st.warning("No historical data available for this selection.")
    else:
        # --- ROW 1: SEASONAL & DAY-OF-WEEK ---
        r1_col1, r1_col2 = st.columns(2)
        
        with r1_col1:
            st.markdown("#### 🗓️ Seasonal Price Pattern (Monthly Avg)")
            ana_data['month'] = ana_data['date'].dt.month
            ana_data['month_name'] = ana_data['date'].dt.month_name()
            seasonal = ana_data.groupby(['month', 'month_name'])['price'].mean().reset_index().sort_values('month')
            
            seas_fig = px.line(seasonal, x='month_name', y='price', markers=True, template='plotly_dark')
            seas_fig.update_traces(line_color='#AB63FA', line_width=3)
            seas_fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(seas_fig, use_container_width=True)
            
        with r1_col2:
            st.markdown("#### 📅 Day-of-Week Variance")
            ana_data['day_name'] = ana_data['date'].dt.day_name()
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            dow_avg = ana_data.groupby('day_name')['price'].mean().reindex(day_order).reset_index()
            
            # Highlight cheapest day
            cheapest_day = dow_avg.loc[dow_avg['price'].idxmin(), 'day_name']
            colors = ['#636EFA' if d != cheapest_day else '#00CC96' for d in dow_avg['day_name']]
            
            dow_fig = go.Figure(go.Bar(x=dow_avg['day_name'], y=dow_avg['price'], marker_color=colors))
            dow_fig.update_layout(template='plotly_dark', height=300, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(dow_fig, use_container_width=True)
            st.caption(f"💡 Info: **{cheapest_day}s** are historically the cheapest for {ana_prod} in {ana_city}.")

        st.markdown("---")

        # --- ROW 2: DISTRIBUTION & MODEL COMPARISON ---
        r2_col1, r2_col2 = st.columns(2)
        
        with r2_col1:
            st.markdown("#### 📊 Price Distribution")
            dist_fig = px.histogram(ana_data, x='price', nbins=20, template='plotly_dark', marginal='box')
            curr_p = ana_data['price'].iloc[-1]
            dist_fig.add_vline(x=curr_p, line_dash="dash", line_color="#EF553B", annotation_text="Today's Price")
            dist_fig.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(dist_fig, use_container_width=True)

        with r2_col2:
            st.markdown("#### 🤖 Model Showdown: LSTM vs Linear")
            with st.spinner("Running dual model inference..."):
                p_lstm = predictor.predict(ana_prod, ana_city, model_type='lstm')
                p_linear = predictor.predict(ana_prod, ana_city, model_type='linear')
            
            if 'error' not in p_lstm and 'error' not in p_linear:
                f_dates = [ana_data['date'].max() + timedelta(days=i) for i in [1, 3, 7, 30]]
                v_lstm = [p_lstm['tomorrow'], p_lstm['day_3'], p_lstm['day_7'], p_lstm['day_30']]
                v_linear = [p_linear['tomorrow'], p_linear['day_3'], p_linear['day_7'], p_linear['day_30']]
                
                comp_fig = go.Figure()
                comp_fig.add_trace(go.Scatter(x=f_dates, y=v_lstm, name='LSTM Forecast', line=dict(color='#00CC96', width=3)))
                comp_fig.add_trace(go.Scatter(x=f_dates, y=v_linear, name='Linear Forecast', line=dict(color='#636EFA', width=3, dash='dot')))
                
                comp_fig.update_layout(template='plotly_dark', height=350, margin=dict(l=0, r=0, t=30, b=0), 
                                       legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                                       paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(comp_fig, use_container_width=True)
                st.caption(f"Confidence: LSTM ({p_lstm['confidence_score']*100:.0f}%) | Linear ({p_linear['confidence_score']*100:.0f}%)")

        st.markdown("---")
        
        # CSV Export
        st.markdown("#### 💾 Export Data")
        export_df = ana_data[['date', 'price', 'unit']].copy()
        csv = export_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label=f"📥 Download Full Price History for {ana_prod}",
            data=csv,
            file_name=f"{ana_prod}_{ana_city}_history.csv",
            mime='text/csv',
        )

with tab_city:
    st.markdown("## 🌍 Regional Heatmap")
    df_latest = df.copy()
    latest_date = df_latest['date'].max()
    latest_prices = df_latest[df_latest['date'] == latest_date]

    if not latest_prices.empty:
        pivot = latest_prices.pivot_table(index='product_name', columns='location', values='price', aggfunc='mean')
        heatmap_fig = go.Figure(data=go.Heatmap(
            z=pivot.values, x=pivot.columns.tolist(), y=pivot.index.tolist(),
            colorscale='RdYlGn_r', text=np.round(pivot.values, 2), texttemplate='₹%{text}',
            hovertemplate='%{y} in %{x}<br>₹%{z:.2f}<extra></extra>'
        ))
        heatmap_fig.update_layout(template='plotly_dark', height=600, margin=dict(l=150, r=30, t=20, b=40),
                                  paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(heatmap_fig, use_container_width=True)

with tab_alerts:
    st.markdown("## 📋 Intelligence Alert Dashboard")
    dash = AlertDashboard()
    summary = dash.summary()
    
    a1, a2, a3 = st.columns(3)
    a1.metric("Lifetime Alerts", summary['total_alerts'])
    a2.metric("Most Volatile", summary['most_volatile'])
    a3.metric("Most Stable", summary['most_stable'])
    
    st.markdown("---")
    st.dataframe(dash.recent_alerts(50), use_container_width=True, hide_index=True)
