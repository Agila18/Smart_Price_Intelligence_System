# 📈 Smart Price Intelligence System v2.0

An enterprise-grade, full-stack price intelligence platform that tracks, forecasts, and provides actionable insights for **90+ products** across 8 categories in 4 major Indian cities (Chennai, Coimbatore, Bangalore, Mumbai).

## 🚀 Overview
This system uses a hybrid predictive engine (LSTM + Linear Regression) to provide 30-day price forecasts with a multi-layered dashboard for macro and micro-level market analysis.

---

## 🏗️ System Architecture

```text
Smart_Price_Intelligence_System/
│
├── app/
│   └── streamlit_app.py        # Premium Dashboard (5 Advanced Tabs)
│
├── models/
│   ├── predictor.py            # Production-grade Model Serving (Caching + Fallbacks)
│   ├── train_all.py            # Batch Training Script for 360+ Models
│   ├── lstm.py                 # 2-Layer Deep Learning Forecasting
│   └── regression.py           # Linear Regression & Statistical Baselines
│
├── intelligence/
│   ├── engine.py               # 5 Advanced Signals (Percentile, Best-Buy Window, Arbitrage)
│   ├── alerts.py               # Multi-Event Scanner + HTML Email Alerts
│   ├── category_analysis.py    # Macro Trends & Smart Substitutes
│   ├── explainability.py       # Human-Readable AI Insights
│   └── inflation_tracker.py    # Composite Regional Inflation Index
│
├── scraper/
│   └── scheduler.py            # Automated Data Ingestion Pipeline
│
├── utils/
│   ├── generate_mock_data.py   # High-Fidelity 180-day Dataset Generator
│   ├── preprocessing.py        # Feature Engineering & Cleaning Grouped by Prod/Loc
│   └── alert_logger.py         # Persistent CSV Alert Historian
│
├── data/                       # Dataset & Log Storage
└── .env (Create this!)         # SMTP Credentials for Email Alerts
```

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **90+ Products** | Tracks Electronics, Grocery, Fashion, Kitchen, Health, Smart Home, Travel, and Home Decor. |
| **Hybrid ML Engine** | Automatically switches between **LSTM** and **Linear Regression** based on availability and confidence. |
| **5 Advanced Signals** | Price Percentile, Days Since Low, Best Buy Window, Category Rank, and Cross-City Arbitrage. |
| **Real-time Alerts** | Monitors for >15% spikes and flash drops, sending formatted **HTML email summaries**. |
| **Deep Analysis** | Seasonal heatmaps, Day-of-week variance, and side-by-side model forecast comparison. |
| **Macro Heatmap** | Global view of price changes across all products and cities. |
| **Smart Substitutes** | AI-driven suggestions to switch rising products with stable, cheaper category peers. |

---

## 🛠️ Setup & Installation

### 1. Clone & Environment
```bash
git clone https://github.com/Agila18/Smart_Price_Intelligence_System.git
cd Smart_Price_Intelligence_System
python -m venv venv
source venv/bin/scripts/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Email Alerts (Optional)
Create a `.env` file in the root directory:
```env
SMTP_EMAIL=your-gmail@gmail.com
SMTP_PASSWORD=your-app-password
```

### 3. Initialize Demo Data
Generate the 180-day high-fidelity dataset (46,800+ rows):
```bash
python utils/generate_mock_data.py
python utils/preprocessing.py
```

### 4. Train the Model Zoo
Train specific models for every product-location pair:
```bash
python models/train_all.py
```

### 5. Launch the Dashboard
```bash
streamlit run app/streamlit_app.py
```

---

## 📊 Dashboard Modules

### 1. 📊 Main Dashboard
Actionable insights at a glance: 5 metric cards, AI recommendations (BUY/WAIT), and interactive forecast charts with confidence bands.

### 2. 📦 Category Overview
Macro view of the market: 30-day change heatmaps, top-mover bar charts (Rising/Falling), and a Smart Substitute finder.

### 3. 🔬 Deep Analysis
Micro precision: Monthly seasonal charts, day-of-week price variance, and a visual "showdown" between LSTM and Linear Regression forecasts.

### 4. 🌍 City Comparison
Regional analysis: Identify arbitrage opportunities (where price gaps > 20%) and cross-city price heatmaps.

### 5. 📋 Alert History
Centralized log of all automated price alerts, volatility metrics, and persistence history.

---

## 🛠️ Tech Stack
- **Framework**: Streamlit, Plotly
- **AI/ML**: TensorFlow/Keras (LSTM), Scikit-Learn
- **Intelligence**: Python-dotenv, Smtplib
- **Analytics**: Pandas, NumPy

---

## 👨‍💻 Contribution
Initial system architecture and intelligence engine by **Antigravity AI**.
Contributions welcome via PRs targeting `intelligence/` or `app/`.
