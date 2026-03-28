"""
Batch training script — trains both Linear Regression and LSTM models
for every unique (product_name, location) pair in the cleaned dataset.

Outputs:
  models/saved/{product}_{location}_linear.pkl
  models/saved/{product}_{location}_lstm.h5
  models/saved/{product}_{location}_scaler.pkl

Run:
  python models/train_all.py
"""

import os
import sys
import warnings
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score

warnings.filterwarnings('ignore')

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SAVE_DIR = os.path.join(BASE_DIR, 'models', 'saved')
CLEAN_CSV = os.path.join(BASE_DIR, 'data', 'prices_clean.csv')
SEQUENCE_LEN = 10


def _safe_name(name):
    """Sanitize product names for filenames."""
    return name.replace(' ', '_').replace('/', '_').replace('-', '_').lower()


def train_linear(product_data):
    """Train Linear Regression. Returns (model, r2)."""
    features = ['day_index', 'ma_7', 'ma_30']
    clean = product_data.dropna(subset=features + ['price'])
    if len(clean) < 10:
        return None, None

    X = clean[features].values
    y = clean['price'].values

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = LinearRegression()
    model.fit(X_train, y_train)
    r2 = round(r2_score(y_test, model.predict(X_test)), 4) if len(X_test) > 0 else None
    return model, r2


def train_lstm(prices, scaler):
    """Train a 2-layer LSTM. Returns (model, loss)."""
    try:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense
    except ImportError:
        return None, None

    if len(prices) < SEQUENCE_LEN + 5:
        return None, None

    scaled = scaler.fit_transform(prices.reshape(-1, 1))

    X, y = [], []
    for i in range(SEQUENCE_LEN, len(scaled)):
        X.append(scaled[i - SEQUENCE_LEN:i, 0])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    split = int(len(X) * 0.8)
    X_train, y_train = X[:split], y[:split]

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(SEQUENCE_LEN, 1)),
        LSTM(32),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    history = model.fit(X_train, y_train, epochs=20, batch_size=16, verbose=0)
    final_loss = round(float(history.history['loss'][-1]), 6)
    return model, final_loss


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("Loading cleaned data...")
    df = pd.read_csv(CLEAN_CSV)
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values(['product_name', 'location', 'date'], inplace=True)

    pairs = df.groupby(['product_name', 'location']).size().reset_index(name='count')
    total = len(pairs)
    print(f"Found {total} (product, location) pairs to train.\n")

    results = []

    for idx, row in pairs.iterrows():
        product = row['product_name']
        location = row['location']
        safe = _safe_name(f"{product}_{location}")

        subset = df[(df['product_name'] == product) & (df['location'] == location)].copy()
        subset.sort_values('date', inplace=True)

        progress = f"[{idx + 1}/{total}]"

        # --- Linear Regression ---
        lr_model, r2 = train_linear(subset)
        lr_path = os.path.join(SAVE_DIR, f"{safe}_linear.pkl")
        if lr_model:
            with open(lr_path, 'wb') as f:
                pickle.dump(lr_model, f)

        # --- Scaler ---
        prices = subset['price'].values.astype(float)
        scaler = MinMaxScaler()
        scaler.fit(prices.reshape(-1, 1))
        scaler_path = os.path.join(SAVE_DIR, f"{safe}_scaler.pkl")
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)

        # --- LSTM ---
        lstm_model, lstm_loss = train_lstm(prices, scaler)
        lstm_path = os.path.join(SAVE_DIR, f"{safe}_lstm.h5")
        if lstm_model:
            lstm_model.save(lstm_path)

        r2_str = f"{r2:.4f}" if r2 is not None else "SKIP"
        loss_str = f"{lstm_loss:.6f}" if lstm_loss is not None else "SKIP"
        print(f"  {progress} {product:25s} | {location:12s} | R²={r2_str:>8s} | LSTM Loss={loss_str:>10s}")

        results.append({
            'Product': product,
            'Location': location,
            'Linear R²': r2 if r2 else 'N/A',
            'LSTM Loss': lstm_loss if lstm_loss else 'N/A'
        })

    # Summary
    print(f"\n{'='*70}")
    print(f"TRAINING COMPLETE — {total} model pairs saved to {SAVE_DIR}")
    print(f"{'='*70}")

    summary_df = pd.DataFrame(results)
    print(summary_df.to_string(index=False))


if __name__ == '__main__':
    main()
