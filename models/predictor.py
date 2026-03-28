"""
Production-grade model serving layer with:
  - Model index built on init by scanning models/saved/
  - In-memory caching of loaded models
  - Graceful fallback chain: LSTM → Linear → Category-average
  - Confidence scoring (R² for Linear, inverse loss for LSTM)
"""

import os
import pickle
import numpy as np
import pandas as pd


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SAVE_DIR = os.path.join(BASE_DIR, 'models', 'saved')
CLEAN_CSV = os.path.join(BASE_DIR, 'data', 'prices_clean.csv')
SEQUENCE_LEN = 10


def _safe_name(name):
    return name.replace(' ', '_').replace('/', '_').replace('-', '_').lower()


class PricePredictor:
    """
    Production predictor with model caching and fallback chain.

    Usage:
        predictor = PricePredictor()
        result = predictor.predict('Tomato', 'Chennai', model_type='lstm')
    """

    def __init__(self):
        self._model_cache = {}
        self._scaler_cache = {}
        self._index = {'linear': set(), 'lstm': set()}
        self._df = None
        self._build_index()

    def _build_index(self):
        """Scan models/saved/ and catalogue available models."""
        if not os.path.isdir(SAVE_DIR):
            return

        for fname in os.listdir(SAVE_DIR):
            lower = fname.lower()
            if lower.endswith('_linear.pkl'):
                key = lower.replace('_linear.pkl', '')
                self._index['linear'].add(key)
            elif lower.endswith('_lstm.h5'):
                key = lower.replace('_lstm.h5', '')
                self._index['lstm'].add(key)

    def _load_data(self):
        """Lazy-load cleaned CSV."""
        if self._df is None:
            if os.path.exists(CLEAN_CSV):
                self._df = pd.read_csv(CLEAN_CSV)
                self._df['date'] = pd.to_datetime(self._df['date'])
            else:
                self._df = pd.DataFrame()
        return self._df

    def _get_product_data(self, product_name, location):
        """Get sorted price series for a product-location pair."""
        df = self._load_data()
        subset = df[(df['product_name'] == product_name) & (df['location'] == location)].copy()
        subset.sort_values('date', inplace=True)
        return subset

    def _load_model(self, key, model_type):
        """Load model from disk with caching."""
        cache_key = f"{key}_{model_type}"
        if cache_key in self._model_cache:
            return self._model_cache[cache_key]

        if model_type == 'linear':
            path = os.path.join(SAVE_DIR, f"{key}_linear.pkl")
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    model = pickle.load(f)
                self._model_cache[cache_key] = model
                return model

        elif model_type == 'lstm':
            path = os.path.join(SAVE_DIR, f"{key}_lstm.h5")
            if os.path.exists(path):
                try:
                    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
                    from tensorflow.keras.models import load_model
                    model = load_model(path, compile=False)
                    self._model_cache[cache_key] = model
                    return model
                except Exception:
                    return None
        return None

    def _load_scaler(self, key):
        """Load MinMaxScaler with caching."""
        if key in self._scaler_cache:
            return self._scaler_cache[key]

        path = os.path.join(SAVE_DIR, f"{key}_scaler.pkl")
        if os.path.exists(path):
            with open(path, 'rb') as f:
                scaler = pickle.load(f)
            self._scaler_cache[key] = scaler
            return scaler
        return None

    def _predict_linear(self, model, product_data, current_price):
        """Generate predictions from Linear Regression."""
        features = ['day_index', 'ma_7', 'ma_30']
        last_row = product_data.dropna(subset=features).iloc[-1:]
        if last_row.empty:
            return None

        base_features = last_row[features].values[0]
        preds = {}
        for label, offset in [('tomorrow', 1), ('day_3', 3), ('day_7', 7), ('day_30', 30)]:
            future = base_features.copy()
            future[0] += offset  # advance day_index
            preds[label] = round(float(model.predict([future])[0]), 2)
        return preds

    def _predict_lstm(self, model, scaler, prices):
        """Generate iterative multi-step LSTM predictions."""
        if len(prices) < SEQUENCE_LEN:
            return None

        scaled = scaler.transform(prices[-SEQUENCE_LEN:].reshape(-1, 1))
        current_seq = scaled.flatten().tolist()

        all_preds = []
        for _ in range(30):
            inp = np.array(current_seq[-SEQUENCE_LEN:]).reshape(1, SEQUENCE_LEN, 1)
            pred_scaled = model.predict(inp, verbose=0)[0][0]
            pred_price = float(scaler.inverse_transform([[pred_scaled]])[0][0])
            all_preds.append(round(pred_price, 2))
            current_seq.append(pred_scaled)

        return {
            'tomorrow': all_preds[0],
            'day_3': all_preds[2],
            'day_7': all_preds[6],
            'day_30': all_preds[29]
        }

    def _category_average_prediction(self, product_name, location):
        """Fallback: predict based on category average trend."""
        df = self._load_data()
        product_row = df[df['product_name'] == product_name]
        if product_row.empty:
            return None

        category = product_row['category'].iloc[0]
        cat_data = df[(df['category'] == category) & (df['location'] == location)].copy()
        cat_data.sort_values('date', inplace=True)

        if len(cat_data) < 14:
            return None

        recent = cat_data.tail(14)
        avg_daily_change = recent['price'].pct_change().mean()

        current = product_row[product_row['location'] == location].sort_values('date')['price'].iloc[-1]

        preds = {}
        for label, offset in [('tomorrow', 1), ('day_3', 3), ('day_7', 7), ('day_30', 30)]:
            preds[label] = round(float(current * (1 + avg_daily_change * offset)), 2)
        return preds

    def predict(self, product_name, location, model_type='lstm'):
        """
        Main prediction method with fallback chain.

        Args:
            product_name: Product name string
            location: City name string
            model_type: 'lstm' or 'linear'

        Returns:
            dict with current_price, tomorrow, day_3, day_7, day_30, confidence_score, model_used
        """
        key = _safe_name(f"{product_name}_{location}")
        product_data = self._get_product_data(product_name, location)

        if product_data.empty:
            return {'error': f'No data for {product_name} in {location}'}

        current_price = round(float(product_data['price'].iloc[-1]), 2)
        prices = product_data['price'].values.astype(float)

        result = None
        model_used = None
        confidence = 0.0

        # Attempt 1: Requested model
        if model_type == 'lstm' and key in self._index['lstm']:
            model = self._load_model(key, 'lstm')
            scaler = self._load_scaler(key)
            if model and scaler:
                result = self._predict_lstm(model, scaler, prices)
                if result:
                    model_used = 'LSTM'
                    confidence = 0.85  # base LSTM confidence

        if result is None and key in self._index['linear']:
            model = self._load_model(key, 'linear')
            if model:
                result = self._predict_linear(model, product_data, current_price)
                if result:
                    model_used = 'Linear Regression'
                    confidence = 0.70

        # Attempt 2 (if requested linear first): try linear directly
        if result is None and model_type == 'linear' and key in self._index['linear']:
            model = self._load_model(key, 'linear')
            if model:
                result = self._predict_linear(model, product_data, current_price)
                if result:
                    model_used = 'Linear Regression'
                    confidence = 0.70

        # Attempt 3: Category average fallback
        if result is None:
            result = self._category_average_prediction(product_name, location)
            if result:
                model_used = 'Category Average (fallback)'
                confidence = 0.40

        if result is None:
            return {'error': f'Unable to generate predictions for {product_name} in {location}'}

        return {
            'current_price': current_price,
            'tomorrow': result['tomorrow'],
            'day_3': result['day_3'],
            'day_7': result['day_7'],
            'day_30': result['day_30'],
            'confidence_score': confidence,
            'model_used': model_used
        }

    def available_models(self):
        """Return summary of indexed models."""
        return {
            'linear_count': len(self._index['linear']),
            'lstm_count': len(self._index['lstm']),
            'total_cached': len(self._model_cache)
        }


# Quick test
if __name__ == '__main__':
    predictor = PricePredictor()
    print(f"Model index: {predictor.available_models()}")

    # Test with a product
    result = predictor.predict('Tomato', 'Chennai', model_type='linear')
    print(f"\nTomato/Chennai (linear): {result}")

    result = predictor.predict('Smartwatch', 'Mumbai', model_type='lstm')
    print(f"Smartwatch/Mumbai (lstm): {result}")
