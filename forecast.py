import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

def generate_sample_pm25(n=500):
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=n, freq='D')
    pm25 = 40 + 20 * np.sin(np.arange(n) * 2 * np.pi / 365) + np.random.normal(0, 10, n)
    temp = 25 + 10 * np.sin(np.arange(n) * 2 * np.pi / 365) + np.random.normal(0, 3, n)
    return pd.DataFrame({'date': dates, 'pm25': pm25, 'temp': temp})

def train_forecast():
    df = generate_sample_pm25()
    df['lag1'] = df['pm25'].shift(1)
    df = df.dropna()
    
    X = df[['temp', 'lag1']]
    y = df['pm25']
    
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X[:-30], y[:-30])
    
    preds = model.predict(X[-30:])
    rmse = np.sqrt(mean_squared_error(y[-30:], preds))
    print(f"Forecast RMSE (last 30 days): {rmse:.2f}")
    return model

if __name__ == "__main__":
    train_forecast()
